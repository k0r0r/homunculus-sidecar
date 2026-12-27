"""test_tick.py — тик-цикл: регенерация энергии внутри тика (инвариант)."""
from __future__ import annotations

import os
import tempfile
import time
import unittest

from homunculus import db, tick as tk
from homunculus.energy import Energy


def fresh_db(td):
    return db.connect(os.path.join(td, "cortex.db"))


class TestTickEnergy(unittest.TestCase):
    def test_tick_regenerates_energy(self):
        """Обход energy.tick невозможен: при нулевой энергии и dt=12 мин тик обязан
        восстановить резерв и выдать note, а не silence(no_energy)."""
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            # энергия 0
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 0.0, 0.0))
            # драйв curiosity — 0.9 urgency
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            dec = tk.tick(conn, now=1000.0, dt=12.0 / 60.0, has_events=True)
            self.assertEqual(dec.action, "note", dec)
            # v0.2: tick только регенерирует (+2.0), списание — по факту в settle()
            row = conn.execute("SELECT reserve FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["reserve"], 2.0, places=5)
            tk.settle(conn, dec, done=True, now=1000.0)
            row = conn.execute("SELECT reserve FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["reserve"], 0.0, places=5)
            self.assertEqual(dec.cost_tokens, 2)
            conn.close()

    def test_settle_noop_does_not_spend_energy(self):
        """v0.2 (P0-2): действие, которое ничего не записало, энергию НЕ списывает,
        но драйв-инициатор всё равно уходит на кулдаун."""
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 5.0, 0.0))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            dec = tk.tick(conn, now=1000.0, dt=0.0, has_events=True)
            self.assertEqual(dec.action, "note", dec)
            tk.settle(conn, dec, done=False, now=1000.0)
            row = conn.execute("SELECT reserve FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["reserve"], 5.0, places=5)  # не списали
            cur = conn.execute(
                "SELECT cooldown_until FROM drives WHERE name='curiosity' "
                "ORDER BY id DESC LIMIT 1").fetchone()
            self.assertGreater(cur["cooldown_until"], 1000.0)     # кулдаун поставлен
            conn.close()

    def test_tick_without_energy_would_be_silenced(self):
        """Контроль: при том же состоянии, но без регена (dt=0) — silence(no_energy)."""
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 0.0, 0.0))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            dec = tk.tick(conn, now=1000.0, dt=0.0, has_events=True)
            self.assertEqual(dec.action, "silence")
            self.assertEqual(dec.reason, "no_energy")
            conn.close()

    def test_tick_writes_log_and_drives_energy(self):
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            dec = tk.tick(conn, now=2000.0, dt=60.0 / 3600.0, has_events=False)
            self.assertGreaterEqual(
                conn.execute("SELECT count(*) FROM tick_log").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT count(*) FROM energy").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT count(*) FROM drives").fetchone()[0], 6)
            self.assertIsNotNone(db.get_meta(conn, "last_tick_ts"))
            conn.close()

    def test_belief_needs_higher_urgency_without_events(self):
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 20.0, 0.0))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "coherence", 0.5, 0.5))
            conn.commit()
            dec = tk.tick(conn, now=3000.0, dt=0.0, has_events=False)
            self.assertEqual(dec.action, "silence")
            self.assertEqual(dec.reason, "no_events_low_urgency:coherence")
            conn.close()

    def test_tick_events_first_respects_curiosity_cooldown(self):
        """v0.5.4 (ревизия z, 28.12.2026): events_first НЕ обнуляет кулдаун.

        Воспроизведение старого бага: curiosity только что отработал note
        (satisfy разрядил и поставил кулдаун 0.5 ч). При has_events=True
        события остаются — раньше events_first поднимал urgency curiosity
        до порга ПРЯМО В choose_action, кулдаун де-факто не действовал, и
        note выбирался снова каждый тик (rest/continuity голодали).
        Теперь буст — в tick.py и только вне кулдауна: здесь должен быть
        silence(low_drive), а не note.
        """
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            # энергия есть
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 20.0, 0.0))
            # curiosity свежеудовлетворён: value разряжен, кулдаун активен
            conn.execute(
                "INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                "VALUES(?,?,?,?,?)",
                (time.time(), "curiosity", 0.65, 0.0, 1000.0 + 0.5 * 3600))
            # остальные драйвы ниже порога — иначе выберутся честно
            for n in ("coherence", "connection", "competence", "rest", "continuity"):
                conn.execute(
                    "INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                    "VALUES(?,?,?,?,NULL)", (time.time(), n, 0.05, 0.05))
            conn.commit()
            dec = tk.tick(conn, now=1000.0, dt=1.0 / 60.0, has_events=True)
            self.assertEqual(dec.action, "silence", dec)
            self.assertEqual(dec.reason, "low_drive", dec)
            self.assertNotEqual(dec.action, "note")
            conn.close()

    def test_tick_events_first_boosts_curiosity_not_on_cooldown(self):
        """Контроль позитивный: тот же кадр, но кулдаун истёк — events_first
        поднимает curiosity до порога и тик выбирает note (восприятие первым)."""
        with tempfile.TemporaryDirectory() as td:
            conn = fresh_db(td)
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 20.0, 0.0))
            # urgency 0.0 (кулдаун истёк давно), value мал — буст поднимет
            conn.execute(
                "INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                "VALUES(?,?,?,?,?)",
                (time.time(), "curiosity", 0.10, 0.10, 0.0))
            for n in ("coherence", "connection", "competence", "rest", "continuity"):
                conn.execute(
                    "INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                    "VALUES(?,?,?,?,NULL)", (time.time(), n, 0.05, 0.05))
            conn.commit()
            dec = tk.tick(conn, now=1000.0, dt=1.0 / 60.0, has_events=True)
            self.assertEqual(dec.action, "note", dec)
            self.assertEqual(dec.boosted, ("curiosity",), dec)
            conn.close()


if __name__ == "__main__":
    unittest.main()
