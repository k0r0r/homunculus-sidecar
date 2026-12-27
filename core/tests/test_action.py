"""test_action.py — ворота тика (T1/T3) и выбор действия из drive-вектора.

T1 (интеграционный, на КОПИИ живой cortex.db):
    меняем drive-вектор в таблице drives -> decide_from_db() возвращает другое действие.
T3: energy=0 -> silence, cost_tokens=0.
Плюс юниты чистой функции и проверка, что tick_log пишется и для silence.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

# v0.5.4 (ревизия z): как в test_core — discover -s core/tests без -t импортирует
# модули top-level, tests/__init__.py при этом НЕ выполняется; без этой вставки
# test_action (алфавитно первый) падал с ModuleNotFoundError из корня репо.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homunculus import action, db  # noqa: E402

LIVE_DB = os.environ.get("HOMUNCULUS_LIVE_DB", "/var/lib/homunculus/cortex.db")


class TestChooseAction(unittest.TestCase):
    def test_drive_maps_to_action(self):
        for drive, expected in action.ACTION_BY_DRIVE.items():
            vec = {d: 0.05 for d in action.ACTION_BY_DRIVE}
            vec[drive] = 0.9
            dec = action.choose_action(vec, energy_total=100.0, has_events=True)
            self.assertEqual(dec.action, expected, drive)

    def test_energy_zero_is_silence_free(self):
        dec = action.choose_action({"curiosity": 0.9}, 0.0, True)
        self.assertEqual(dec.action, "silence")
        self.assertEqual(dec.reason, "no_energy")
        self.assertEqual(dec.cost_tokens, 0)

    def test_no_events_memory_actions_allowed(self):
        # без событий разрешены только действия по памяти (dream/reflect/belief);
        # note требует событий — иначе гейт выбирал пустое действие и жёг энергию
        # (v0.2, коллега 27.12.2026: soak 48 ч -> 248 no-op, 0 мыслей)
        self.assertEqual(action.choose_action({"curiosity": 0.9}, 100.0, False).action, "silence")
        self.assertEqual(action.choose_action({"curiosity": 0.9}, 100.0, False).reason, "no_events")
        self.assertEqual(action.choose_action({"rest": 0.9}, 100.0, False).action, "dream")
        self.assertEqual(action.choose_action({"continuity": 0.9}, 100.0, False).action, "reflect")
        self.assertEqual(action.choose_action({"coherence": 0.9}, 100.0, False).action, "belief")
        dec = action.choose_action({"connection": 0.9}, 100.0, False)
        self.assertEqual(dec.action, "silence")
        self.assertEqual(dec.reason, "no_events")
        # «залипший» curiosity не глушит разрешённые драйвы: он просто не участвует
        dec = action.choose_action({"curiosity": 1.0, "rest": 0.4}, 100.0, False)
        self.assertEqual(dec.action, "dream", dec)
        self.assertEqual(dec.top_drive, "rest")

    def test_params_from_config_overridable(self):
        import tempfile, os
        from homunculus import db
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "action_params", '{"min_urgency": 0.5}')
            p = action.load_params(conn)
            self.assertEqual(p["min_urgency"], 0.5)
            # 0.4 ниже нового порога -> silence, хотя при дефолте 0.25 это dream
            # (v0.3: с has_events curiosity поднимается до порога — events_first,
            #  поэтому порог проверяем на rest без событий)
            self.assertEqual(action.choose_action({"rest": 0.4}, 100.0, False, p).action,
                             "silence")
            self.assertEqual(action.choose_action({"rest": 0.4}, 100.0, False).action,
                             "dream")
            conn.close()

    def test_energy_regenerates_by_time(self):
        # закрывает вопрос коллега «кому навсегда»: tick(dt) восстанавливает резерв
        from homunculus.energy import Energy, RESERVE_MAX, REGEN_PER_HOUR
        e = Energy(reserve=0.0, bank=0.0)
        e.tick(12.0 / 60.0)  # 12 минут
        self.assertAlmostEqual(e.reserve, REGEN_PER_HOUR * 0.2, places=6)
        self.assertGreaterEqual(e.reserve, action.COST_TOKENS["note"])
        e.tick(2.0)  # 2 часа -> полный резерв 20
        self.assertAlmostEqual(e.reserve, RESERVE_MAX, places=6)

    def test_low_drive_is_silence(self):
        # v0.3: при has_events curiosity поднимается до порога (events_first),
        # поэтому «низкий драйв → silence» показываем на rest без событий
        dec = action.choose_action({"rest": 0.1}, 100.0, False)
        self.assertEqual(dec.action, "silence")
        self.assertEqual(dec.reason, "low_drive")

    def test_low_energy_for_cost_is_silence(self):
        # v0.4b.1: belief стал 1 ед. — проверяем на nudge (3): 2 ед. мало,
        # а на note (2) и belief (1) хватает
        self.assertEqual(action.choose_action({"connection": 0.9}, 2.0, True).reason,
                         "low_energy")
        self.assertEqual(action.choose_action({"curiosity": 0.9}, 2.0, True).action,
                         "note")
        self.assertEqual(action.choose_action({"coherence": 0.9}, 1.0, True).action,
                         "belief")


class TestTickLog(unittest.TestCase):
    def test_record_tick_writes_silence_too(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "cortex.db"))
            dec = action.Decision("silence", "no_events", None, 0.0, 0)
            action.record_tick(conn, "t-silence", dec, dt=60.0)
            rows = conn.execute("SELECT tick_id, what, cost_tokens FROM tick_log").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertIn('"action": "silence"', rows[0]["what"])
            self.assertEqual(rows[0]["cost_tokens"], 0)
            conn.close()


class TestT1LiveCopy(unittest.TestCase):
    """T1: два разных drive -> два разных действия, на копии базы.

    Фикстура самодостаточна (не зависит от живой cortex.db на чужом стенде):
    если живая база есть — берём её копию, иначе строим минимальную с 2 событиями.
    """

    @staticmethod
    def _make_fixture(path: str) -> None:
        conn = db.connect(path)
        for i in range(2):
            conn.execute(
                "INSERT INTO events(ts, source, kind, session_id, message_uid, payload_json) "
                "VALUES(?,?,?,?,?,?)",
                (time.time() + i, "state_db", "user", "s1", f"fixture-{i}",
                 '{"content": "тест"}'))
        conn.commit()
        conn.close()

    def test_two_drives_two_actions(self):
        with tempfile.TemporaryDirectory() as td:
            copy = os.path.join(td, "cortex_copy.db")
            if os.path.exists(LIVE_DB):
                src = sqlite3.connect(f"file:{LIVE_DB}?mode=ro", uri=True)
                dst = sqlite3.connect(copy)
                src.backup(dst)
                src.close()
                dst.close()
            else:
                self._make_fixture(copy)

            conn = db.connect(copy)
            self.assertGreater(conn.execute("SELECT count(*) FROM events").fetchone()[0], 0,
                               "копия живой базы должна содержать события")

            def put(vec, ts):
                conn.execute("DELETE FROM drives")
                for n, v in vec.items():
                    conn.execute(
                        "INSERT INTO drives(ts,name,value,urgency,cooldown_until) "
                        "VALUES(?,?,?,?,NULL)", (ts, n, v, v))
                conn.commit()

            put({"curiosity": 0.9, "connection": 0.1, "rest": 0.1}, time.time())
            a = action.decide_from_db(conn, 50.0, True)
            put({"curiosity": 0.1, "connection": 0.85, "rest": 0.1}, time.time() + 1)
            b = action.decide_from_db(conn, 50.0, True)

            self.assertNotEqual(a.action, b.action)
            self.assertEqual(a.action, "note")
            self.assertEqual(b.action, "nudge")
            conn.close()


if __name__ == "__main__":
    unittest.main()
