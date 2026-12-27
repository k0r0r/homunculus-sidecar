"""test_v02.py — новые инварианты v0.2 (коллега, 27.12.2026).

  * драйв, получивший ход, разряжается и уходит на кулдаун (P0-1);
  * аффект меняет выбор действия (не декорация);
  * affect пишется в cortex.db (таблица affect) и влияет на tick;
  * tick_log.tick_id UNIQUE (миграция 5), повтор не плодит строк;
  * T2-дубль копит evidence, а не выбрасывает вход (P0-3).
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from homunculus import action, affect, db, drives, loop, memory, nudges, tick as tk


class TestSatisfy(unittest.TestCase):
    def test_satisfy_decays_and_cools_down(self):
        ds = drives.DriveSet.default()
        ds.drives["curiosity"].value = 0.9
        ds.satisfy("curiosity", now=1000.0)
        d = ds.drives["curiosity"]
        self.assertLess(d.value, 0.9)
        self.assertEqual(d.urgency(1000.0), 0.0)          # на кулдауне
        self.assertGreater(d.cooldown_until, 1000.0)

    def test_loop_note_puts_drive_on_cooldown(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (0.0, "state_db", "user", "u1", '{"role":"user","content":"x"}'))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            out = loop.run_once(conn, now=2000.0, dt=0.0)
            self.assertEqual(out["action"], "note")
            row = conn.execute(
                "SELECT cooldown_until FROM drives WHERE name='curiosity' "
                "ORDER BY id DESC LIMIT 1").fetchone()
            self.assertGreater(row["cooldown_until"], 2000.0)
            conn.close()


class TestAffectWiring(unittest.TestCase):
    def test_boredom_raises_curiosity_urgency(self):
        a = affect.Affect()
        a.values["boredom"] = 80.0
        mod = affect.modulate_urgencies({"curiosity": 0.24, "rest": 0.1}, a)
        self.assertAlmostEqual(mod["curiosity"], 0.24 * 1.24, places=6)

    def test_calm_raises_rest_urgency(self):
        # v0.3: «эмоция меняет решение» показываем на rest/calm без событий
        # (при has_events curiosity поднимается тиком — events_first, v0.5.4
        # буст перенесён в tick.py: choose_action больше не бустит сам)
        a = affect.Affect()
        a.values["calm"] = 100.0
        mod = affect.modulate_urgencies({"rest": 0.21}, a)
        self.assertAlmostEqual(mod["rest"], 0.21 * 1.2, places=6)
        # без модуляции rest 0.21 < 0.25 -> silence; со спокойствием 0.252 -> dream
        self.assertEqual(action.choose_action({"rest": 0.21}, 100.0, False).action,
                         "silence")
        self.assertEqual(action.choose_action(mod, 100.0, False).action, "dream")

    def test_events_first_preempts_low_drive(self):
        # v0.5.4 (ревизия z): «восприятие первым» — ответственность tick.py:
        # он поднимает urgency curiosity ДО порога и передаёт boosted=().
        # Чистая функция больше НЕ бустит сама (старый буст отменял кулдаун:
        # satisfy() разрядил curiosity, а events_first поднимал обратно).
        # 1) бустнутый вход -> note даже при исходном 0.10
        self.assertEqual(
            action.choose_action({"curiosity": 0.25}, 100.0, True,
                                 boosted=("curiosity",)).action,
            "note")
        # 2) без буста низкий curiosity больше не спасает: silence(low_drive)
        self.assertEqual(action.choose_action({"curiosity": 0.10}, 100.0, True).action,
                         "silence")
        self.assertEqual(action.choose_action({"curiosity": 0.10}, 100.0, True).reason,
                         "low_drive")
        # 3) без событий note по памяти не разрешён
        self.assertEqual(action.choose_action({"curiosity": 0.10}, 100.0, False).action,
                         "silence")
        # 4) энергия ниже стоимости — по-прежнему silence(low_energy)
        dec = action.choose_action({"curiosity": 0.25}, 1.0, True,
                                    boosted=("curiosity",))
        self.assertEqual(dec.action, "silence")
        self.assertEqual(dec.reason, "low_energy")

    def test_fear_lowers_connection(self):
        a = affect.Affect()
        a.values["fear"] = 100.0
        mod = affect.modulate_urgencies({"connection": 0.8}, a)
        self.assertAlmostEqual(mod["connection"], 0.8 * 0.7, places=6)

    def test_tick_writes_affect_row(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            tk.tick(conn, now=1000.0, dt=60.0 / 3600.0, has_events=False)
            n = conn.execute("SELECT count(*) FROM affect").fetchone()[0]
            self.assertEqual(n, 1)
            conn.close()

    def test_appraise_on_action_changes_state(self):
        a = affect.Affect()
        a.apply(affect.appraise("note", True))
        self.assertGreater(a.values["joy"], 0.0)
        b = affect.Affect()  # отдельный: у a скука подавлена антагонистом anticipation
        b.apply(affect.appraise("silence", False))
        self.assertGreater(b.values["boredom"], 0.0)


class TestTickIdUnique(unittest.TestCase):
    def test_same_tick_id_is_one_row(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            dec = action.Decision("silence", "low_drive", None, 0.0, 0)
            action.record_tick(conn, "tick-x", dec, dt=0.0, ts=1.0)
            action.record_tick(conn, "tick-x", dec, dt=0.0, ts=1.0)
            self.assertEqual(conn.execute("SELECT count(*) FROM tick_log").fetchone()[0], 1)
            conn.close()


class TestDupKeepsEvidence(unittest.TestCase):
    def test_dup_thought_merges_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            r1 = memory.record_thought(conn, "коллега спросил про гомункула", evidence_ids="e:1")
            self.assertTrue(r1["written"])
            r2 = memory.record_thought(conn, "коллега спросил про гомункула", evidence_ids="e:2")
            self.assertFalse(r2["written"])
            self.assertEqual(r2["dup_of"], r1["id"])
            added = memory.append_evidence(conn, r2["dup_of"], ["e:2", "e:3", "e:1"])
            self.assertEqual(added, 2)  # e:1 уже был
            ev = conn.execute("SELECT evidence_ids FROM thoughts WHERE id=?",
                              (r1["id"],)).fetchone()["evidence_ids"]
            self.assertEqual(ev, "e:1,e:2,e:3")
            conn.close()


class TestNudgeRateLimit(unittest.TestCase):
    def test_min_interval_and_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "коллега нашёл баг в guard на узле")
            t = 2_000_000.0
            n1 = nudges.from_recall(conn, "guard", now=t)
            self.assertIsNotNone(n1)
            row = conn.execute("SELECT evidence_ids FROM nudges WHERE id=?", (n1,)).fetchone()
            self.assertTrue(row["evidence_ids"])
            # через час — ещё нельзя (лимит 2 ч)
            self.assertIsNone(nudges.from_recall(conn, "guard", now=t + 3600))
            # через два часа — снова можно
            self.assertIsNotNone(nudges.from_recall(conn, "guard", now=t + 7200))
            conn.close()


class TestAppraisalMeta(unittest.TestCase):
    def test_appraisal_source_marked_stub(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            dec = action.Decision("silence", "low_drive", None, 0.0, 0)
            tk.settle(conn, dec, done=False, now=5000.0)
            self.assertEqual(db.get_meta(conn, "appraisal_source"), "stub")
            self.assertEqual(db.get_meta(conn, "appraisal_since"), "5000.0")
            conn.close()


class TestNoteBatch(unittest.TestCase):
    def test_note_takes_batch_and_writes_two_thoughts(self):
        """v0.3: один note берёт note_batch (10) событий = 2 мысли по 5."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            for i in range(10):
                conn.execute(
                    "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                    " VALUES(?,?,?,?,?,0)",
                    (time.time() + i, "state_db", "user", f"u{i}",
                     json.dumps({"role": "user", "content": f"сообщение {i} про гомункула"},
                                ensure_ascii=False)))
            conn.commit()
            # has_events=True: проверяем именно расход пачки (гейт готовности — отдельно)
            out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            self.assertEqual(out["detail"]["events"], 10)
            self.assertEqual(out["detail"]["written"] + out["detail"]["merged"], 2)
            left = conn.execute("SELECT count(*) FROM events WHERE processed=0").fetchone()[0]
            self.assertEqual(left, 0)
            conn.close()


class TestEventsReady(unittest.TestCase):
    """v0.3: note идёт, когда набрана пачка note_batch ИЛИ старейшее ждёт > note_max_wait_s."""

    def test_batch_or_wait(self):
        now = 2_000_000.0
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            p = action.load_params(conn)
            self.assertFalse(tk.events_ready(conn, p, now))          # пусто
            conn.execute(
                "INSERT INTO events(ts,source,kind,message_uid,payload_json) VALUES(?,?,?,?,?)",
                (now - 10, "state_db", "user", "u1", '{"content":"a"}'))
            conn.commit()
            self.assertFalse(tk.events_ready(conn, p, now))          # 1 свежее — ждём
            for i in range(2, 21):
                conn.execute(
                    "INSERT INTO events(ts,source,kind,message_uid,payload_json) VALUES(?,?,?,?,?)",
                    (now - 10 + i, "state_db", "user", f"u{i}", '{"content":"a"}'))
            conn.commit()
            self.assertTrue(tk.events_ready(conn, p, now))           # 20 набрано
            conn.close()
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            p = action.load_params(conn)
            conn.execute(
                "INSERT INTO events(ts,source,kind,message_uid,payload_json) VALUES(?,?,?,?,?)",
                (now - 3600, "state_db", "user", "u1", '{"content":"a"}'))
            conn.commit()
            self.assertTrue(tk.events_ready(conn, p, now))           # ждёт 1 ч > 30 мин
            conn.close()


class TestLlmCost(unittest.TestCase):
    """v0.3.1: при LLM цена note = max(cost_tokens, число LLM-вызовов * llm_cost_tokens)."""

    def _mk(self, td, enabled: bool):
        conn = db.connect(os.path.join(td, "c.db"))
        db.set_meta(conn, "llm_params", json.dumps({"enabled": enabled}))
        for i in range(20):
            conn.execute(
                "INSERT INTO events(ts,source,kind,message_uid,payload_json,processed)"
                " VALUES(?,?,?,?,?,0)",
                (0.0, "state_db", "user", f"u{i}",
                 json.dumps({"role": "user", "content": f"сообщение {i}"}, ensure_ascii=False)))
        conn.commit()
        return conn

    def test_note_with_llm_costs_per_thought(self):
        from homunculus import llm
        with tempfile.TemporaryDirectory() as td:
            conn = self._mk(td, True)
            orig = llm.generate_thought
            calls = {"n": 0}

            def fake(conn_, lines, **kw):
                calls["n"] += 1
                return {"ok": True, "text": f"мысль номер {calls['n']} про сообщения",
                        "latency_ms": 5, "response_tokens": 10, "error": None}

            llm.generate_thought = fake
            try:
                out = loop.run_once(conn, now=3000.0, dt=0.0, has_events=True)
            finally:
                llm.generate_thought = orig
            self.assertEqual(out["action"], "note")
            self.assertEqual(calls["n"], 4)                       # 20 событий / 5
            self.assertEqual(out["detail"]["llm_calls"], 4)
            row = conn.execute("SELECT reserve, bank FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["reserve"], 16.0, places=5)  # 20 - 4
            conn.close()

    def test_note_without_llm_costs_old_price(self):
        with tempfile.TemporaryDirectory() as td:
            conn = self._mk(td, False)
            out = loop.run_once(conn, now=3000.0, dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note")
            self.assertEqual(out["detail"]["llm_calls"], 0)
            row = conn.execute("SELECT reserve, bank FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["reserve"], 18.0, places=5)  # 20 - cost_tokens.note (2)
            conn.close()


if __name__ == "__main__":
    unittest.main()
