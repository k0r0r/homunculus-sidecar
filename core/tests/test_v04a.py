"""test_v04a.py — v0.4a (коллега, 27.12.2026): poignancy от LLM + reflect.due().

Решения владельца (коллега, 27.12.2026):
  * значимость мысли 1..10 приходит от LLM в том же ответе («Значимость: N»),
    без отдельного вызова модели;
  * importance_trigger <= 0 (reflect.due) — рефлексия сразу по накоплению
    значимого; счётчик сбрасывает ТОЛЬКО due-рефлексия, continuity-рефлексия
    его не трогает;
  * промпты (единственное число «я», 1–2 предложения) — в DEFAULT_LLM_PARAMS.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from homunculus import db, llm, loop, memory, reflect, tick


class TestSplitPoignancy(unittest.TestCase):
    def test_line(self):
        text, p = llm.split_poignancy("Мысль о деле.\nЗначимость: 7")
        self.assertEqual(text, "Мысль о деле.")
        self.assertEqual(p, 7.0)

    def test_inline(self):
        text, p = llm.split_poignancy("Мысль о деле. Значимость: 4")
        self.assertEqual(text, "Мысль о деле.")
        self.assertEqual(p, 4.0)

    def test_clamp(self):
        self.assertEqual(llm.split_poignancy("x\nЗначимость: 15")[1], 10.0)
        self.assertEqual(llm.split_poignancy("x\nЗначимость: 0")[1], 1.0)

    def test_alt_word(self):
        text, p = llm.split_poignancy("Мысль.\nВажность — 6")
        self.assertEqual(text, "Мысль.")
        self.assertEqual(p, 6.0)

    def test_absent(self):
        text, p = llm.split_poignancy("Мысль без оценки")
        self.assertEqual(text, "Мысль без оценки")
        self.assertIsNone(p)


class TestGenerateThoughtPoignancy(unittest.TestCase):
    def test_poignancy_parsed_from_same_call(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Мысль о деле.\nЗначимость: 8",
                                                 {"prompt_tokens": 10,
                                                  "response_tokens": 12})) as pc:
                res = llm.generate_thought(conn, ["user: привет"])
            self.assertTrue(res["ok"])
            self.assertEqual(res["text"], "Мысль о деле.")
            self.assertEqual(res["poignancy"], 8.0)
            self.assertEqual(pc.call_count, 1)                 # один вызов, не два
            prompt = pc.call_args[0][2]
            self.assertIn("Значимость: N", prompt)
            conn.close()

    def test_no_marker_defaults_to_one(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Просто мысль.",
                                                 {"prompt_tokens": 5,
                                                  "response_tokens": 3})):
                res = llm.generate_thought(conn, ["user: привет"])
            self.assertEqual(res["poignancy"], 1.0)
            conn.close()

    def test_prompts_single_voice_defaults(self):
        p = llm.DEFAULT_LLM_PARAMS
        self.assertIn("«я»", p["thought_system"])
        self.assertIn("«я»", p["reflect_system"])
        self.assertIn("1–2", p["thought_system"])
        self.assertTrue(p.get("poignancy_llm"))


class TestLoopPoignancy(unittest.TestCase):
    def test_note_uses_llm_poignancy(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time(), "state_db", "user", "u1",
                 json.dumps({"role": "user", "content": "значимое событие"})))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until)"
                         " VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            fake = {"ok": True, "text": "Сильное впечатление.", "poignancy": 8.0,
                    "latency_ms": 5, "response_tokens": 10, "error": None}
            with mock.patch.object(llm, "generate_thought", return_value=fake):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            row = conn.execute("SELECT poignancy, text FROM thoughts ORDER BY id DESC"
                               " LIMIT 1").fetchone()
            self.assertEqual(row["text"], "Сильное впечатление.")
            self.assertEqual(float(row["poignancy"]), 8.0)
            trig = conn.execute("SELECT value FROM meta WHERE key='importance_trigger'"
                                ).fetchone()
            self.assertAlmostEqual(float(trig["value"]), 142.0, places=5)  # 150 - 8
            conn.close()

    def test_heuristic_poignancy_is_one(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time(), "state_db", "user", "u1",
                 json.dumps({"role": "user", "content": "обычное событие"})))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until)"
                         " VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            row = conn.execute("SELECT poignancy FROM thoughts ORDER BY id DESC"
                               " LIMIT 1").fetchone()
            self.assertEqual(float(row["poignancy"]), 1.0)
            conn.close()


class TestDueReflect(unittest.TestCase):
    def test_continuity_reflect_does_not_reset_trigger(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "первая мысль про коллега")
            db.set_meta(conn, "importance_trigger", "50")
            reflect.reflect(conn, reset_trigger=False)
            trig = conn.execute("SELECT value FROM meta WHERE key='importance_trigger'"
                                ).fetchone()
            self.assertAlmostEqual(float(trig["value"]), 50.0, places=5)
            reflect.reflect(conn)                       # по умолчанию сбрасывает
            trig = conn.execute("SELECT value FROM meta WHERE key='importance_trigger'"
                                ).fetchone()
            self.assertAlmostEqual(float(trig["value"]), 150.0, places=5)
            conn.close()

    def test_due_overrides_action(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "мысль, накопившая значимость")
            db.set_meta(conn, "importance_trigger", "0")
            dec = tick.tick(conn, now=1000.0, dt=0.0, has_events=False)
            self.assertEqual(dec.action, "reflect")
            self.assertEqual(dec.reason, "due:importance_trigger")
            self.assertIsNone(dec.top_drive)
            conn.close()

    def test_due_not_when_no_thoughts(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "importance_trigger", "0")
            dec = tick.tick(conn, now=1000.0, dt=0.0, has_events=False)
            self.assertNotEqual(dec.action, "reflect")
            conn.close()

    def test_due_not_when_no_energy(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "мысль про энергию")
            db.set_meta(conn, "importance_trigger", "0")
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,0,0)",
                         (time.time(),))
            conn.commit()
            dec = tick.tick(conn, now=1000.0, dt=0.0, has_events=False)
            self.assertEqual(dec.action, "silence")
            self.assertEqual(dec.reason, "no_energy")
            conn.close()

    def test_due_reflect_resets_trigger_and_spends_5(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "первая мысль про жаккард")
            memory.record_thought(conn, "вторая мысль про кашемир")
            db.set_meta(conn, "importance_trigger", "0")
            db.set_meta(conn, "llm_params", '{"enabled": false}')
            out = loop.run_once(conn, now=1000.0, dt=0.0, has_events=False)
            self.assertEqual(out["action"], "reflect", out)
            self.assertEqual(out["reason"], "due:importance_trigger")
            trig = conn.execute("SELECT value FROM meta WHERE key='importance_trigger'"
                                ).fetchone()
            self.assertAlmostEqual(float(trig["value"]), 150.0, places=5)
            e = conn.execute("SELECT reserve, bank FROM energy ORDER BY id DESC LIMIT 1"
                             ).fetchone()
            self.assertAlmostEqual(float(e["reserve"]), 15.0, places=5)  # 20 - 5
            n = conn.execute("SELECT count(*) FROM reflections").fetchone()[0]
            self.assertEqual(n, 1)
            conn.close()


if __name__ == "__main__":
    unittest.main()
