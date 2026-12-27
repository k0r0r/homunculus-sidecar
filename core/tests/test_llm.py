"""test_llm.py — LLM-генератор мыслей/рефлексий (v0.3, 27.12.2026).

Правило владельца: настоящая мысль = фактический вызов LLM; в штиле
(no_events) действуют только детерминированные эвристики. При недоступности
модели — фолбэк на эвристику (source='heuristic', llm=0), событие не теряется.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from homunculus import db, llm, loop, memory, reflect


class TestLLM(unittest.TestCase):
    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            self.assertFalse(llm.enabled(conn))
            res = llm.chat(conn, "привет")
            self.assertFalse(res["ok"])
            self.assertEqual(res.get("skipped"), "disabled")
            n = conn.execute("SELECT count(*) FROM llm_calls").fetchone()[0]
            self.assertEqual(n, 0)
            conn.close()

    def test_params_override(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true, "model": "x:1b"}')
            p = llm.load_params(conn)
            self.assertTrue(p["enabled"])
            self.assertEqual(p["model"], "x:1b")
            self.assertEqual(p["max_tokens"], 150)
            conn.close()

    def test_chat_ok_logs_call(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("мысль о коллега", {"prompt_tokens": 10,
                                                                  "response_tokens": 5})):
                res = llm.generate_thought(conn, ["user: привет"], drive="curiosity",
                                           urgency=0.9, emotion="joy")
            self.assertTrue(res["ok"])
            self.assertEqual(res["text"], "мысль о коллега")
            row = conn.execute("SELECT kind, ok, response_tokens FROM llm_calls").fetchone()
            self.assertEqual(row["kind"], "thought")
            self.assertEqual(row["ok"], 1)
            self.assertEqual(row["response_tokens"], 5)
            conn.close()

    def test_chat_error_logged(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   side_effect=TimeoutError("timed out")):
                res = llm.chat(conn, "привет")
            self.assertFalse(res["ok"])
            self.assertIn("TimeoutError", res["error"])
            row = conn.execute("SELECT ok, error FROM llm_calls").fetchone()
            self.assertEqual(row["ok"], 0)
            self.assertIn("TimeoutError", row["error"])
            conn.close()

    def test_note_uses_llm_when_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time(), "state_db", "user", "u1",
                 json.dumps({"role": "user", "content": "коллега пишет про гомункула"})))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("что-то про гомункула и коллега",
                                                 {"prompt_tokens": 20,
                                                  "response_tokens": 8})):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            row = conn.execute("SELECT text, source, llm FROM thoughts ORDER BY id DESC"
                               " LIMIT 1").fetchone()
            self.assertEqual(row["text"], "что-то про гомункула и коллега")
            self.assertEqual(row["source"], "llm")
            self.assertEqual(row["llm"], 1)
            conn.close()

    def test_note_falls_back_to_heuristic_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time(), "state_db", "user", "u1",
                 json.dumps({"role": "user", "content": "Событие для фолбэка"})))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            with mock.patch.object(llm, "_post_chat",
                                   side_effect=ConnectionError("refused")):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            row = conn.execute("SELECT text, source, llm FROM thoughts ORDER BY id DESC"
                               " LIMIT 1").fetchone()
            self.assertIn("Событие для фолбэка", row["text"])
            self.assertEqual(row["source"], "heuristic")
            self.assertEqual(row["llm"], 0)
            self.assertFalse(out["llm"]["ok"])
            conn.close()

    def test_reflect_uses_insight_fn(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "первая мысль про коллега")
            memory.record_thought(conn, "вторая мысль про коллега")
            res = reflect.reflect(conn, insight_fn=lambda texts: "общий вывод: они рядом")
            self.assertEqual(res["text"], "общий вывод: они рядом")
            self.assertEqual(res["source"], "llm")
            self.assertEqual(res["llm"], 1)
            conn.close()

    def test_reflect_falls_back_when_insight_fn_fails(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "первая мысль про guard")
            res = reflect.reflect(conn, insight_fn=lambda texts: None)
            self.assertIn("focal", res["text"])
            self.assertEqual(res["source"], "heuristic")
            self.assertEqual(res["llm"], 0)
            conn.close()

    def test_reflect_without_events_uses_llm_by_drive(self):
        """Рефлексия по драйву (continuity) — вызов LLM разрешён и в штиле."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            memory.record_thought(conn, "недавняя мысль про коллега")
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "continuity", 0.9, 0.9))
            conn.commit()
            with mock.patch.object(llm, "_post_chat") as m:
                m.return_value = ("вывод по драйву", {"prompt_tokens": 5, "response_tokens": 3})
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=False)
            self.assertEqual(out["action"], "reflect", out)
            self.assertEqual(m.call_count, 1)
            conn.close()

    def test_note_from_memory_without_events_uses_llm(self):
        """Драйв сработал (urgency>=0.6) без событий -> recall -> LLM-мысль."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            memory.record_thought(conn, "коллега говорил про гомункула на выходных")
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.7, 0.7))
            conn.commit()
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("вспомнил про коллега и гомункула",
                                                 {"prompt_tokens": 9, "response_tokens": 6})):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=False)
            self.assertEqual(out["action"], "note", out)
            self.assertEqual(out["reason"], "no_events_memory:curiosity")
            row = conn.execute("SELECT text, source, llm, evidence_ids FROM thoughts"
                               " ORDER BY id DESC LIMIT 1").fetchone()
            self.assertEqual(row["text"], "вспомнил про коллега и гомункула")
            self.assertEqual(row["source"], "llm")
            self.assertEqual(row["llm"], 1)
            self.assertTrue(str(row["evidence_ids"]).startswith("t:"))
            conn.close()

    def test_note_from_memory_gated_by_urgency(self):
        """Без событий note выбирается только при urgency>=0.6."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            memory.record_thought(conn, "мысль для recall")
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.5, 0.5))
            conn.commit()
            out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=False)
            self.assertEqual(out["action"], "silence", out)
            self.assertEqual(out["reason"], "no_events_low_urgency:curiosity")
            conn.close()

    def test_no_note_without_events_when_llm_off(self):
        """LLM выключена -> v0.2 инвариант: note в no_events не выбирается."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            connection_time = time.time()
            memory.record_thought(conn, "мысль для recall")
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (connection_time, "curiosity", 0.9, 0.9))
            conn.commit()
            out = loop.run_once(conn, now=connection_time, dt=0.0, has_events=False)
            self.assertNotEqual(out["action"], "note", out)
            self.assertEqual(out["action"], "silence", out)
            conn.close()


class TestKeepAliveNorm(unittest.TestCase):
    """Строка "-1" в meta.llm_params -> int -1 (иначе Ollama 400: missing unit in duration)."""

    def test_norm(self):
        self.assertEqual(llm._norm_keep_alive("-1"), -1)
        self.assertEqual(llm._norm_keep_alive(-1), -1)
        self.assertEqual(llm._norm_keep_alive("5m"), "5m")
        self.assertEqual(llm._norm_keep_alive(None), None)


if __name__ == "__main__":
    unittest.main()
