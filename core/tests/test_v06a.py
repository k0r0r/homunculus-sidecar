"""test_v06a.py — v0.6a: Q7 (poignancy первой строкой + источник), Q3 (VAD
производное, dominant()->None), Q5 (эмоция из LLM -> affect).

Условия Дональда (27.12.2026), зашитые в тесты:
  1) эмоция применяется только при source='llm' (LLM off -> affect не меняется);
  2) нет двойного счёта: для note stub-APPRAISAL в settle() не применяется;
  3) телеметрия: meta.poignancy_source_counts, meta.emotion_counts,
     meta.emotion_unknown_count (незнакомая метка -> no-op).
  2.5 для poignancy — ТОЛЬКО при обрезке (trunc), no-line = 1.0.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from homunculus import affect, db, llm, loop


class TestVadDerived(unittest.TestCase):
    def test_neutral_dominant_is_none(self):
        a = affect.Affect()
        self.assertIsNone(a.dominant())
        self.assertEqual(a.vad, [0.0, 0.0, 0.0])

    def test_dominant_picks_max(self):
        a = affect.Affect()
        a.values["joy"] = 30.0
        a.values["fear"] = 5.0
        self.assertEqual(a.dominant(), "joy")

    def test_recompute_vad_points(self):
        joy = affect.recompute_vad({"joy": 100.0})
        self.assertGreater(joy[0], 0.0)
        self.assertGreater(joy[1], 0.0)
        fear = affect.recompute_vad({"fear": 100.0})
        self.assertLess(fear[0], 0.0)
        self.assertLess(fear[2], 0.0)
        self.assertEqual(affect.recompute_vad({}), [0.0, 0.0, 0.0])

    def test_vad_is_derived_not_stored(self):
        a = affect.Affect()
        a.values["joy"] = 60.0
        self.assertGreater(a.snapshot()["vad"][0], 0.0)
        a.values["joy"] = 0.0
        a.values["sadness"] = 60.0
        self.assertEqual(a.snapshot()["vad"], affect.recompute_vad(a.values))
        self.assertLess(a.snapshot()["vad"][0], 0.0)  # пересчиталось

    def test_from_snapshot_ignores_stored_vad(self):
        a = affect.from_snapshot({"vad": [0.99, 0.99, 0.99], "affects": {"joy": 50.0}})
        self.assertEqual(a.vad, affect.recompute_vad(a.values))
        self.assertNotEqual(a.vad[0], 0.99)

    def test_tone_neutral_not_joy(self):
        a = affect.Affect()
        self.assertEqual(a.to_row()[3], "neutral")
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            affect.save(conn, a, time.time())
            conn.commit()
            row = conn.execute("SELECT tone, vad_json FROM affect ORDER BY id DESC LIMIT 1").fetchone()
            self.assertEqual(row["tone"], "neutral")
            self.assertEqual(json.loads(row["vad_json"]), [0.0, 0.0, 0.0])
            conn.close()


class TestPoignancyFirstLine(unittest.TestCase):
    def test_first_line_parsed_and_stripped(self):
        text, p = llm.split_poignancy("Значимость: 7\nМысль о деле.")
        self.assertEqual(text, "Мысль о деле.")
        self.assertEqual(p, 7.0)

    def test_prompt_asks_first_line(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Значимость: 6\nМысль.\nЭмоция: радость",
                                                 {"prompt_tokens": 10, "response_tokens": 20})) as pc:
                res = llm.generate_thought(conn, ["user: привет"])
            prompt = pc.call_args[0][2]
            self.assertIn("первой строкой «Значимость", prompt)
            self.assertEqual(res["text"], "Мысль.")
            self.assertEqual(res["poignancy"], 6.0)
            self.assertEqual(res["poignancy_source"], "line")
            self.assertEqual(res["emotion"], "радость")
            meta = json.loads(db.get_meta(conn, "poignancy_source_counts"))
            self.assertEqual(meta, {"line": 1})
            conn.close()

    def test_no_line_not_truncated_is_one(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true, "max_tokens": 150}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Мысль без строки",
                                                 {"prompt_tokens": 10, "response_tokens": 12})):
                res = llm.generate_thought(conn, ["user: привет"])
            self.assertEqual(res["poignancy"], 1.0)
            self.assertEqual(res["poignancy_source"], "noline")
            conn.close()

    def test_no_line_truncated_is_2_5(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true, "max_tokens": 150}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Мысль, оборванная на полуслове",
                                                 {"prompt_tokens": 10, "response_tokens": 149})):
                res = llm.generate_thought(conn, ["user: привет"])
            self.assertEqual(res["poignancy"], 2.5)
            self.assertEqual(res["poignancy_source"], "trunc")
            meta = json.loads(db.get_meta(conn, "poignancy_source_counts"))
            self.assertEqual(meta, {"trunc": 1})
            conn.close()

    def test_prompt_contains_emotion_menu(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", '{"enabled": true}')
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Мысль.", {"prompt_tokens": 1,
                                                           "response_tokens": 2})) as pc:
                llm.generate_thought(conn, ["user: привет"])
            prompt = pc.call_args[0][2]
            for lab in ("интерес", "радость", "тревога", "скука"):
                self.assertIn(lab, prompt)
            conn.close()


class TestSplitEmotion(unittest.TestCase):
    def test_last_line(self):
        text, lab = llm.split_emotion("Мысль о деле.\nЭмоция: любопытство")
        self.assertEqual(text, "Мысль о деле.")
        self.assertEqual(lab, "любопытство")

    def test_absent(self):
        text, lab = llm.split_emotion("Мысль без эмоции")
        self.assertEqual(text, "Мысль без эмоции")
        self.assertIsNone(lab)

    def test_inline_not_taken(self):
        # эмоция — отдельной строкой; слово в тексте мысли не режем
        text, lab = llm.split_emotion("Я чувствую эмоцию радости от тишины")
        self.assertIsNone(lab)
        self.assertIn("эмоцию", text)


class TestApplyEmotion(unittest.TestCase):
    def test_known_label_changes_affect_and_counts(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            r = affect.apply_emotion(conn, "радость", 8.0, 100.0, source="llm")
            self.assertTrue(r["applied"])
            self.assertEqual(r["affect"], "joy")
            self.assertAlmostEqual(r["delta"], 4.0, places=3)
            a = affect.load(conn)
            self.assertAlmostEqual(a.values["joy"], 4.0, places=3)
            cnt = json.loads(db.get_meta(conn, "emotion_counts"))
            self.assertEqual(cnt, {"радость": 1})
            conn.close()

    def test_unknown_label_is_noop_with_counter(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            r = affect.apply_emotion(conn, "восторг", 9.0, 100.0, source="llm")
            self.assertFalse(r["applied"])
            self.assertEqual(r["reason"], "unknown")
            n = conn.execute("SELECT count(*) FROM affect").fetchone()[0]
            self.assertEqual(n, 0)
            self.assertEqual(int(db.get_meta(conn, "emotion_unknown_count")), 1)
            lab = json.loads(db.get_meta(conn, "emotion_unknown_labels"))
            self.assertEqual(lab, {"восторг": 1})
            conn.close()

    def test_non_llm_source_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            r = affect.apply_emotion(conn, "радость", 8.0, 100.0, source="heuristic")
            self.assertFalse(r["applied"])
            self.assertEqual(r["reason"], "source")
            self.assertEqual(conn.execute("SELECT count(*) FROM affect").fetchone()[0], 0)
            conn.close()


class TestEmotionInLoop(unittest.TestCase):
    def _prep(self, td, llm_on: bool, text: str):
        conn = db.connect(os.path.join(td, "c.db"))
        if llm_on:
            db.set_meta(conn, "llm_params", '{"enabled": true, "max_tokens": 150}')
        conn.execute(
            "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
            " VALUES(?,?,?,?,?,0)",
            (time.time(), "state_db", "user", "uid-1",
             json.dumps({"role": "user", "content": "коллега спросил про гомункула"},
                        ensure_ascii=False)))
        conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                     "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
        conn.commit()
        return conn

    def test_llm_disabled_affect_unchanged(self):
        """Условие 1/2: LLM off -> note аффект не меняет (и stub не добавляет)."""
        with tempfile.TemporaryDirectory() as td:
            conn = self._prep(td, False, "")
            out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            self.assertTrue(out["detail"]["written"])
            self.assertFalse(out["detail"].get("emotions"))
            # есть только снимок состояния из tick (нейтральный), никаких сдвигов
            a = affect.load(conn)
            self.assertEqual(max(a.values.values()), 0.0)
            tones = [r[0] for r in conn.execute("SELECT tone FROM affect").fetchall()]
            self.assertTrue(all(t == "neutral" for t in tones))
            conn.close()

    def test_llm_emotion_applied_without_double_count(self):
        """Условие 2: note с LLM-эмоцией сдвигает аффект РОВНО на delta эмоции."""
        with tempfile.TemporaryDirectory() as td:
            conn = self._prep(td, True, "")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Значимость: 8\nМысль про гомункула.\nЭмоция: радость",
                                                 {"prompt_tokens": 10, "response_tokens": 20})):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            self.assertEqual(out["detail"]["written"], 1)
            self.assertEqual(len(out["detail"]["emotions"]), 1)
            self.assertTrue(out["detail"]["emotions"][0]["applied"])
            a = affect.load(conn)
            # 5.0 (base joy) × 8 / 10 = 4.0; stub-APPRAISAL(done) = 0.5 НЕ добавлен
            self.assertAlmostEqual(a.values["joy"], 4.0, places=3)
            conn.close()

    def test_unknown_emotion_label_counter(self):
        with tempfile.TemporaryDirectory() as td:
            conn = self._prep(td, True, "")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Значимость: 5\nМысль про гомункула.\nЭмоция: восторг",
                                                 {"prompt_tokens": 10, "response_tokens": 20})):
                out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            self.assertFalse(out["detail"]["emotions"][0]["applied"])
            a = affect.load(conn)
            self.assertAlmostEqual(max(a.values.values()), 0.0, places=3)
            self.assertEqual(int(db.get_meta(conn, "emotion_unknown_count")), 1)
            conn.close()


if __name__ == "__main__":
    unittest.main()
