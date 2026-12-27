"""test_v04b1.py — v0.4b.1 (коллега, 27.12.2026): две находки ревизии v0.4b.

1) dream.nostalgia возвращал ОДИН и тот же старый эпизод каждый сон
   (3 сна подряд -> id 1,1,1): теперь — наименее недавно всплывавший и не чаще
   раза в nostalgia_cooldown_s (6 ч).
2) перефраз убеждения даёт similarity 0.67-0.77 (< dup_threshold 0.80) и
   плодил бы почти-дубли: band [near_threshold 0.60, dup 0.80) подкрепляет
   половинным шагом, новая запись не создаётся.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from homunculus import beliefs, db, dream, llm


def _db(td):
    conn = db.connect(os.path.join(td, "c.db"))
    db.set_meta(conn, "llm_params", json.dumps({"enabled": True}))
    return conn


class TestNostalgiaRotation(unittest.TestCase):
    def test_nostalgia_does_not_repeat_same_episode(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            now = time.time()
            old = now - 40 * 3600
            conn.execute(
                "INSERT INTO episodes(ts, summary, importance, last_access) VALUES(?,?,?,?)",
                (old, "старый эпизод А", 5, old))
            conn.execute(
                "INSERT INTO episodes(ts, summary, importance, last_access) VALUES(?,?,?,?)",
                (old + 600, "эпизод Б", 5, old))
            conn.commit()
            n1 = dream.dream(conn, now=now)["nostalgia"]
            n2 = dream.dream(conn, now=now + 3600)["nostalgia"]
            n3 = dream.dream(conn, now=now + 7200)["nostalgia"]
            self.assertEqual(n1["id"], 1)
            self.assertEqual(n2["id"], 2)       # другой эпизод, не тот же
            self.assertIsNone(n3)               # кулдаун 6 ч — третий раз пусто
            conn.close()


class TestBeliefNearDuplicate(unittest.TestCase):
    def test_paraphrase_reinforces_half_step(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            conn.execute(
                "INSERT INTO thoughts(ts, text, motive, depth, poignancy, source, llm)"
                " VALUES(?,?,?,?,?,?,?)",
                (1000.0, "Я замечаю, что мои мысли становятся связными.",
                 "drive:curiosity", 0, 5.0, "llm", 1))
            conn.execute(
                "INSERT INTO beliefs(ts, text, confidence, centrality, rigidity, state,"
                " evidence_ids, updated_ts) VALUES(?,?,?,?,?,?,?,?)",
                (1000.0, "Я замечаю, что мои мысли становятся связными.", 0.5, 0.5, 0.5,
                 "active", "t:1", 1000.0))
            conn.commit()
            with mock.patch.object(
                    llm, "_post_chat",
                    return_value=("Я вижу, что мои мысли становятся всё более связными.",
                                  {"prompt_tokens": 9, "response_tokens": 10})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "reinforced")
            self.assertTrue(res.get("near"))
            self.assertAlmostEqual(res["confidence"], 0.55, places=6)   # полшага 0.05
            n = conn.execute("SELECT count(*) FROM beliefs").fetchone()[0]
            self.assertEqual(n, 1)                                      # без новой записи
            conn.close()


if __name__ == "__main__":
    unittest.main()
