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

    def test_nostalgia_uses_index_after_backfill(self):
        """v0.5.4 (ревизия z): миграция 8 — backfill last_access=ts для
        легаси-NULL и индекс idx_episodes_last_access; запрос ностальгии
        больше не сортирует по COALESCE (индекс не строится -> полный скан).

        Легаси-база честная: сырой sqlite со схемой MIGRATION_1 и эпизодами
        с NULL (как в v0.4b), миграции 2-8 применяет db.connect()."""
        import sqlite3
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "legacy.db")
            raw = sqlite3.connect(path)
            raw.executescript(db.MIGRATION_1)
            now = time.time()
            old = now - 40 * 3600
            raw.execute(
                "INSERT INTO episodes(ts, summary, importance) VALUES(?,?,?)",
                (old, "легаси без last_access", 5))
            raw.execute(
                "INSERT INTO episodes(ts, summary, importance, last_access) "
                "VALUES(?,?,?,?)", (old, "эпизод с last_access", 5, old))
            raw.commit()
            raw.close()

            conn = db.connect(path)   # здесь применяются миграции, вкл. backfill
            ver = conn.execute("PRAGMA user_version").fetchone()[0]
            self.assertGreaterEqual(ver, 8)
            idx = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' "
                "AND name='idx_episodes_last_access'").fetchone()
            self.assertIsNotNone(idx)
            n = conn.execute("SELECT count(*) FROM episodes "
                             "WHERE last_access IS NULL").fetchone()[0]
            self.assertEqual(n, 0, "backfill last_access=ts должен закрыть все NULL")
            # план запроса ностальгии ходит по индексу, а не по полному скану
            plan = conn.execute(
                "EXPLAIN QUERY PLAN SELECT id, ts, summary FROM episodes "
                "WHERE ts <= ? AND (last_access IS NULL OR last_access <= ?) "
                "ORDER BY last_access ASC, ts ASC LIMIT 1",
                (now - 86400, now - 6 * 3600)).fetchall()
            detail = " ".join(str(r[3]) for r in plan)
            self.assertIn("USING INDEX", detail.upper(), plan)
            # и поведение прежнее: наименее недавно всплывавший всплывает
            got = dream.dream(conn, now=now)["nostalgia"]
            self.assertIsNotNone(got)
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
