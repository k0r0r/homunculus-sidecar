"""test_memory.py — T2: анти-петля по нормализованной похожести + recall."""
from __future__ import annotations

import os
import tempfile
import time
import unittest

from homunculus import db, memory


class TestT2AntiLoop(unittest.TestCase):
    def test_exact_dup_after_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            r1 = memory.record_thought(conn, "друг вернулся домой вечером.")
            self.assertTrue(r1["written"])
            r2 = memory.record_thought(conn, "тоха вернулся домой вечером!")
            self.assertFalse(r2["written"], r2)
            self.assertEqual(r2["dup_of"], r1["id"])
            self.assertGreaterEqual(r2["sim"], 0.8)
            n = conn.execute("SELECT count(*) FROM thoughts").fetchone()[0]
            self.assertEqual(n, 1)
            conn.close()

    def test_permuted_words_is_same_thought(self):
        """Перефраз без новых слов (другой порядок) — тоже дубль."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "друг вернулся домой вечером")
            r2 = memory.record_thought(conn, "Домой вечером вернулся друг")
            self.assertFalse(r2["written"], r2)
            self.assertGreaterEqual(r2["sim"], 0.95)
            conn.close()

    def test_new_thought_is_written(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "друг вернулся домой вечером")
            r2 = memory.record_thought(conn, "Маэстро прислал письмо с новым прогоном")
            self.assertTrue(r2["written"], r2)
            self.assertEqual(conn.execute("SELECT count(*) FROM thoughts").fetchone()[0], 2)
            conn.close()

    def test_near_dup_written_but_poignancy_reset(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "друг вернулся домой вечером")
            r2 = memory.record_thought(conn, "коллега вернулся домой поздно", poignancy=8)
            self.assertTrue(r2["written"])
            self.assertTrue(r2["near"], r2)
            row = conn.execute("SELECT poignancy FROM thoughts WHERE id=?", (r2["id"],)).fetchone()
            self.assertEqual(row["poignancy"], 1.0)
            conn.close()


class TestRecall(unittest.TestCase):
    def test_recall_prefers_relevant_and_recent(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            now = time.time()
            conn.execute("INSERT INTO thoughts(ts,text,poignancy) VALUES(?,?,?)",
                         (now - 3600 * 72, "старое: драконы и замок", 1.0))
            conn.execute("INSERT INTO thoughts(ts,text,poignancy) VALUES(?,?,?)",
                         (now - 60, "свежее: коллега написал про guard", 5.0))
            conn.execute("INSERT INTO thoughts(ts,text,poignancy) VALUES(?,?,?)",
                         (now - 60, "свежее: погода за окном", 1.0))
            conn.commit()
            res = memory.recall(conn, "коллега guard", k=2, now=now)
            self.assertTrue(res)
            self.assertIn("guard", res[0]["text"])
            conn.close()


if __name__ == "__main__":
    unittest.main()
