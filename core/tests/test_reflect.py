"""test_reflect.py — рефлексия: триггер poignancy, focal points, evidence, depth."""
from __future__ import annotations

import os
import tempfile
import unittest

from homunculus import db, memory, reflect


class TestReflect(unittest.TestCase):
    def test_trigger_decrements_and_fires(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "reflect_params", '{"importance_trigger": 10.0}')
            memory.record_thought(conn, "первая мысль про альфа")
            memory.record_thought(conn, "вторая мысль про бета")
            memory.record_thought(conn, "третья мысль про guard")
            r = reflect.note_poignancy(conn, 4.0)
            self.assertAlmostEqual(r, 6.0)
            self.assertFalse(reflect.due(conn))
            r = reflect.note_poignancy(conn, 7.0)
            self.assertTrue(reflect.due(conn), r)
            res = reflect.reflect(conn)
            self.assertIsNotNone(res)
            self.assertEqual(res["depth"], 1)
            self.assertIn("focal", res["text"])
            n = conn.execute("SELECT count(*) FROM reflections").fetchone()[0]
            self.assertEqual(n, 1)
            # evidence_ids — id реальных мыслей
            ids = [int(x) for x in res["evidence_ids"].split(",")]
            self.assertEqual(len(ids), 3)
            self.assertTrue(all(i >= 1 for i in ids))
            # триггер сброшен
            self.assertFalse(reflect.due(conn))
            conn.close()

    def test_depth_grows_from_focal_thoughts(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            conn.execute("INSERT INTO thoughts(ts,text,depth) VALUES(?,?,?)",
                         (1.0, "мысль первого уровня", 0))
            conn.execute("INSERT INTO thoughts(ts,text,depth) VALUES(?,?,?)",
                         (2.0, "мысль второго уровня", 1))
            conn.commit()
            res = reflect.reflect(conn, k=2)
            self.assertEqual(res["depth"], 2)
            conn.close()

    def test_reflect_none_if_no_thoughts(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            self.assertIsNone(reflect.reflect(conn))
            conn.close()

    def test_records_marked_heuristic_llm0(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "мысль про коллега и коллега")
            res = reflect.reflect(conn)
            self.assertEqual(res["source"], "heuristic")
            self.assertEqual(res["llm"], 0)
            row = conn.execute("SELECT source, llm FROM reflections WHERE id=?",
                               (res["id"],)).fetchone()
            self.assertEqual(row["source"], "heuristic")
            self.assertEqual(row["llm"], 0)
            conn.close()

    def test_max_depth_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "reflect_params", '{"max_depth": 1, "importance_trigger": 150}')
            conn.execute("INSERT INTO thoughts(ts,text,depth) VALUES(?,?,?)",
                         (1.0, "мысль уровня 1", 1))
            conn.commit()
            res = reflect.reflect(conn)
            self.assertEqual(res.get("skipped"), "max_depth")
            self.assertEqual(conn.execute("SELECT count(*) FROM reflections").fetchone()[0], 0)
            conn.close()

    def test_recall_sees_reflections(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "коллега говорил про драконов")
            res = reflect.reflect(conn)
            self.assertIn("focal", res["text"])
            out = memory.recall(conn, "focal points рефлексия")
            self.assertTrue(out)
            self.assertTrue(any(x["kind"] == "reflection" for x in out), out)
            conn.close()


if __name__ == "__main__":
    unittest.main()
