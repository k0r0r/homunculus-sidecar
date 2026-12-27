"""test_nudges.py — черновик намёка: draft, дедуп, from_recall, статусы."""
from __future__ import annotations

import os
import tempfile
import unittest

from homunculus import db, memory, nudges


class TestNudges(unittest.TestCase):
    def test_draft_dedup_and_status(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            a = nudges.create_draft(conn, "перечитать лог guard", to_who="owner",
                                    why="пора", drive="connection", urgency=0.8)
            b = nudges.create_draft(conn, "перечитать лог guard")
            self.assertEqual(a, b)
            drafts = nudges.list_drafts(conn)
            self.assertEqual(len(drafts), 1)
            self.assertEqual(drafts[0]["to_who"], "owner")
            self.assertEqual(drafts[0]["status"] if "status" in drafts[0] else "draft", "draft")
            self.assertTrue(nudges.set_status(conn, a, "dropped"))
            self.assertEqual(nudges.list_drafts(conn), [])
            self.assertFalse(nudges.set_status(conn, 99999, "dropped"))
            with self.assertRaises(ValueError):
                nudges.set_status(conn, a, "sent-to-owner")
            conn.close()

    def test_from_recall_builds_candidate_with_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            memory.record_thought(conn, "коллега нашёл баг в guard на .111")
            nid = nudges.from_recall(conn, "коллега guard баг", to_who="owner",
                                     drive="connection", urgency=0.7)
            self.assertIsNotNone(nid)
            row = conn.execute("SELECT * FROM nudges WHERE id=?", (nid,)).fetchone()
            self.assertEqual(row["status"], "draft")
            self.assertIn("guard", row["what"])
            self.assertTrue(row["evidence_ids"].startswith("t:"))
            self.assertIn("recall score", row["why"])
            conn.close()


if __name__ == "__main__":
    unittest.main()
