"""test_nudges.py — черновик намёка: draft, дедуп, from_recall, статусы."""
from __future__ import annotations

import os
import tempfile
import unittest

from homunculus import db, drives, memory, nudges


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
            memory.record_thought(conn, "коллега нашёл баг в guard на узле")
            nid = nudges.from_recall(conn, "коллега guard баг", to_who="owner",
                                     drive="connection", urgency=0.7)
            self.assertIsNotNone(nid)
            row = conn.execute("SELECT * FROM nudges WHERE id=?", (nid,)).fetchone()
            self.assertEqual(row["status"], "draft")
            self.assertIn("guard", row["what"])
            self.assertTrue(row["evidence_ids"].startswith("t:"))
            self.assertIn("recall score", row["why"])
            conn.close()

    def test_drive_query_is_russian_lexicon(self):
        """v0.5.4: латинское имя драйва в query обнуляло relevance по русским
        мыслям (Jaccard('curiosity', русская мысль) = 0.0) — recall вырождался
        в «самое свежее». drive_query даёт русскую лексику драйва."""
        q = drives.drive_query("curiosity")
        self.assertNotIn("curiosity", q)
        self.assertIn("любопытство", q)
        # доп-слова (nudge_query_terms) присоединяются, неизвестный драйв — как был
        self.assertIn("маршрутизатор", drives.drive_query("connection", ["маршрутизатор"]))
        self.assertEqual(drives.drive_query(None), "")
        self.assertEqual(drives.drive_query("rest"), drives.DRIVE_RU["rest"])

    def test_from_recall_by_drive_finds_relevant_not_freshest(self):
        """Интеграция: nudge по драйву connection находит РЕЛЕВАНТНУЮ мысль
        про общение, а не просто самую свежую про конфиги."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            # старая, но релевантная тема контакта
            memory.record_thought(conn, "человек пришёл поболтать про общение", poignancy=2.0)
            conn.execute("UPDATE thoughts SET ts=? WHERE id=?", (1000000.0, 1))
            # свежая, но нерелевантная (про конфиги)
            memory.record_thought(conn, "агент снова правил конфиг микроразметки", poignancy=2.0)
            conn.execute("UPDATE thoughts SET ts=? WHERE id=?", (1000900.0, 2))
            conn.commit()
            nid = nudges.from_recall(
                conn, drives.drive_query("connection"), to_who="owner",
                drive="connection", urgency=0.7, now=1000900.0,
                min_interval_s=0)
            self.assertIsNotNone(nid)
            row = conn.execute("SELECT * FROM nudges WHERE id=?", (nid,)).fetchone()
            self.assertIn("общение", row["what"],
                          "recall должен выбрать релевантную мысль, а не самую свежую")
            conn.close()


if __name__ == "__main__":
    unittest.main()
