"""test_wants.py — wants (nudge): запись, дедуп, закрытие, истечение."""
from __future__ import annotations

import os
import tempfile
import time
import unittest

from homunculus import db, wants


class TestWants(unittest.TestCase):
    def test_add_dedup_and_list(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            a = wants.add_want(conn, "стоит перечитать лог guard", 0.7)
            b = wants.add_want(conn, "стоит перечитать лог guard", 0.9)
            self.assertEqual(a, b)
            row = conn.execute("SELECT strength FROM wants WHERE id=?", (a,)).fetchone()
            self.assertAlmostEqual(row["strength"], 0.9)
            self.assertEqual(len(wants.list_open(conn)), 1)
            conn.close()

    def test_close_and_expire(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            w = wants.add_want(conn, "намёк старый", 0.5)
            conn.execute("UPDATE wants SET ts=? WHERE id=?", (time.time() - 48 * 3600, w))
            conn.commit()
            self.assertEqual(wants.expire_old(conn, 24 * 3600), 1)
            self.assertEqual(wants.list_open(conn), [])
            w2 = wants.add_want(conn, "намёк свежий", 0.5)
            self.assertTrue(wants.close_want(conn, w2))
            self.assertFalse(wants.close_want(conn, w2))
            conn.close()


if __name__ == "__main__":
    unittest.main()
