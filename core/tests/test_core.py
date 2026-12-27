"""Юнит-тесты ядра (без LLM): db, affect, drives, energy."""
import math
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homunculus import db  # noqa: E402
from homunculus.affect import Affect, LAMBDA  # noqa: E402
from homunculus.drives import DriveSet  # noqa: E402
from homunculus.energy import Energy, RESERVE_MAX, BANK_MAX  # noqa: E402


class TestDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "cortex.db"
        self.conn = db.connect(self.path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def test_version_and_tables(self):
        self.assertGreaterEqual(self.conn.execute("PRAGMA user_version").fetchone()[0], 2)
        names = {r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for t in ("meta", "cursor", "events", "thoughts", "affect", "drives",
                  "energy", "episodes", "semantic", "beliefs", "reflections",
                  "skills", "genes", "capsules", "lineage", "wants", "tick_log"):
            self.assertIn(t, names)

    def test_reopen_idempotent(self):
        db.set_meta(self.conn, "importance_trigger", 150)
        db.set_cursor(self.conn, "state_db_msg_id", 42)
        self.conn.close()
        self.conn = db.connect(self.path)
        self.assertEqual(db.get_meta(self.conn, "importance_trigger"), "150")
        self.assertEqual(db.get_cursor(self.conn, "state_db_msg_id"), "42")
        self.assertGreaterEqual(self.conn.execute("PRAGMA user_version").fetchone()[0], 2)

    def test_events_dedupe(self):
        self.conn.execute(
            "INSERT INTO events(ts, source, kind, message_uid) VALUES(1,'state.db','msg','u1')")
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid) VALUES(2,'state.db','msg','u1')")


class TestAffect(unittest.TestCase):
    def test_decay_half_life(self):
        a = Affect()
        a.values["joy"] = 100.0
        a.decay(math.log(2) / LAMBDA)          # один период полураспада
        self.assertAlmostEqual(a.values["joy"], 50.0, delta=0.5)

    def test_baseline_drift(self):
        a = Affect()
        a.values["joy"] = 80.0
        b0 = a.baseline["joy"]
        a.decay(100.0)
        self.assertGreater(a.baseline["joy"], b0)   # baseline подтянулся к значению

    def test_antagonist_suppression_and_lock(self):
        a = Affect()
        a.values["joy"] = 80.0
        a.values["sadness"] = 20.0
        a.apply({"joy": 0.0})                      # запускает разрешение антагонистов
        self.assertLess(a.values["sadness"], 20.0)
        locked = a.values["sadness"]
        a.apply({"sadness": 50.0})                 # лок 3 хода — прибавка игнорируется
        self.assertAlmostEqual(a.values["sadness"], locked, places=6)

    def test_clamp(self):
        a = Affect()
        a.apply({"joy": 500})
        self.assertEqual(a.values["joy"], 100.0)
        a.apply({"anger": -500})
        self.assertEqual(a.values["anger"], 0.0)


class TestDrives(unittest.TestCase):
    def test_accumulate_and_satisfy(self):
        ds = DriveSet.default()
        ds.tick(10.0, now=100.0)                   # 10 часов голодания
        self.assertAlmostEqual(ds.drives["curiosity"].value, 0.8, places=6)
        ds.tick(1.0, now=110.0, satisfied=("curiosity",))
        self.assertLess(ds.drives["curiosity"].value, 0.8)
        self.assertEqual(ds.drives["curiosity"].urgency(110.2), 0.0)  # кулдаун (0.5 ч)
        self.assertGreater(ds.drives["curiosity"].urgency(200.0), 0.0)

    def test_top(self):
        ds = DriveSet.default()
        ds.tick(5.0, now=50.0)
        name, val = ds.top(now=50.0, k=1)[0]
        self.assertEqual(name, "curiosity")        # у неё самый быстрый набор
        self.assertGreater(val, 0)


class TestEnergy(unittest.TestCase):
    def test_regen_overflow(self):
        e = Energy()
        e.spend(20.0)
        self.assertEqual(e.reserve, 0.0)
        e.tick(1.0)
        self.assertAlmostEqual(e.reserve, 10.0)
        e.tick(2.0)
        self.assertEqual(e.reserve, RESERVE_MAX)
        self.assertGreater(e.bank, 0.0)
        self.assertLessEqual(e.bank, BANK_MAX)

    def test_bank_half_life(self):
        e = Energy(reserve=0.0, bank=40.0)
        e.tick(12.0)                                # реген 120 → 20 в резерв, 40 в банк (кап 60), банк ещё и распался
        self.assertLessEqual(e.bank, BANK_MAX)

    def test_spend_and_sleep(self):
        e = Energy(reserve=5.0, bank=10.0)
        self.assertTrue(e.spend(12.0))
        self.assertAlmostEqual(e.reserve, 0.0)
        self.assertAlmostEqual(e.bank, 3.0)
        self.assertFalse(e.spend(100.0))
        self.assertTrue(e.is_sleepy())


if __name__ == "__main__":
    unittest.main(verbosity=2)
