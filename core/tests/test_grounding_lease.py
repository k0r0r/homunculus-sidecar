"""test_grounding_lease.py — v0.7.1: soul_lease (FORK-детектор), часть Алины.

Проверяется:
  1) renew_soul_lease: пишет meta['anchor'] + внешний JSON, expires_ns = now + ttl,
     place_hash/rnowed_ns на месте; строку в body_anchor НЕ добавляет (heartbeat,
     не смена якоря); saved_wall_ns и прочие поля якоря не трогает;
  2) без якоря (до COLD_BOOT) renew возвращает None и якорь НЕ создаёт;
  3) ttl_s=None → берётся из meta['grounding_params']['lease_ttl_s'] (дефолт 300);
  4) write_pre_sleep_snapshot отпускает lease (expires_ns=0) и НЕ создаёт lease,
     если его не было;
  5) интеграция с оркестратором: NORMAL → lease живой; FORK → lease НЕ продлён
     (улика чужого экземпляра сохраняется); плановый сон → после переезда
     MIGRATED, а не FORK.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from homunculus import db
from homunculus.grounding import contracts as gc
from homunculus.grounding import core, orchestrator, persist as gp


def _fresh(td: str):
    path = os.path.join(td, "c.db")
    return db.connect(path), Path(path)


class TestRenewSoulLease(unittest.TestCase):
    def test_renew_writes_lease_to_meta_and_file(self):
        with tempfile.TemporaryDirectory() as td:
            conn, path = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            lease = gp.renew_soul_lease(conn, "p" * 64, 300.0, 1_000_000_000_000_000_000)
            self.assertEqual(lease["place_hash"], "p" * 64)
            self.assertEqual(lease["expires_ns"],
                             1_000_000_000_000_000_000 + 300 * 10**9)
            self.assertEqual(lease["renewed_ns"], 1_000_000_000_000_000_000)
            a = gp.load_anchor(conn)
            self.assertEqual(a["soul_lease"], lease)
            fp = path.with_suffix(".anchor.json")
            self.assertTrue(fp.exists())
            import json
            disk = json.loads(fp.read_text(encoding="utf-8"))
            self.assertEqual(disk["soul_lease"], lease)
            conn.close()

    def test_renew_does_not_add_body_anchor_rows(self):
        """Продление lease = heartbeat: аудит body_anchor не растёт."""
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            n0 = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
            for i in range(5):
                gp.renew_soul_lease(conn, "p" * 64, 300.0, (1000 + i) * 10**9)
            n1 = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
            self.assertEqual(n0, n1)
            conn.close()

    def test_renew_via_save_anchor_would_add_row_control(self):
        """Контроль: save_anchor (смена якоря) строку добавляет — метод различает."""
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            n0 = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
            a = gp.load_anchor(conn)
            gp.save_anchor(conn, a, ts=200.0)
            n1 = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
            self.assertEqual(n1, n0 + 1)
            conn.close()

    def test_renew_without_anchor_returns_none_and_creates_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            conn, path = _fresh(td)
            out = gp.renew_soul_lease(conn, "p" * 64, 300.0, 10**18)
            self.assertIsNone(out)
            self.assertEqual(gp.load_anchor(conn)["_source"], "none")
            self.assertFalse(path.with_suffix(".anchor.json").exists())
            conn.close()

    def test_renew_keeps_saved_wall_ns_and_fields(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64, soul_hash="s" * 64)
            a0 = gp.load_anchor(conn)
            gp.renew_soul_lease(conn, "q" * 64, 60.0, 5 * 10**18)
            a1 = gp.load_anchor(conn)
            self.assertEqual(a1["saved_wall_ns"], a0["saved_wall_ns"])
            self.assertEqual(a1["body_uuid"], a0["body_uuid"])
            self.assertEqual(a1["soul_hash"], a0["soul_hash"])
            # lease-ключи живут только внутри soul_lease, не в корне
            self.assertNotIn("expires_ns", a1)
            self.assertEqual(a1["soul_lease"]["place_hash"], "q" * 64)
            conn.close()

    def test_renew_ttl_none_reads_grounding_params(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            gp.renew_soul_lease(conn, "p" * 64, 300.0, 10**18)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('grounding_params', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                ('{"lease_ttl_s": 42}',))
            conn.commit()
            lease = gp.renew_soul_lease(conn, "p" * 64, None, 10**18)
            self.assertEqual(lease["expires_ns"], 10**18 + 42 * 10**9)
            conn.close()


class TestSavedWallNsFreshness(unittest.TestCase):
    def test_save_anchor_moves_saved_wall_ns(self):
        """saved_wall_ns двигается при каждой записи — иначе _meta_behind мёртв."""
        import time as _t
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            a0 = gp.load_anchor(conn)
            _t.sleep(0.01)
            gp.save_anchor(conn, gp.load_anchor(conn), ts=200.0)
            a1 = gp.load_anchor(conn)
            self.assertGreater(a1["saved_wall_ns"], a0["saved_wall_ns"])
            conn.close()


class TestPreSleepReleasesLease(unittest.TestCase):
    def test_pre_sleep_sets_expires_zero(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            gp.renew_soul_lease(conn, "p" * 64, 300.0, 10**18)
            gp.write_pre_sleep_snapshot(conn, now=500.0, planned_sleep_s=3600)
            a = gp.load_anchor(conn)
            lease = a["soul_lease"]
            self.assertEqual(lease["expires_ns"], 0)
            self.assertEqual(lease["place_hash"], "p" * 64)   # кто отпустил — видно
            self.assertEqual(lease["released_ts"], 500.0)
            conn.close()

    def test_pre_sleep_without_lease_does_not_create_it(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0)
            gp.write_pre_sleep_snapshot(conn, now=500.0)
            self.assertNotIn("soul_lease", gp.load_anchor(conn))
            conn.close()

    def test_wake_after_sleep_renews_lease(self):
        """Сон отпустил lease → пробуждение снова делает его живым."""
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="p" * 64)
            gp.renew_soul_lease(conn, "p" * 64, 300.0, 10**18)
            gp.write_pre_sleep_snapshot(conn, now=500.0)
            self.assertEqual(gp.load_anchor(conn)["soul_lease"]["expires_ns"], 0)
            gp.renew_soul_lease(conn, "p" * 64, 300.0, 600 * 10**9)
            lease = gp.load_anchor(conn)["soul_lease"]
            self.assertEqual(lease["expires_ns"], 600 * 10**9 + 300 * 10**9)
            conn.close()

    def test_classify_after_sleep_is_not_fork(self):
        """Честный переезд: сон отпустил lease → MIGRATED/NORMAL, не FORK."""
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0, place_hash="a" * 64)
            gp.renew_soul_lease(conn, "a" * 64, 300.0, 10**18)
            gp.write_pre_sleep_snapshot(conn, now=500.0)
            anchor = gp.load_anchor(conn)
            cur = {"place_hash": "b" * 64, "wall_ns": 600 * 10**9}
            prev = {"place_hash": "a" * 64}
            self.assertEqual(core.classify(cur, {"cold_boot": False}, prev=prev,
                                           anchor=anchor), gc.SCENARIO_MIGRATED)
            # а живой lease чужого хоста — всё ещё FORK
            anchor["soul_lease"] = {"place_hash": "a" * 64,
                                    "expires_ns": 700 * 10**9}
            self.assertEqual(core.classify(cur, {"cold_boot": False}, prev=prev,
                                           anchor=anchor), gc.SCENARIO_FORK)
            conn.close()


class _WakeBase(unittest.TestCase):
    """Интеграция: настоящий orchestrator.wake с фейковыми часами."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.conn = db.connect(os.path.join(self.td.name, "cortex.db"))
        self.t0 = 1_800_000_000.0
        self.clock = _FakeClock(int(self.t0 * 1e9))

    def tearDown(self):
        try:
            self.conn.close()
        finally:
            self.td.cleanup()

    def wake(self, t):
        self.clock = _FakeClock(int(t * 1e9))
        return orchestrator.wake(self.conn, clock=self.clock, now=t)


class _FakeClock:
    def __init__(self, wall_ns):
        self._w = int(wall_ns)

    def wall_ns(self):
        return self._w

    def mono_ns(self):
        return self._w

    def boot_ns(self):
        return self._w

    def unbiased_ns(self):
        return None


class TestWakeLeaseIntegration(_WakeBase):
    def test_normal_wake_renews_lease(self):
        self.wake(self.t0)                       # COLD_BOOT создаёт якорь
        r = self.wake(self.t0 + 30)
        self.assertEqual(r.report.scenario, gc.SCENARIO_NORMAL)
        a = gp.load_anchor(self.conn)
        lease = a.get("soul_lease")
        self.assertIsNotNone(lease)
        self.assertEqual(lease["place_hash"], a["place_hash"])
        self.assertEqual(lease["expires_ns"], int((self.t0 + 30) * 1e9) + 300 * 10**9)
        conn = self.conn
        n_before = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
        self.wake(self.t0 + 60)
        n_after = conn.execute("SELECT COUNT(*) c FROM body_anchor").fetchone()["c"]
        # один save_anchor на пробуждение, renew строк не добавляет
        self.assertEqual(n_after, n_before + 1)

    def test_fork_wake_does_not_renew_lease(self):
        self.wake(self.t0)
        a = gp.load_anchor(self.conn)
        a["soul_lease"] = {"place_hash": "elsewhere" * 4,
                           "expires_ns": int((self.t0 + 3600) * 1e9),
                           "renewed_ns": int(self.t0 * 1e9)}
        gp.save_anchor(self.conn, a, ts=self.t0)
        r = self.wake(self.t0 + 30)
        self.assertEqual(r.report.scenario, gc.SCENARIO_FORK)
        lease = gp.load_anchor(self.conn)["soul_lease"]
        self.assertEqual(lease["place_hash"], "elsewhere" * 4)   # улика цела
        self.assertEqual(lease["expires_ns"], int((self.t0 + 3600) * 1e9))

    def test_sleep_then_wake_restores_lease(self):
        self.wake(self.t0)
        self.wake(self.t0 + 30)
        gp.write_pre_sleep_snapshot(self.conn, now=self.t0 + 60)
        self.assertEqual(gp.load_anchor(self.conn)["soul_lease"]["expires_ns"], 0)
        r = self.wake(self.t0 + 120)
        # NORMAL или OVERSLEPT (60 с паузы без плана) — но не FORK
        self.assertIn(r.report.scenario, (gc.SCENARIO_NORMAL, gc.SCENARIO_OVERSLEPT))
        lease = gp.load_anchor(self.conn)["soul_lease"]
        self.assertEqual(lease["expires_ns"],
                         int((self.t0 + 120) * 1e9) + 300 * 10**9)


if __name__ == "__main__":
    unittest.main()
