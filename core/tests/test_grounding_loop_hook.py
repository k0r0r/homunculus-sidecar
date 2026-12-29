"""Тесты loop-хука grounding (v0.7, Дональд): BOOT/DREAM_EXIT + инерция.

Хук включается флагом meta['grounding_params']['auto']=true; без флага
поведение v0.6b не меняется (выход run_once без новых ключей).
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from homunculus import db, loop


class _Base(unittest.TestCase):
    def setUp(self):
        fd, self.tmp = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.conn = db.connect(self.tmp)
        loop._GROUNDING_BOOTED = set()

    def tearDown(self):
        self.conn.close()
        for ext in ("", "-wal", "-shm", ".anchor.json", ".soul-lease"):
            try:
                os.unlink(self.tmp[:-3] + ext if ext.startswith(".") else self.tmp + ext)
            except OSError:
                pass

    def _enable_auto(self, **extra):
        params = {"auto": True, **extra}
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES('grounding_params', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (json.dumps(params),))
        self.conn.commit()


class AutoFlagOff(_Base):
    def test_off_is_v06b_behaviour(self):
        out = loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        self.assertNotIn("grounding_boot", out)
        self.assertIsNone(loop._grounding_inertia(self.conn))
        # даже при явном вызове хелперов флаг выключен
        self.assertFalse(loop._grounding_auto(self.conn))


class BootAndInertia(_Base):
    def test_boot_once_then_ticks(self):
        self._enable_auto()
        out1 = loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        gb = out1.get("grounding_boot") or {}
        self.assertEqual(gb.get("scenario"), "COLD_BOOT")   # S=0.95, инерция 3 тика
        self.assertNotIn("error", gb)
        self.assertEqual(gb.get("inertia_ticks"), 3)
        st = loop._grounding_inertia(self.conn)
        self.assertEqual(st, {"ticks": 3, "since": 0})
        self.assertTrue(loop._grounding_beliefs_blocked(self.conn))
        # второй тик: boot-пробуждения нет, since растёт
        out2 = loop.run_once(self.conn, now=1001.0, dt=0.0, has_events=False)
        self.assertNotIn("grounding_boot", out2)
        self.assertEqual(loop._grounding_inertia(self.conn)["since"], 1)
        loop._grounding_tick(self.conn)
        loop._grounding_tick(self.conn)
        self.assertFalse(loop._grounding_beliefs_blocked(self.conn))
        # anchor.json появился после COLD_BOOT
        self.assertTrue(os.path.exists(self.tmp[:-3] + ".anchor.json"))

    def test_dream_exit_wake(self):
        self._enable_auto()
        loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)   # BOOT
        res = loop._grounding_wake(self.conn, 1005.0, reason="dream_exit")
        self.assertEqual(res.get("reason"), "dream_exit")
        self.assertIn(res.get("scenario"), ("NORMAL", "COLD_BOOT"))
        self.assertNotIn("error", res)

    def test_grounding_error_does_not_break_tick(self):
        # ломаем grounding_params (не JSON) — auto=False, тик живёт
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES('grounding_params', 'not-json') "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value")
        self.conn.commit()
        out = loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        self.assertIn("action", out)


class PerDbBootAndClock(_Base):
    def test_boot_per_db_not_per_process(self):
        """rev3: BOOT — на БД, а не на процесс: две базы в одном процессе обе пробуждаются."""
        self._enable_auto()
        loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        fd2, tmp2 = tempfile.mkstemp(suffix=".db")
        os.close(fd2)
        try:
            conn2 = db.connect(tmp2)
            conn2.execute(
                "INSERT INTO meta(key, value) VALUES('grounding_params', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (json.dumps({"auto": True}),))
            conn2.commit()
            out2 = loop.run_once(conn2, now=1000.0, dt=0.0, has_events=False)
            gb = out2.get("grounding_boot") or {}
            self.assertEqual(gb.get("scenario"), "COLD_BOOT", out2)
            # повторный тик уже не делает boot
            out3 = loop.run_once(conn2, now=1001.0, dt=0.0, has_events=False)
            self.assertNotIn("grounding_boot", out3)
            conn2.close()
        finally:
            try:
                os.unlink(tmp2)
            except OSError:
                pass

    def test_snapshot_wall_ns_pinned_to_now(self):
        """rev3: wall_ns слепка = now из loop (не реальное время) -> gap честный."""
        self._enable_auto()
        loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        a = json.loads(self.conn.execute(
            "SELECT value FROM meta WHERE key='anchor'").fetchone()["value"])
        self.assertEqual(int(a["last_snapshot"]["wall_ns"]), 1000 * 10 ** 9)
        # второй такт: gap ровно 60 с, сценарий не ломается часами
        loop.run_once(self.conn, now=1060.0, dt=0.0, has_events=False)
        res = loop._grounding_wake(self.conn, 1060.0, reason="probe")
        self.assertNotIn("error", res)
        self.assertEqual(res.get("scenario"), "NORMAL", res)
        self.assertAlmostEqual(float(res.get("gap_s") or 0.0), 60.0, delta=2.0)

    def test_dream_exit_uses_pinned_wall(self):
        self._enable_auto()
        loop.run_once(self.conn, now=1000.0, dt=0.0, has_events=False)
        loop._grounding_wake(self.conn, 1000.0, reason="boot")
        from homunculus.grounding import persist
        from homunculus.grounding.providers import collect_snapshot
        snap = collect_snapshot(self.conn, clock=loop._WallPinnedClock(1000 * 10 ** 9))
        persist.write_pre_sleep_snapshot(self.conn, now=1000.0, planned_sleep_s=0.0,
                                         snapshot=snap)
        res = loop._grounding_wake(self.conn, 13600.0, reason="dream_exit")
        self.assertEqual(res.get("scenario"), "OVERSLEPT", res)
        self.assertAlmostEqual(float(res.get("gap_s") or 0.0), 12600.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
