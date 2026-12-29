"""test_grounding_providers.py — v0.7 grounding: часть Алины.

Проверяется:
  1) контракт ProprioceptiveSnapshot (roundtrip, все поля ТЗ, без сырых id);
  2) пробы: place_hash детерминирован/солёный, sanity полей, битый файл БД,
     изоляция ошибок секции, отсутствие файлов /proc не роняет;
  3) перф-бюджет: p95 сбора слепка <= 50 мс (ТЗ, раздел 1);
  4) персист: init_anchor (COLD_BOOT), save/load с якорем новее БД (защита
     от отката БД), атомарная запись, bump_epoch, embodiment_log, EMA, pre_sleep;
  5) запрещённое: ни subprocess, ни socket/urllib в модулях grounding.
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from homunculus import db
from homunculus.grounding import contracts as gc
from homunculus.grounding import persist as gp
from homunculus.grounding import providers as gv


def _fresh(td: str):
    path = os.path.join(td, "c.db")
    return db.connect(path), Path(path)


class TestContracts(unittest.TestCase):
    def test_snapshot_roundtrip(self):
        s = gc.ProprioceptiveSnapshot(
            place_hash="a" * 64, os_family="Linux", arch="x86_64", cores_eff=8,
            ram_total=1000, ram_avail_frac=0.5, load_norm=0.1, disk_free_frac=0.4,
            vram_free_frac=None, body_uuid="b", lineage_id="l", instance_epoch=2,
            db_ident=(1, 2), db_size=10, wal_size=0, user_version=10,
            quick_header_ok=True, soul_hash="s", energy_reserve=5.0, energy_bank=1.0,
            backlog_events=3, llm_tps_ema=12.5, wall_ns=1, mono_ns=2, boot_ns=3,
            unbiased_ns=None, tick_seq=7)
        d = s.to_dict()
        self.assertEqual(d["db_ident"], [1, 2])
        self.assertEqual(gc.ProprioceptiveSnapshot.from_dict(d), s)

    def test_scenarios_priority_and_poignancy(self):
        self.assertEqual(gc.SCENARIO_PRIORITY[0], gc.SCENARIO_COLD_BOOT)
        self.assertEqual(gc.SCENARIO_PRIORITY[1], gc.SCENARIO_FORK)
        self.assertEqual(gc.SCENARIO_PRIORITY[-1], gc.SCENARIO_NORMAL)
        for sc in gc.SCENARIO_PRIORITY:
            p = gc.SCENARIO_POIGNANCY[sc]
            self.assertTrue(1 <= p <= 10, (sc, p))


class TestPlaceHash(unittest.TestCase):
    def test_deterministic_and_salted(self):
        h1 = gv.place_hash("s1")
        h2 = gv.place_hash("s1")
        h3 = gv.place_hash("s2")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 64)
        int(h1, 16)                       # только hex, сырых идентификаторов нет

    def test_no_raw_host_ids_in_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            gp.init_anchor(conn)
            s = gv.collect_snapshot(conn)
            keys = set(s.to_dict().keys())
            for bad in ("hostname", "machine_id", "machine-id", "cpu_model", "salt"):
                self.assertNotIn(bad, keys)
            # в JSON снапшота не должно быть имени хоста как подстроки
            blob = json.dumps(s.to_dict(), ensure_ascii=False)
            self.assertNotIn(os.uname().nodename, blob)
            conn.close()


class TestProbes(unittest.TestCase):
    def test_snapshot_fields_sane(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            a = gp.init_anchor(conn)
            s = gv.collect_snapshot(conn)
            self.assertTrue(s.quick_header_ok)
            self.assertEqual(s.user_version, 10)
            self.assertEqual(s.body_uuid, a["body_uuid"])
            self.assertEqual(s.lineage_id, a["lineage_id"])
            self.assertEqual(s.instance_epoch, 0)
            self.assertTrue(1 <= s.cores_eff <= (os.cpu_count() or 1))
            self.assertGreater(s.ram_total, 0)
            self.assertTrue(0.0 <= s.ram_avail_frac <= 1.0)
            self.assertTrue(0.0 <= s.disk_free_frac <= 1.0)
            self.assertTrue(s.db_ident is not None and s.db_ident[1] > 0)
            self.assertGreater(s.wall_ns, 0)
            self.assertGreater(s.mono_ns, 0)
            self.assertGreater(s.boot_ns, 0)
            self.assertEqual(s.probe_errors, ())
            self.assertLess(s.collected_ms, 50.0)
            if s.vram_free_frac is not None:
                self.assertTrue(0.0 <= s.vram_free_frac <= 1.0)
            conn.close()

    def test_quick_header_detects_corrupt_db_file(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            conn.close()
            conn2 = db.connect(str(p))
            # подменяем первые 16 байт (в синтетическом тесте файл закрыт)
            bad = p.with_name("bad.db")
            bad.write_bytes(b"NOT SQLITE AT ALL" + b"\x00" * 32)
            self.assertFalse(gv._quick_header_ok(bad))
            self.assertTrue(gv._quick_header_ok(p))
            conn2.close()

    def test_missing_proc_files_do_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            with mock.patch.object(gv, "_read_text", return_value=None):
                s = gv.collect_snapshot(conn)
            self.assertEqual(s.probe_errors, ())
            self.assertGreater(s.ram_total, 0)          # sysconf fallback
            self.assertTrue(s.load_norm >= 0.0)
            conn.close()

    def test_section_error_is_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            with mock.patch.object(gv, "probe_soma", side_effect=RuntimeError("boom")):
                s = gv.collect_snapshot(conn)
            self.assertEqual(len(s.probe_errors), 1)
            self.assertIn("RuntimeError", s.probe_errors[0])
            self.assertEqual(s.place_hash, gv.place_hash(gp.DEFAULT_SALT))
            conn.close()

    def test_clock(self):
        c = gv.SystemClock()
        now = time.time_ns()
        self.assertLess(abs(c.wall_ns() - now), 5_000_000_000)
        self.assertGreater(c.mono_ns(), 0)
        self.assertGreater(c.boot_ns(), 0)
        u = c.unbiased_ns()
        self.assertTrue(u is None or u >= 0)

    def test_soul_hash_from_file(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            soul = Path(td) / "SOUL.md"
            soul.write_text("я — гомункул", encoding="utf-8")
            s = gv.collect_snapshot(conn, params={"soul_path": str(soul)})
            self.assertEqual(len(s.soul_hash), 64)
            soul.write_text("я — другой гомункул", encoding="utf-8")
            s2 = gv.collect_snapshot(conn, params={"soul_path": str(soul)})
            self.assertNotEqual(s.soul_hash, s2.soul_hash)
            conn.close()

    def test_llm_tps_ema_from_telemetry(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            conn.execute(
                "INSERT INTO llm_calls(ts, kind, ok, latency_ms, response_tokens)"
                " VALUES(1, 'thought', 1, 1000, 50)")
            conn.execute(
                "INSERT INTO llm_calls(ts, kind, ok, latency_ms, response_tokens)"
                " VALUES(2, 'thought', 1, 2000, 100)")
            conn.execute(
                "INSERT INTO llm_calls(ts, kind, ok, latency_ms, response_tokens)"
                " VALUES(3, 'thought', 0, 100, 0)")
            conn.commit()
            self.assertAlmostEqual(gv._llm_tps_ema(conn), 0.3 * 50 + 0.7 * 50, places=1)
            conn.close()


class TestPerfBudget(unittest.TestCase):
    def test_p95_under_50ms(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn)
            for _ in range(5):                       # прогрев кэшей/страниц
                gv.collect_snapshot(conn)
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                gv.collect_snapshot(conn)
                times.append((time.perf_counter() - t0) * 1000.0)
            times.sort()
            p50 = statistics.median(times)
            p95 = times[int(0.95 * len(times)) - 1]
            mx = times[-1]
            print(f"\n[grounding] collect_snapshot ms: p50={p50:.2f} p95={p95:.2f} max={mx:.2f}")
            self.assertLessEqual(p95, 50.0, f"p95={p95:.2f} мс > 50 мс")
            conn.close()


class TestAnchorPersist(unittest.TestCase):
    def test_init_creates_identity_and_anchor_file(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            a = gp.init_anchor(conn)
            self.assertTrue(a["_created"])
            self.assertEqual(len(a["body_uuid"]), 36)
            self.assertEqual(len(a["lineage_id"]), 36)
            self.assertEqual(len(a["salt"]), 32)
            f = Path(td) / "c.anchor.json"
            self.assertTrue(f.exists())
            d = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual(d["body_uuid"], a["body_uuid"])
            # повторный init ничего не пересоздаёт
            b = gp.init_anchor(conn)
            self.assertFalse(b["_created"])
            self.assertEqual(b["body_uuid"], a["body_uuid"])
            conn.close()

    def test_save_load_roundtrip_and_epoch(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0)
            gp.bump_epoch(conn, ts=200.0, reason="reboot")
            cur = gp.load_anchor(conn)
            self.assertEqual(cur["instance_epoch"], 1)
            self.assertEqual(cur["epoch_reason"], "reboot")
            self.assertEqual(cur["_source"], "db")

    def test_file_newer_than_db_is_used_rollback_guard(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            a = gp.init_anchor(conn, ts=100.0)
            # «откат БД»: meta и body_anchor откатываем к старому состоянию,
            # внешний файл остаётся новым
            old = dict(a)
            old.pop("_crated", None)
            old["saved_wall_ns"] = 1
            old["instance_epoch"] = 0
            conn.execute("UPDATE meta SET value=? WHERE key=?",
                         (json.dumps(old), gp.META_ANCHOR))
            conn.execute("DELETE FROM body_anchor")
            conn.commit()
            cur = gp.load_anchor(conn)
            self.assertEqual(cur["_source"], "file")
            self.assertTrue(cur["_meta_behind"])
            self.assertEqual(cur["body_uuid"], a["body_uuid"])

    def test_meta_missing_file_only(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            a = gp.init_anchor(conn)
            conn.execute("DELETE FROM meta WHERE key=?", (gp.META_ANCHOR,))
            conn.commit()
            cur = gp.load_anchor(conn)
            self.assertEqual(cur["_source"], "file")
            self.assertTrue(cur["_meta_behind"])
            self.assertEqual(cur["body_uuid"], a["body_uuid"])

    def test_atomic_write_no_tmp_left(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            a = gp.init_anchor(conn)
            gp.save_anchor(conn, a)
            gp.save_anchor(conn, a)
            leftovers = [x.name for x in Path(td).iterdir() if ".tmp." in x.name]
            self.assertEqual(leftovers, [])

    def test_anchor_path_per_db_stem(self):
        with tempfile.TemporaryDirectory() as td:
            conn, p = _fresh(td)
            gp.init_anchor(conn)
            self.assertTrue((Path(td) / "c.anchor.json").exists())
            self.assertEqual(gp.anchor_path(conn), Path(td) / "c.anchor.json")
            conn.close()


class TestEmbodimentLedger(unittest.TestCase):
    def test_log_and_ema(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            rid = gp.log_embodiment(conn, ts=10.0, place_hash="h1", gap_s=3600.0,
                                    surprise=0.4, klass="OVERSLEPT",
                                    drift={"ram": -0.1})
            self.assertGreater(rid, 0)
            rows = gp.recent_embodiment(conn, 5)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["class"], "OVERSLEPT")
            st = gp.update_embodiment_state(conn, surprise=0.4, drift=0.2,
                                            place_hash="h1", alpha=0.5, now=10.0)
            self.assertEqual(st["n"], 1)
            self.assertAlmostEqual(st["surprise_ema"], 0.4)
            st = gp.update_embodiment_state(conn, surprise=0.0, drift=0.0,
                                            place_hash="h2", alpha=0.5, now=20.0)
            self.assertEqual(st["n"], 2)
            self.assertAlmostEqual(st["surprise_ema"], 0.2)
            self.assertEqual(st["place_changes"], 1)
            self.assertEqual(len(st["place_history"]), 2)
            conn.close()


class TestPreSleep(unittest.TestCase):
    def test_write_read_clear(self):
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            gp.init_anchor(conn, ts=100.0)
            rec = gp.write_pre_sleep_snapshot(conn, now=500.0, planned_sleep_s=3600)
            self.assertEqual(rec["ts"], 500.0)
            self.assertEqual(rec["planned_sleep_s"], 3600.0)
            self.assertIn("place_hash", rec["snapshot"])
            got = gp.get_pre_sleep(conn)
            self.assertEqual(got["ts"], 500.0)
            a = gp.load_anchor(conn)
            self.assertEqual(a["last_sleep_ts"], 500.0)
            self.assertEqual(a["planned_sleep_s"], 3600.0)
            gp.clear_pre_sleep(conn)
            self.assertIsNone(gp.get_pre_sleep(conn))
            conn.close()

    def test_pre_sleep_without_anchor_does_not_create_it(self):
        """До COLD_BOOT (anchor нет) pre_sleep пишется в meta, но якорь не создаётся:
        COLD_BOOT остаётся за оркестратором (G1), а не за сном."""
        with tempfile.TemporaryDirectory() as td:
            conn, _ = _fresh(td)
            rec = gp.write_pre_sleep_snapshot(conn, now=1.0)
            self.assertEqual(rec["ts"], 1.0)
            self.assertIsNotNone(gp.get_pre_sleep(conn))
            self.assertEqual(gp.load_anchor(conn)["_source"], "none")
            self.assertFalse((Path(td) / "c.anchor.json").exists())
            conn.close()


class TestNoForbiddenInGrounding(unittest.TestCase):
    def test_no_subprocess_network(self):
        root = Path(gv.__file__).parent
        bad = ("import subprocess", "from subprocess", "import socket",
               "import urllib", "import requests", "http.client", "os.system",
               "os.popen")
        for f in root.glob("*.py"):
            src = f.read_text(encoding="utf-8")
            for b in bad:
                self.assertNotIn(b, src, f"{f.name}: запрещено «{b}»")


if __name__ == "__main__":
    unittest.main()
