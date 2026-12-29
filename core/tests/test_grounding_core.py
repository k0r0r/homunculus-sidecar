"""test_grounding_core.py — v0.7 grounding, часть Дональда: T1–T12.

Проверяет замороженную математику (core.py), гейт личности (identity.py) и
оркестрацию (orchestrator.py): «Где я?» строго до «Кто я?».

T1  COLD_BOOT        T7  FORK
T2  NORMAL (LLM=0)   T8  откат часов (clock_resync)
T3  OVERSLEPT        T9  suspension (пауза VM)
T4  REBOOTED         T10 инерция сна / рампа доверия
T5  MIGRATED         T11 G2 Orient: LLM=0 в NORMAL, 1 вызов при высоком S
T6  AMNESIAC         T12 идемпотентность события system.awakening
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace

from homunculus import db
from homunculus.grounding import core, orchestrator, persist
from homunculus.grounding.contracts import (
    IDENTITY_DEGRADED_READONLY,
    IDENTITY_FROZEN,
    IDENTITY_FULL,
    SCENARIO_AMNESIAC,
    SCENARIO_COLD_BOOT,
    SCENARIO_DISORIENTED,
    SCENARIO_FORK,
    SCENARIO_MIGRATED,
    SCENARIO_NORMAL,
    SCENARIO_OVERSLEPT,
    SCENARIO_REBOOTED,
    GroundingToken,
    ProprioceptiveSnapshot,
)
from homunculus.grounding.identity import IdentityLoader
from homunculus.grounding.providers import collect_snapshot


class FakeClock:
    def __init__(self, wall_ns: int, mono_ns: int | None = None,
                 boot_ns: int | None = None, unbiased_ns: int | None = None):
        self._wall = int(wall_ns)
        self._mono = int(mono_ns if mono_ns is not None else wall_ns)
        self._boot = int(boot_ns if boot_ns is not None else self._mono)
        self._unb = unbiased_ns

    def wall_ns(self) -> int:
        return self._wall

    def mono_ns(self) -> int:
        return self._mono

    def boot_ns(self) -> int:
        return self._boot

    def unbiased_ns(self):
        return self._unb


def fresh(td: str):
    return db.connect(os.path.join(td, "cortex.db"))


def snap_dict(**over) -> dict:
    """Минимальный слепок: реальные поля + переопределения."""
    with tempfile.TemporaryDirectory() as td:
        conn = fresh(td)
        base = collect_snapshot(conn, clock=FakeClock(1_700_000_000_000_000_000)).to_dict()
        conn.close()
    base.update(over)
    return base


class _Base(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.conn = fresh(self.td.name)
        self.t0 = 1_800_000_000.0
        self.clock = FakeClock(int(self.t0 * 1e9))

    def tearDown(self):
        try:
            self.conn.close()
        finally:
            self.td.cleanup()

    def cold_wake(self, **kw):
        return orchestrator.wake(self.conn, clock=self.clock, now=self.t0, **kw)

    def prev_snap(self) -> dict:
        a = persist.load_anchor(self.conn)
        return dict(a["last_snapshot"])


# ===========================================================================
# T1 COLD_BOOT
# ===========================================================================
class T1ColdBoot(_Base):
    def test_t1_cold_boot(self):
        calls = []
        r = self.cold_wake(orient_fn=lambda p: calls.append(p) or "ориентир")
        self.assertEqual(r.report.scenario, SCENARIO_COLD_BOOT)
        self.assertEqual(r.report.poignancy, 7)
        self.assertEqual(r.report.identity_mode, IDENTITY_FULL)
        self.assertTrue(r.identity.loaded)
        self.assertEqual(r.identity.mode, IDENTITY_FULL)
        a = persist.load_anchor(self.conn)
        self.assertTrue(a.get("body_uuid"))
        self.assertTrue(a.get("lineage_id"))
        self.assertTrue(a.get("salt"))
        # событие и мысль-мост
        n_ev = self.conn.execute(
            "SELECT COUNT(*) c FROM events WHERE kind='system.awakening'").fetchone()["c"]
        self.assertEqual(n_ev, 1)
        n_th = self.conn.execute(
            "SELECT COUNT(*) c FROM thoughts WHERE motive='awakening'").fetchone()["c"]
        self.assertEqual(n_th, 1)
        self.assertIn("Пробуждение", r.report.bridge_text)
        self.assertTrue(core.verify_token(r.token))
        # G2: при COLD_BOOT surprise 0.95 >= T_high, но LLM только по orient_fn
        self.assertTrue(r.report.orient_called)
        self.assertEqual(len(calls), 1)          # без SOUL — один вызов
        self.assertNotIn("SOUL", calls[0])

    def test_t1b_second_wake_is_normal(self):
        r1 = self.cold_wake()
        self.assertEqual(r1.report.scenario, SCENARIO_COLD_BOOT)
        self.clock = FakeClock(int((self.t0 + 30) * 1e9))
        r2 = orchestrator.wake(self.conn, clock=self.clock, now=self.t0 + 30)
        self.assertEqual(r2.report.scenario, SCENARIO_NORMAL)


# ===========================================================================
# T2 NORMAL, LLM=0
# ===========================================================================
class T2Normal(_Base):
    def test_t2_normal_no_llm(self):
        self.cold_wake()
        calls = []
        self.clock = FakeClock(int((self.t0 + 30) * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=self.t0 + 30,
                              orient_fn=lambda p: calls.append(p) or "x")
        self.assertEqual(r.report.scenario, SCENARIO_NORMAL)
        self.assertEqual(r.report.poignancy, 1)
        self.assertEqual(len(calls), 0)           # 0 LLM в штатном прогоне
        self.assertFalse(r.report.orient_called)
        self.assertTrue(r.identity.loaded)
        self.assertLess(r.report.surprise, 0.05)


# ===========================================================================
# T3 OVERSLEPT
# ===========================================================================
class T3Oversleep(_Base):
    def test_t3_oversleep(self):
        self.cold_wake()
        prev = self.prev_snap()
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        # +5 часов; тело то же
        t1 = self.t0 + 5 * 3600
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_OVERSLEPT)
        self.assertEqual(r.report.poignancy, 4)
        self.assertAlmostEqual(r.report.gap_s, 5 * 3600, delta=5)
        self.assertTrue(r.identity.loaded)
        # лёгкий позитив (S < T_lo, gap > 1 ч)
        self.assertLess(r.report.surprise, core.DEFAULT_CORE_PARAMS["t_lo"])
        eff = core.plan_effects(SCENARIO_OVERSLEPT, 0.0, 5 * 3600.0)
        self.assertAlmostEqual(eff["drive_deltas"]["connection"], 0.05)
        self.assertAlmostEqual(eff["affect_deltas"]["trust"], 3.0)
        self.assertIn("ч", r.report.bridge_text)


# ===========================================================================
# T4 REBOOTED
# ===========================================================================
class T4Rebooted(_Base):
    def test_t4_rebooted(self):
        # prev: аптайм 1000 с; cur: аптайм 50 с (после ребута) — boot упал
        self.cold_wake()
        prev = self.prev_snap()
        prev.update({"wall_ns": int(self.t0 * 1e9), "mono_ns": int(self.t0 * 1e9),
                     "boot_ns": 1000_000_000_000})
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        t1 = self.t0 + 60
        self.clock = FakeClock(int(t1 * 1e9), mono_ns=int(t1 * 1e9),
                               boot_ns=50_000_000_000)
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_REBOOTED)
        self.assertTrue(r.report.host_rebooted)
        self.assertEqual(r.report.poignancy, 6)
        self.assertTrue(r.identity.loaded)
        a = persist.load_anchor(self.conn)
        self.assertEqual(int(a["instance_epoch"]), 1)


# ===========================================================================
# T5 MIGRATED
# ===========================================================================
class T5Migrated(_Base):
    def test_t5_migrated(self):
        self.cold_wake()
        prev = self.prev_snap()
        prev["place_hash"] = "deadbeef" * 8
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        t1 = self.t0 + 60
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_MIGRATED)
        self.assertEqual(r.report.identity_mode, IDENTITY_FULL)
        self.assertTrue(r.identity.loaded)
        self.assertGreater(r.report.surprise, 0.5)
        eff = core.plan_effects(SCENARIO_MIGRATED, 0.7, 60.0)
        self.assertGreater(eff["drive_deltas"]["curiosity"], 0)
        self.assertGreater(eff["affect_deltas"]["anticipation"], 0)


# ===========================================================================
# T6 AMNESIAC
# ===========================================================================
class T6Amnesiac(_Base):
    def test_t6_amnesiac_soul_changed(self):
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('grounding_params', ?)",
            (json.dumps({"soul_hash": "aaa"}),))
        self.conn.commit()
        self.cold_wake()
        prev = self.prev_snap()
        self.assertIn("soul_hash", prev)
        # подменяем soul_hash в слепке -> личность изменена
        prev["soul_hash"] = "zzz"
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        t1 = self.t0 + 60
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_AMNESIAC)
        self.assertEqual(r.report.identity_mode, IDENTITY_DEGRADED_READONLY)
        self.assertFalse(r.identity.loaded)
        self.assertEqual(r.identity.mode, IDENTITY_DEGRADED_READONLY)
        self.assertTrue(r.identity.restore_task)
        self.assertFalse(r.identity.halted)

    def test_t6b_amnesiac_bad_header(self):
        self.cold_wake()
        prev = self.prev_snap()
        prev["quick_header_ok"] = True
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        # портим файл БД? проще: переопределим classify напрямую — cur с quick_header_ok=False
        cur = replace(collect_snapshot(self.conn, clock=self.clock), quick_header_ok=False)
        cmp = core.compare(cur, prev, anchor={"instance_epoch": 0})
        self.assertEqual(core.classify(cur, cmp, prev=prev, anchor={}), SCENARIO_AMNESIAC)

    def test_t6c_amnesiac_db_rollback(self):
        """Внешний anchor.json новее meta (БД откатана) -> AMNESIAC."""
        self.cold_wake()
        a = persist.load_anchor(self.conn)
        fake = dict(a)
        fake["saved_wall_ns"] = int(a["saved_wall_ns"]) + 10_000_000_000
        p = persist.anchor_path(self.conn)
        p.write_text(json.dumps(fake), encoding="utf-8")
        loaded = persist.load_anchor(self.conn)
        self.assertTrue(loaded.get("_meta_behind"))
        cur = collect_snapshot(self.conn, clock=self.clock)
        cmp = core.compare(cur, self.prev_snap(), anchor=loaded)
        self.assertEqual(core.classify(cur, cmp, prev=self.prev_snap(), anchor=loaded),
                         SCENARIO_AMNESIAC)


# ===========================================================================
# T7 FORK
# ===========================================================================
class T7Fork(_Base):
    def test_t7_fork_identity_frozen(self):
        self.cold_wake()
        a = persist.load_anchor(self.conn)
        a["soul_lease"] = {
            "place_hash": "elsewhere" * 4,
            "expires_ns": int((self.t0 + 3600) * 1e9),
        }
        persist.save_anchor(self.conn, a, ts=self.t0)
        t1 = self.t0 + 30
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_FORK)
        self.assertEqual(r.report.identity_mode, IDENTITY_FROZEN)
        self.assertFalse(r.identity.loaded)
        self.assertEqual(r.identity.mode, IDENTITY_FROZEN)
        self.assertTrue(r.identity.halted)
        self.assertEqual(r.report.poignancy, 10)

    def test_t7b_expired_lease_not_fork(self):
        self.cold_wake()
        a = persist.load_anchor(self.conn)
        a["soul_lease"] = {"place_hash": "elsewhere" * 4,
                           "expires_ns": 1}          # истёк
        persist.save_anchor(self.conn, a, ts=self.t0)
        t1 = self.t0 + 30
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertNotEqual(r.report.scenario, SCENARIO_FORK)


# ===========================================================================
# T8 откат часов
# ===========================================================================
class T8ClockResync(_Base):
    def test_t8_clock_rollback(self):
        self.cold_wake()
        prev = self.prev_snap()
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        # часы ушли назад на 5 с
        t1 = self.t0 - 5
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertTrue(r.report.clock_resync)
        self.assertAlmostEqual(r.report.gap_s, 0.0, places=6)   # не разрыв
        self.assertEqual(r.report.scenario, SCENARIO_DISORIENTED)
        self.assertTrue(r.identity.loaded)                      # не паника
        self.assertIn("clock_resync", core.compare(
            collect_snapshot(self.conn, clock=self.clock), prev,
            anchor={})["channel_errors"]["time"])


# ===========================================================================
# T9 suspension
# ===========================================================================
class T9Suspension(_Base):
    def test_t9_suspension(self):
        self.cold_wake()
        prev = self.prev_snap()
        prev.update({"wall_ns": int(self.t0 * 1e9), "mono_ns": int(self.t0 * 1e9),
                     "boot_ns": 1000_000_000_000})
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        t1 = self.t0 + 100
        # boot вырос на 100 с, mono — на 10 с -> пауза VM 90 с
        self.clock = FakeClock(int(t1 * 1e9), mono_ns=int((self.t0 + 10) * 1e9),
                               boot_ns=1000_000_000_000 + 100_000_000_000)
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertGreaterEqual(r.report.suspension_s, 60)
        self.assertGreaterEqual(r.report.suspend_debt, 90)
        self.assertEqual(r.report.scenario, SCENARIO_DISORIENTED)
        self.assertTrue(r.identity.loaded)


# ===========================================================================
# T10 инерция сна / рампа доверия
# ===========================================================================
class T10Inertia(_Base):
    def test_t10_inertia_ramp(self):
        eff = core.plan_effects(SCENARIO_MIGRATED, 0.70, 60.0)
        self.assertEqual(eff["inertia_ticks"], 3)         # ceil(3*0.7)
        # при S < T_lo инерции нет
        self.assertEqual(core.plan_effects(SCENARIO_NORMAL, 0.10, 30.0)["inertia_ticks"], 0)
        self.assertAlmostEqual(core.trust_ramp(0, 10), 0.1)
        self.assertAlmostEqual(core.trust_ramp(9, 10), 1.0)
        self.assertTrue(core.beliefs_blocked(3, 0))
        self.assertFalse(core.beliefs_blocked(3, 3))

    def test_t10b_inertia_after_migrated_wake(self):
        self.cold_wake()
        prev = self.prev_snap()
        prev["place_hash"] = "12345678" * 8
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0, planned_sleep_s=0.0,
                                         snapshot=prev)
        t1 = self.t0 + 60
        self.clock = FakeClock(int(t1 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        self.assertEqual(r.report.scenario, SCENARIO_MIGRATED)
        self.assertGreaterEqual(r.report.inertia_ticks, 1)


# ===========================================================================
# T11 G2 Orient: LLM=0 в NORMAL, 1 вызов при высоком S / MIGRATED
# ===========================================================================
class T11LLM(_Base):
    def test_t11_llm_zero_normal_one_orient(self):
        self.cold_wake()
        calls = []
        self.clock = FakeClock(int((self.t0 + 30) * 1e9))
        orchestrator.wake(self.conn, clock=self.clock, now=self.t0 + 30,
                          orient_fn=lambda p: calls.append(p) or "ok")
        self.assertEqual(len(calls), 0)
        # MIGRATED -> 1 вызов
        prev = self.prev_snap()
        prev["place_hash"] = "abcdef01" * 8
        persist.write_pre_sleep_snapshot(self.conn, now=self.t0 + 30,
                                         planned_sleep_s=0.0, snapshot=prev)
        t2 = self.t0 + 90
        self.clock = FakeClock(int(t2 * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=t2,
                              orient_fn=lambda p: calls.append(p) or "ориентир")
        self.assertEqual(len(calls), 1)
        self.assertTrue(r.report.orient_called)
        self.assertIn("SOUL" if False else "Факты", calls[0])

    def test_t11b_needs_orient_rules(self):
        p = core.DEFAULT_CORE_PARAMS
        self.assertFalse(core.needs_orient(SCENARIO_NORMAL, 0.1, p))
        self.assertTrue(core.needs_orient(SCENARIO_NORMAL, 0.7, p))
        self.assertTrue(core.needs_orient(SCENARIO_MIGRATED, 0.0, p))
        self.assertTrue(core.needs_orient(SCENARIO_AMNESIAC, 0.0, p))
        self.assertFalse(core.needs_orient(SCENARIO_OVERSLEPT, 0.0, p))


# ===========================================================================
# T12 идемпотентность
# ===========================================================================
class T12Idempotency(_Base):
    def test_t12_event_unique(self):
        self.cold_wake()
        # тот же момент/tick_seq ещё раз (имитация повторного вызова)
        r = orchestrator.wake(self.conn, clock=self.clock, now=self.t0)
        self.assertIn(r.report.scenario, (SCENARIO_NORMAL, SCENARIO_COLD_BOOT))
        n = self.conn.execute(
            "SELECT COUNT(*) c FROM events WHERE kind='system.awakening'").fetchone()["c"]
        self.assertEqual(n, 1)

    def test_t12b_thought_not_duplicated(self):
        r1 = self.cold_wake()
        th1 = self.conn.execute("SELECT COUNT(*) c FROM thoughts").fetchone()["c"]
        r2 = orchestrator.wake(self.conn, clock=self.clock, now=self.t0)
        th2 = self.conn.execute("SELECT COUNT(*) c FROM thoughts").fetchone()["c"]
        self.assertGreaterEqual(th1, 1)
        self.assertLessEqual(th2 - th1, 1)


# ===========================================================================
# Гейт G3 и подпись токена
# ===========================================================================
class TGate(unittest.TestCase):
    def test_gate_requires_token(self):
        with tempfile.TemporaryDirectory() as td:
            conn = fresh(td)
            loader = IdentityLoader(conn)
            with self.assertRaises(TypeError):
                loader.load(None)
            with self.assertRaises(TypeError):
                loader.load("token")
            with self.assertRaises(TypeError):
                loader.load(GroundingToken())       # пустой/поддельный
            with self.assertRaises(TypeError):
                loader.load({"scenario": "NORMAL"})
            conn.close()

    def test_forged_token_rejected(self):
        tok = core.issue_token(type("R", (), {"scenario": "NORMAL",
                                              "identity_mode": "full",
                                              "surprise": 0.0, "gap_s": 0.0})())
        self.assertTrue(core.verify_token(tok))
        bad = replace(tok, scenario=SCENARIO_FORK)
        self.assertFalse(core.verify_token(bad))

    def test_snapshot_dict_roundtrip(self):
        d = snap_dict()
        s = ProprioceptiveSnapshot.from_dict(d)
        self.assertEqual(s.to_dict(), d)
        self.assertIn("place_hash", d)
        self.assertNotIn("hostname", d)     # сырые идентификаторы хоста не утекают


# ===========================================================================
# Математика: мёртвая зона и асимметричный штраф
# ===========================================================================
class TMath(unittest.TestCase):
    def test_dead_zone_ignores_noise(self):
        base = snap_dict()
        cur = dict(base)
        cur["ram_avail_frac"] = base["ram_avail_frac"] - 0.005   # < dead_zone*scale
        c = core.compare(cur, base, anchor={})
        self.assertEqual(c["surprise"], 0.0)
        self.assertEqual(c["inertia_ticks"], 0)

    def test_bad_direction_penalised_more(self):
        base = snap_dict(ram_avail_frac=0.5)
        down = dict(base, ram_avail_frac=0.3)
        up = dict(base, ram_avail_frac=0.7)
        cd = core.compare(down, base, anchor={})
        cu = core.compare(up, base, anchor={})
        self.assertGreater(cd["surprise"], cu["surprise"])
        self.assertGreater(cd["surprise"], 0.0)

    def test_saturates_below_one(self):
        base = snap_dict()
        cur = dict(base)
        cur["place_hash"] = "x" * 32
        cur["quick_header_ok"] = False
        cur["ram_avail_frac"] = 0.0
        cur["disk_free_frac"] = 0.0
        c = core.compare(cur, base, anchor={}, params={"bad_penalty": 10.0})
        self.assertLess(c["surprise"], 1.0)
        self.assertGreaterEqual(c["surprise"], 0.5)

    def test_scenario_priority_order(self):
        order = [SCENARIO_COLD_BOOT, SCENARIO_FORK, SCENARIO_AMNESIAC, SCENARIO_MIGRATED,
                 SCENARIO_REBOOTED, SCENARIO_DISORIENTED, SCENARIO_OVERSLEPT, SCENARIO_NORMAL]
        ranks = [core.scenario_rank(s) for s in order]
        self.assertEqual(ranks, sorted(ranks))

    def test_bridge_text_deterministic(self):
        cur = snap_dict()
        t1 = core.bridge_text(SCENARIO_NORMAL, 3700.0, 3600.0, cur)
        t2 = core.bridge_text(SCENARIO_NORMAL, 3700.0, 3600.0, cur)
        self.assertEqual(t1, t2)
        self.assertIn("1 ч 1 мин", t1)
        self.assertIn("(план 1 ч)", t1)
        self.assertIn("Сценарий: NORMAL", t1)


# ===========================================================================
# T13 soul_lease: оркестратор вызывает renew_soul_lease (когда у Алины есть),
# не зовёт при FORK, не падает без функции
# ===========================================================================
class T13LeaseHook(_Base):
    def _with_renew(self, fn):
        old = getattr(persist, "renew_soul_lease", None)
        setattr(persist, "renew_soul_lease", fn)
        return old

    def _restore(self, old):
        if old is None:
            try:
                delattr(persist, "renew_soul_lease")
            except AttributeError:
                pass
        else:
            setattr(persist, "renew_soul_lease", old)

    def test_t13_renew_called_on_normal(self):
        calls = []
        old = self._with_renew(lambda conn, place, ttl, now_ns: calls.append((place, ttl, now_ns)))
        try:
            self.cold_wake()
            calls.clear()
            self.clock = FakeClock(int((self.t0 + 30) * 1e9))
            orchestrator.wake(self.conn, clock=self.clock, now=self.t0 + 30)
        finally:
            self._restore(old)
        self.assertEqual(len(calls), 1)
        place, ttl, now_ns = calls[0]
        cur = collect_snapshot(self.conn, clock=self.clock)
        self.assertEqual(place, cur.place_hash)
        self.assertEqual(ttl, 300.0)
        self.assertEqual(now_ns, int((self.t0 + 30) * 1e9))

    def test_t13_renew_not_called_on_fork(self):
        calls = []
        old = self._with_renew(lambda conn, place, ttl, now_ns: calls.append(place))
        try:
            self.cold_wake()
            a = persist.load_anchor(self.conn)
            a["soul_lease"] = {"place_hash": "elsewhere" * 4,
                               "expires_ns": int((self.t0 + 3600) * 1e9)}
            persist.save_anchor(self.conn, a, ts=self.t0)
            calls.clear()
            t1 = self.t0 + 30
            self.clock = FakeClock(int(t1 * 1e9))
            r = orchestrator.wake(self.conn, clock=self.clock, now=t1)
        finally:
            self._restore(old)
        self.assertEqual(r.report.scenario, SCENARIO_FORK)
        self.assertEqual(len(calls), 0)

    def test_t13_no_renew_fn_no_crash(self):
        self.cold_wake()
        self.clock = FakeClock(int((self.t0 + 30) * 1e9))
        r = orchestrator.wake(self.conn, clock=self.clock, now=self.t0 + 30)
        self.assertEqual(r.report.scenario, SCENARIO_NORMAL)


if __name__ == "__main__":
    unittest.main()
