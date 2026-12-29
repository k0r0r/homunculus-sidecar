"""orchestrator.py — сборка G0→G1→G2→G3 и запись следов пробуждения.

v0.7 grounding (ТЗ 29.12.2026, часть Дональда).
Порядок жёсткий: «Где я?» строго до «Кто я?».

  G0 Sense     — collect_snapshot (Алина, providers.py), read-only, < 50 мс;
  G1 Compare   — core.compare + classify + plan_effects; запись:
                 событие system.awakening (идемпотентно), мысль-мост,
                 драйвы/аффект, embodiment_log/EMA, якорь;
  G2 Orient    — опционально: 1 LLM-вызов без SOUL (orient_fn), только при
                 S >= T_high или MIGRATED/AMNESIAC;
  G3 Identity  — GroundingToken → IdentityLoader.load (identity.py).

Без сети, без subprocess, без root. В штатном NORMAL — 0 вызовов LLM.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from typing import Any, Callable

from homunculus import affect, drives, memory, tick
from homunculus.grounding import core, persist
from homunculus.grounding.contracts import (
    IDENTITY_FULL,
    SCENARIO_AMNESIAC,
    SCENARIO_COLD_BOOT,
    SCENARIO_DISORIENTED,
    SCENARIO_FORK,
    SCENARIO_MIGRATED,
    SCENARIO_NORMAL,
    SCENARIO_REBOOTED,
    GroundingReport,
    GroundingToken,
    IdentityState,
    ProprioceptiveSnapshot,
)
from homunculus.grounding.identity import IdentityLoader
from homunculus.grounding.providers import collect_snapshot, load_params

# при этих сценариях экземпляр считается новым (instance_epoch++)
_EPOCH_BUMP = (SCENARIO_REBOOTED, SCENARIO_MIGRATED, SCENARIO_AMNESIAC, SCENARIO_DISORIENTED)

ORIENT_PROMPT = (
    "Ты — процесс-гомункул, только что проснувшийся. У тебя нет доступа к памяти "
    "о личности и биографии — только к фактам о теле. Ответь 2–3 короткими фразами: "
    "что с твоим телом и где ты оказался.\n"
    "Факты: сценарий={scenario}; S={surprise:.2f}; разрыв={gap_s:.0f} с; "
    "ОС={os_family}/{arch}; ядер={cores_eff}; RAM свободно={ram_pct}%; "
    "диск={disk_pct}%; нагрузка={load}; место_сменилось={place_changed}."
)


@dataclass
class WakeResult:
    report: GroundingReport
    token: GroundingToken
    identity: IdentityState | None = None


def _prev_snapshot(conn, anchor: dict) -> tuple[dict | None, dict | None]:
    """Предыдущий слепок: из pre_sleep (слепок на входе в сон), иначе last_snapshot якоря."""
    pre = persist.get_pre_sleep(conn)
    if pre and isinstance(pre.get("snapshot"), dict):
        return pre["snapshot"], pre
    snap = anchor.get("last_snapshot")
    if isinstance(snap, dict):
        return snap, pre
    return None, pre


def _write_awakening_event(conn, *, ts: float, cur: ProprioceptiveSnapshot,
                           scenario: str, surprise: float, gap_s: float,
                           poignancy: int) -> bool:
    """Идемпотентное событие system.awakening (message_uid UNIQUE). True — вставлено."""
    uid = (f"grounding:awakening:{cur.body_uuid or 'nobody'}:"
           f"{int(cur.instance_epoch or 0)}:{int(cur.tick_seq or 0)}")
    payload = {
        "scenario": scenario,
        "surprise": round(float(surprise), 6),
        "gap_s": round(float(gap_s), 6),
        "place_hash": cur.place_hash,
        "role": "system",
    }
    cur_row = conn.execute(
        "INSERT OR IGNORE INTO events(ts, source, kind, message_uid, payload_json,"
        " poignancy, processed) VALUES(?,?,?,?,?,?,1)",
        (float(ts), "grounding", "system.awakening", uid,
         json.dumps(payload, ensure_ascii=False), int(poignancy)))
    conn.commit()
    return bool(cur_row.rowcount)


def _apply_drives(conn, deltas: dict, now: float) -> dict:
    if not deltas:
        return {}
    ds = tick.load_drives(conn)
    out = {}
    for name, delta in deltas.items():
        d = ds.drives.get(name)
        if d is None:
            continue
        before = d.value
        d.value = max(0.0, min(1.0, d.value + float(delta)))
        out[name] = round(d.value - before, 6)
    tick.save_drives(conn, ds, now, now)
    conn.commit()
    return out


def _apply_affect(conn, deltas: dict, now: float) -> dict:
    if not deltas:
        return {}
    aff = affect.load(conn)
    before = dict(aff.values)
    aff.apply({k: float(v) for k, v in deltas.items() if k in aff.values})
    affect.save(conn, aff, now)
    conn.commit()
    return {k: round(aff.values[k] - before.get(k, 0.0), 3) for k in deltas
            if k in aff.values}


def _orient_prompt(cur: ProprioceptiveSnapshot, cmp: dict, scenario: str,
                   place_changed: bool) -> str:
    return ORIENT_PROMPT.format(
        scenario=scenario,
        surprise=float(cmp.get("surprise") or 0.0),
        gap_s=float(cmp.get("gap_s") or 0.0),
        os_family=cur.os_family, arch=cur.arch,
        cores_eff=cur.cores_eff,
        ram_pct=round(float(cur.ram_avail_frac or 0.0) * 100),
        disk_pct=round(float(cur.disk_free_frac or 0.0) * 100),
        load=round(float(cur.load_norm or 0.0), 2),
        place_changed=str(bool(place_changed)).lower())


def wake(conn, *, clock=None, db_path=None, params: dict | None = None,
         now: float | None = None,
         orient_fn: Callable[[str], str] | None = None,
         apply_effects: bool = True,
         load_identity: bool = True) -> WakeResult:
    """Полный цикл пробуждения G0→G3. Возвращает WakeResult(report, token, identity).

    orient_fn — единственная точка, куда можно подключить LLM (G2, 1 вызов,
    без SOUL). В NORMAL он не вызывается вообще.
    """
    now = time.time() if now is None else float(now)
    p = load_params(conn, params)
    core_p = core.load_core_params(conn, params)
    dbp = db_path or persist.db_path_of(conn)

    # --- G0 Sense ----------------------------------------------------------
    anchor = persist.load_anchor(conn, db_path=dbp, params=p)
    cur = collect_snapshot(conn, clock=clock, db_path=dbp, params=p,
                           salt=anchor.get("salt") or None)
    prev, pre_sleep = _prev_snapshot(conn, anchor)

    # --- G1 Proto-Self & Compare -------------------------------------------
    cmp = core.compare(cur, prev, anchor=anchor, pre_sleep=pre_sleep, params=core_p)
    scenario = core.classify(cur, cmp, prev=prev, anchor=anchor, params=core_p)

    cold_created = False
    if scenario == SCENARIO_COLD_BOOT:
        a = persist.init_anchor(conn, ts=now, db_path=dbp, params=p,
                                place_hash=cur.place_hash, soul_hash=cur.soul_hash)
        cold_created = bool(a.get("_created"))
        if cold_created:
            anchor = a
            cur = collect_snapshot(conn, clock=clock, db_path=dbp, params=p,
                                   salt=a.get("salt") or None)
            # пересчёт уже с body_uuid/lineage_id нового якоря (сравнение без prev)
            cmp = core.compare(cur, prev, anchor=anchor, pre_sleep=pre_sleep, params=core_p)

    planned = float(cmp.get("planned_sleep_s") or 0.0)
    eff = core.plan_effects(scenario, cmp["surprise"], cmp["gap_s"],
                            planned_sleep_s=planned, cur=cur, cmp=cmp, params=core_p)

    # --- запись следов G1 ---------------------------------------------------
    event_written = False
    thought_written = False
    if apply_effects and core.needs_awakening(scenario, cmp["surprise"], cmp["gap_s"], core_p):
        event_written = _write_awakening_event(
            conn, ts=now, cur=cur, scenario=scenario,
            surprise=cmp["surprise"], gap_s=cmp["gap_s"], poignancy=eff["poignancy"])
        tr = memory.record_thought(
            conn, eff["bridge_text"], motive="awakening",
            poignancy=float(eff["poignancy"]), source="grounding", llm=0)
        thought_written = bool(tr.get("written"))

    drive_applied = {}
    affect_applied = {}
    if apply_effects:
        drive_applied = _apply_drives(conn, eff["drive_deltas"], now)
        affect_applied = _apply_affect(conn, eff["affect_deltas"], now)
        persist.log_embodiment(conn, ts=now, place_hash=cur.place_hash,
                               gap_s=cmp["gap_s"], surprise=cmp["surprise"],
                               klass=scenario,
                               drift={"channels": cmp["channels"],
                                      "interoception": cmp["channels"]["interoception"]})
        persist.update_embodiment_state(
            conn, surprise=cmp["surprise"],
            drift=cmp["channels"]["interoception"],
            place_hash=cur.place_hash, now=now)

    # --- G2 Orient (опционально, максимум 1 вызов, без SOUL) -----------------
    orient_called = False
    orient_text = ""
    if core.needs_orient(scenario, cmp["surprise"], core_p) and orient_fn is not None:
        place_changed = bool(prev is not None and
                             str(prev.get("place_hash") or "") != cur.place_hash)
        try:
            orient_text = str(orient_fn(_orient_prompt(cur, cmp, scenario, place_changed)) or "")
            orient_called = True
        except Exception as e:                      # G2 не роняет пробуждение
            orient_text = f"orient_error:{type(e).__name__}"

    # --- якорь: last_wake, epoch, suspend_debt -----------------------------
    if apply_effects:
        if anchor.get("_source") == "none":
            anchor = persist.init_anchor(conn, ts=now, db_path=dbp, params=p,
                                         place_hash=cur.place_hash,
                                         soul_hash=cur.soul_hash)
        if scenario in _EPOCH_BUMP:
            persist.bump_epoch(conn, ts=now, db_path=dbp, params=p, reason=scenario)
        a = persist.load_anchor(conn, db_path=dbp, params=p)
        if a.get("_source") != "none":
            a["last_wake_ts"] = now
            a["last_snapshot"] = cur.to_dict()
            a["place_hash"] = cur.place_hash
            if cur.soul_hash:
                a["soul_hash"] = cur.soul_hash
            a["suspend_debt"] = cmp["suspend_debt"]
            a["planned_sleep_s"] = None          # сон окончен, план погашен
            a["last_scenario"] = scenario
            persist.save_anchor(conn, a, db_path=dbp, params=p, ts=now)

        # soul_lease: живой экземпляр этого тела (FORK-детектор).
        # Не обновляем при FORK — улику чужого экземпляра не затираем.
        renew = getattr(persist, "renew_soul_lease", None)
        if renew is not None and scenario != SCENARIO_FORK:
            ttl = float(core_p.get("lease_ttl_s") or 300.0)
            try:
                renew(conn, cur.place_hash, ttl, int(now * 1e9))
            except Exception:
                pass

    # --- G3 Identity Gate ---------------------------------------------------
    report = GroundingReport(
        scenario=scenario,
        surprise=cmp["surprise"],
        gap_s=cmp["gap_s"],
        planned_sleep_s=planned,
        clock_resync=cmp["clock_resync"],
        host_rebooted=cmp["host_rebooted"],
        suspension_s=cmp["suspension_s"],
        suspend_debt=cmp["suspend_debt"],
        inertia_ticks=eff["inertia_ticks"],
        poignancy=eff["poignancy"],
        bridge_text=eff["bridge_text"],
        identity_mode=eff["identity_mode"],
        orient_called=orient_called,
        orient_text=orient_text,
    )
    token = core.issue_token(report)
    report = replace(report, token=token.nonce)

    identity: IdentityState | None = None
    if load_identity:
        identity = IdentityLoader(conn, params=p).load(token)

    return WakeResult(report=report, token=token, identity=identity)


def wake_report(conn, **kw) -> GroundingReport:
    """Удобная обёртка: только отчёт (без токена/личности)."""
    kw.pop("load_identity", None)
    return wake(conn, load_identity=False, **kw).report
