"""core.py — замороженная математика пробуждения (G1 Proto-Self & Compare).

v0.7 grounding (ТЗ 29.12.2026, часть Дональда).
Чистые функции: ничего не пишут в БД, не зовут LLM, не ходят в сеть.
Оркестрация и запись — в orchestrator.py.

Три входа:
  compare(cur, prev, *, anchor, pre_sleep, params)  -> dict (разрыв/сюрприз/инерция)
  classify(cur, cmp, *, prev, anchor, params)       -> scenario (по SCENARIO_PRIORITY)
  plan_effects(scenario, surprise, gap_s, ...)      -> dict (poignancy, драйвы, аффект, мост)
  issue_token / verify_token                        -> GroundingToken (гейт G3)

Математика (ТЗ, раздел 3):
  * разделение часов: clock_resync (Δt_wall < -2 с), host_rebooted (boot_now < boot_prev - 5 с),
    suspension = max(0, Δt_boot - Δt_mono) > 60 с, gap = max(0, Δt_wall - planned_sleep_s);
  * surprise S ∈ [0, 1): по каналам (identity, interoception, functional, time) — мёртвая
    зона 1σ-доли от шкалы + асимметричный штраф (bad_penalty) за отклонение в сторону
    границы выживания; насыщение S = 1 - exp(-Σ W_ch * e_ch);
  * инерция сна: inertia_ticks = ceil(3*S) при S >= T_lo, рампа доверия π(t)=min(1,(t+1)/W).
"""
from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import time
from typing import Any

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
    SCENARIO_POIGNANCY,
    SCENARIO_PRIORITY,
    SCENARIO_REBOOTED,
    GroundingToken,
    ProprioceptiveSnapshot,
)

# ---------------------------------------------------------------------------
# параметры (переопределяются через meta['grounding_params'] — те же ключи)
# ---------------------------------------------------------------------------
DEFAULT_CORE_PARAMS: dict[str, Any] = {
    # пороги сюрприза
    "t_silent": 0.05,          # S >= t_silent или gap > 60 с -> событие system.awakening + мост
    "t_lo": 0.25,              # лёгкое пробуждение: включается инерция сна
    "t_high": 0.60,            # G2 Orient (один LLM-вызов без SOUL)
    # мёртвая зона и штраф
    "dead_zone": 0.05,         # доля шкалы канала, ниже — шум
    "bad_penalty": 2.0,        # множитель за отклонение к границе выживания
    # инерция сна
    "inertia_window": 10,      # W тиков рампы доверия
    "inertia_k": 3.0,          # inertia_ticks = ceil(k * S)
    # часы и разрыв
    "clock_rollback_s": 2.0,   # Δt_wall < -2 с -> откат NTP, не разрыв
    "reboot_drop_s": 5.0,      # boot_now < boot_prev - 5 с -> ребут
    "suspension_min_s": 60.0,  # u = max(0, Δt_boot - Δt_mono) > 60 с -> пауза VM
    "oversleep_min_s": 3600.0, # gap > 1 ч (и > 1.5*план) при S < T_lo -> OVERSLEEP
    "gap_event_min_s": 60.0,   # порог gap для события/моста
    "lease_ttl_s": 300.0,      # TTL soul_lease (2-10 мин): живой lease чужого хоста = FORK
    # веса каналов сюрприза
    "w_identity": 1.2,
    "w_interoception": 0.6,
    "w_functional": 0.4,
    "w_time": 0.8,
    # веса метрик внутри каналов
    "w_place": 1.0,
    "w_soul": 1.0,
    "w_body": 1.0,
    "w_db_ident": 0.5,
    "w_header": 1.0,
    "w_os_arch": 0.5,
    "w_user_version": 0.8,
    "w_ram": 1.0,
    "w_load": 0.6,
    "w_disk": 1.0,
    "w_vram": 0.4,
    "w_energy": 0.6,
    "w_tps": 1.0,
    "w_backlog": 0.7,
    "w_cores": 0.5,
    "w_clock": 1.0,
    "w_suspend": 0.8,
    "w_reboot": 1.0,
}

# шкалы непрерывных метрик (нормировка ошибки)
SCALES: dict[str, tuple[float, str]] = {
    # metric: (scale, bad_direction: 'down'|'up')
    "ram_avail_frac": (0.40, "down"),
    "load_norm": (1.50, "up"),
    "disk_free_frac": (0.30, "down"),
    "vram_free_frac": (0.40, "down"),
    "energy_reserve": (0.50, "down"),
    "energy_bank": (0.50, "down"),
    "llm_tps_ema": (0.50, "down"),   # относительное падение (доля)
    "backlog_events": (40.0, "up"),
    "cores_eff": (4.0, "down"),
}

# ключ подписи GroundingToken живёт в процессе; токен нельзя подделать извне
_TOKEN_KEY = secrets.token_bytes(32)


# ---------------------------------------------------------------------------
# утилиты
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else float(x)


def load_core_params(conn=None, override: dict | None = None) -> dict:
    """Дефолты ядра + meta['grounding_params'] (общие с провайдерами) + override."""
    p = dict(DEFAULT_CORE_PARAMS)
    if conn is not None:
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key='grounding_params'").fetchone()
            if row and row[0]:
                import json
                p.update(json.loads(row[0]) or {})
        except Exception:
            pass
    if override:
        p.update(override)
    return p


def _as_dict(snap) -> dict | None:
    if snap is None:
        return None
    if isinstance(snap, ProprioceptiveSnapshot):
        return snap.to_dict()
    if hasattr(snap, "to_dict"):
        return snap.to_dict()
    if isinstance(snap, dict):
        return dict(snap)
    return None


def _num(d: dict, key: str, default: float = 0.0) -> float:
    v = d.get(key, default)
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _err(cur_v: float, prev_v: float, scale: float, direction: str,
         dead_frac: float, bad_penalty: float) -> float:
    """Ошибка метрики: мёртвая зона + асимметричный штраф к границе выживания."""
    if scale <= 0:
        return 0.0
    dead = dead_frac * scale
    diff = cur_v - prev_v
    ad = abs(diff)
    if ad <= dead:
        return 0.0
    e = (ad - dead) / scale
    bad = (diff < 0) if direction == "down" else (diff > 0)
    if bad:
        e *= bad_penalty
    return _clamp01(e)


# ---------------------------------------------------------------------------
# G1: compare — разрыв, часы, сюрприз, инерция
# ---------------------------------------------------------------------------

def compare(cur, prev=None, *, anchor: dict | None = None,
            pre_sleep: dict | None = None, params: dict | None = None) -> dict:
    """Сравнить текущий слепок с предыдущим. Возвращает замороженный dict.

    Ключи результата (заморожены):
      dt_wall_s, dt_mono_s, dt_boot_s, planned_sleep_s,
      clock_resync, host_rebooted, suspension_s, suspend_debt, gap_s,
      surprise, channels{identity,interoception,functional,time}, channel_errors{...},
      inertia_ticks, inertia_window, cold_boot.
    """
    p = dict(DEFAULT_CORE_PARAMS)
    if params:
        p.update(params)
    c = _as_dict(cur)
    if c is None:
        raise ValueError("compare: cur snapshot is None")
    pv = _as_dict(prev)
    anchor = dict(anchor or {})
    ps = dict(pre_sleep or {})

    if pv is None:
        # сравнивать не с чем: первый контакт с телом (COLD_BOOT или апгрейд без снапшота)
        return {
            "dt_wall_s": 0.0, "dt_mono_s": 0.0, "dt_boot_s": 0.0,
            "planned_sleep_s": 0.0,
            "clock_resync": False, "host_rebooted": False,
            "suspension_s": 0.0, "suspend_debt": _num(anchor, "suspend_debt", 0.0),
            "gap_s": 0.0,
            "surprise": 0.95,
            "channels": {"identity": 1.0, "interoception": 0.0,
                         "functional": 0.0, "time": 0.0},
            "channel_errors": {"identity": [], "interoception": [],
                               "functional": [], "time": ["no_prev"]},
            "inertia_ticks": int(math.ceil(float(p["inertia_k"]) * 0.95)),
            "inertia_window": int(p["inertia_window"]),
            "cold_boot": True,
        }

    dt_wall = (int(c.get("wall_ns") or 0) - int(pv.get("wall_ns") or 0)) / 1e9
    dt_mono = (int(c.get("mono_ns") or 0) - int(pv.get("mono_ns") or 0)) / 1e9
    dt_boot = (int(c.get("boot_ns") or 0) - int(pv.get("boot_ns") or 0)) / 1e9

    clock_resync = dt_wall < -float(p["clock_rollback_s"])
    host_rebooted = dt_boot < -float(p["reboot_drop_s"])
    suspension_s = max(0.0, dt_boot - dt_mono)
    if suspension_s <= float(p["suspension_min_s"]):
        suspension_s = 0.0

    planned = ps.get("planned_sleep_s")
    if planned is None:
        planned = anchor.get("planned_sleep_s")
    try:
        planned = float(planned) if planned is not None else 0.0
    except (TypeError, ValueError):
        planned = 0.0

    if clock_resync:
        gap_s = 0.0
    else:
        gap_s = max(0.0, dt_wall - planned)

    prev_debt = _num(anchor, "suspend_debt", 0.0)
    decay = 0.5 ** (max(dt_wall, 0.0) / 3600.0) if dt_wall > 0 else 1.0
    suspend_debt = prev_debt * decay + suspension_s

    dead = float(p["dead_zone"])
    badp = float(p["bad_penalty"])
    errors: dict[str, list[tuple[str, float, float]]] = {
        "identity": [], "interoception": [], "functional": [], "time": []}

    # --- identity ----------------------------------------------------------
    if str(pv.get("place_hash") or "") != str(c.get("place_hash") or ""):
        errors["identity"].append(("place_hash", float(p["w_place"]), 1.0))
    ps_soul, cs_soul = str(pv.get("soul_hash") or ""), str(c.get("soul_hash") or "")
    if ps_soul and cs_soul and ps_soul != cs_soul:
        errors["identity"].append(("soul_hash", float(p["w_soul"]), 1.0))
    if str(pv.get("body_uuid") or "") and str(c.get("body_uuid") or "") \
            and str(pv.get("body_uuid")) != str(c.get("body_uuid")):
        errors["identity"].append(("body_uuid", float(p["w_body"]), 1.0))
    if pv.get("db_ident") is not None and c.get("db_ident") is not None \
            and list(pv["db_ident"]) != list(c["db_ident"]):
        errors["identity"].append(("db_ident", float(p["w_db_ident"]), 0.7))
    if pv.get("quick_header_ok") and not c.get("quick_header_ok"):
        errors["identity"].append(("quick_header_ok", float(p["w_header"]), 1.0))
    if (str(pv.get("os_family") or "") != str(c.get("os_family") or "")
            or str(pv.get("arch") or "") != str(c.get("arch") or "")):
        errors["identity"].append(("os_arch", float(p["w_os_arch"]), 0.6))
    pv_uv, c_uv = int(pv.get("user_version") or 0), int(c.get("user_version") or 0)
    if pv_uv and c_uv < pv_uv:
        errors["identity"].append(("user_version", float(p["w_user_version"]), 0.8))

    # --- interoception -----------------------------------------------------
    wmap = {"ram_avail_frac": "w_ram", "load_norm": "w_load", "disk_free_frac": "w_disk",
            "vram_free_frac": "w_vram", "energy_reserve": "w_energy",
            "energy_bank": "w_energy"}
    for metric, wkey in wmap.items():
        cv = c.get(metric)
        pvv = pv.get(metric)
        if cv is None or pvv is None:
            continue
        scale, direction = SCALES[metric]
        e = _err(_num(c, metric), _num(pv, metric), scale, direction, dead, badp)
        if e > 0:
            errors["interoception"].append((metric, float(p[wkey]), e))

    # --- functional --------------------------------------------------------
    ptps, ctps = _num(pv, "llm_tps_ema"), _num(c, "llm_tps_ema")
    if ptps > 0:
        rel = (ptps - ctps) / ptps
        e = _err(-rel, 0.0, 1.0, "down", dead, badp) if rel > 0 else 0.0
        if e > 0:
            errors["functional"].append(("llm_tps_ema", float(p["w_tps"]), e))
    e = _err(_num(c, "backlog_events"), _num(pv, "backlog_events"),
             SCALES["backlog_events"][0], "up", dead, badp)
    if e > 0:
        errors["functional"].append(("backlog_events", float(p["w_backlog"]), e))
    e = _err(_num(c, "cores_eff"), _num(pv, "cores_eff"),
             SCALES["cores_eff"][0], "down", dead, badp)
    if e > 0:
        errors["functional"].append(("cores_eff", float(p["w_cores"]), e))

    # --- time --------------------------------------------------------------
    if clock_resync:
        errors["time"].append(("clock_resync", float(p["w_clock"]), 1.0))
    if suspension_s > 0:
        errors["time"].append(("suspension", float(p["w_suspend"]), 1.0))
    if host_rebooted:
        errors["time"].append(("host_rebooted", float(p["w_reboot"]), 0.7))

    # --- свёртка -----------------------------------------------------------
    ch_e: dict[str, float] = {}
    for ch, items in errors.items():
        if not items:
            ch_e[ch] = 0.0
            continue
        wsum = sum(w for _, w, _ in items)
        ch_e[ch] = _clamp01(sum(w * e for _, w, e in items) / wsum) if wsum > 0 else 0.0

    total = (float(p["w_identity"]) * ch_e["identity"]
             + float(p["w_interoception"]) * ch_e["interoception"]
             + float(p["w_functional"]) * ch_e["functional"]
             + float(p["w_time"]) * ch_e["time"])
    surprise = 1.0 - math.exp(-total) if total > 0 else 0.0
    surprise = min(surprise, 0.999999)

    inertia_ticks = (int(math.ceil(float(p["inertia_k"]) * surprise))
                     if surprise >= float(p["t_lo"]) else 0)

    return {
        "dt_wall_s": round(dt_wall, 6),
        "dt_mono_s": round(dt_mono, 6),
        "dt_boot_s": round(dt_boot, 6),
        "planned_sleep_s": planned,
        "clock_resync": bool(clock_resync),
        "host_rebooted": bool(host_rebooted),
        "suspension_s": round(suspension_s, 6),
        "suspend_debt": round(suspend_debt, 6),
        "gap_s": round(gap_s, 6),
        "surprise": round(surprise, 6),
        "channels": {k: round(v, 6) for k, v in ch_e.items()},
        "channel_errors": {k: [n for n, _, _ in v] for k, v in errors.items()},
        "inertia_ticks": inertia_ticks,
        "inertia_window": int(p["inertia_window"]),
        "cold_boot": False,
    }


# ---------------------------------------------------------------------------
# classify — сценарий пробуждения (строгий приоритет ТЗ)
# ---------------------------------------------------------------------------

def classify(cur, cmp: dict, *, prev=None, anchor: dict | None = None,
             params: dict | None = None) -> str:
    """Сценарий по приоритету: COLD_BOOT → FORK → AMNESIAC → MIGRATED →
    REBOOTED → DISORIENTED → OVERSLEPT → NORMAL."""
    p = dict(DEFAULT_CORE_PARAMS)
    if params:
        p.update(params)
    c = _as_dict(cur) or {}
    pv = _as_dict(prev)
    anchor = dict(anchor or {})
    cmp = dict(cmp or {})

    # 1) COLD_BOOT — якоря нет и предыдущего слепка нет
    if (pv is None and cmp.get("cold_boot")
            and str(anchor.get("_source") or "none") == "none"):
        return SCENARIO_COLD_BOOT

    # 2) FORK — живой .soul-lease с другого хоста при том же body_uuid
    lease = anchor.get("soul_lease") or {}
    if isinstance(lease, dict) and lease:
        l_place = str(lease.get("place_hash") or "")
        l_exp = int(lease.get("expires_ns") or 0)
        if l_place and l_place != str(c.get("place_hash") or "") \
                and l_exp > int(c.get("wall_ns") or 0):
            return SCENARIO_FORK

    # 3) AMNESIAC — повреждена БД, откат БД (файл новее meta), изменён soul_hash,
    #    подменён body_uuid
    if pv is not None:
        if pv.get("quick_header_ok") is True and c.get("quick_header_ok") is False:
            return SCENARIO_AMNESIAC
        ps_soul, cs_soul = str(pv.get("soul_hash") or ""), str(c.get("soul_hash") or "")
        if ps_soul and cs_soul and ps_soul != cs_soul:
            return SCENARIO_AMNESIAC
        pb, cb = str(pv.get("body_uuid") or ""), str(c.get("body_uuid") or "")
        if pb and cb and pb != cb:
            return SCENARIO_AMNESIAC
    if anchor.get("_meta_behind"):
        return SCENARIO_AMNESIAC

    # 4) MIGRATED — сменилось место (place_hash)
    if pv is not None and str(pv.get("place_hash") or "") != str(c.get("place_hash") or ""):
        return SCENARIO_MIGRATED

    # 5) REBOOTED — boot_now < boot_prev - 5 с
    if cmp.get("host_rebooted"):
        return SCENARIO_REBOOTED

    # 6) DISORIENTED — откат часов / пауза VM / странные часы
    if cmp.get("clock_resync") or float(cmp.get("suspension_s") or 0.0) > 0:
        return SCENARIO_DISORIENTED

    # 7) OVERSLEPT — знакомое тело, долго спало, S < T_lo
    planned = float(cmp.get("planned_sleep_s") or 0.0)
    thr = max(float(p["oversleep_min_s"]), planned * 1.5)
    if float(cmp.get("gap_s") or 0.0) > thr and float(cmp.get("surprise") or 0.0) < float(p["t_lo"]):
        return SCENARIO_OVERSLEPT

    return SCENARIO_NORMAL


# ---------------------------------------------------------------------------
# plan_effects — poignancy, инерция, драйвы/аффект, «временной мост»
# ---------------------------------------------------------------------------

def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m = rem // 60
    if h and m:
        return f"{h} ч {m} мин"
    if h:
        return f"{h} ч"
    return f"{m} мин"


def bridge_text(scenario: str, gap_s: float, planned_sleep_s: float,
                cur, cmp: dict | None = None) -> str:
    """Детерминированная первая мысль-мост (0 LLM): «Пробуждение. Прошло … Тело: …»."""
    c = _as_dict(cur) or {}
    parts = [f"Пробуждение. Прошло {_fmt_dur(gap_s)}"]
    if planned_sleep_s and planned_sleep_s > 0:
        parts.append(f"(план {_fmt_dur(planned_sleep_s)})")
    parts.append(".")
    body = []
    osf = str(c.get("os_family") or "?")
    arch = str(c.get("arch") or "?")
    body.append(f"{osf}/{arch}")
    if c.get("cores_eff"):
        body.append(f"ядер {int(c.get('cores_eff') or 0)}")
    if c.get("ram_avail_frac") is not None:
        body.append(f"RAM свободно {round(_num(c, 'ram_avail_frac') * 100)}%")
    if c.get("disk_free_frac") is not None:
        body.append(f"диск {round(_num(c, 'disk_free_frac') * 100)}%")
    if c.get("load_norm") is not None:
        body.append(f"нагрузка {round(_num(c, 'load_norm'), 2)}")
    parts.append("Тело: " + ", ".join(body) + ".")
    parts.append(f"Сценарий: {scenario}.")
    if cmp:
        parts.append(f"S={round(_num(cmp, 'surprise'), 2)}.")
    return " ".join(parts)


def plan_effects(scenario: str, surprise: float, gap_s: float, *,
                 planned_sleep_s: float = 0.0, cur=None, cmp: dict | None = None,
                 params: dict | None = None) -> dict:
    """Что пробуждение делает с системой (без LLM)."""
    p = dict(DEFAULT_CORE_PARAMS)
    if params:
        p.update(params)
    s = _clamp01(float(surprise or 0.0))
    gap = float(gap_s or 0.0)
    poignancy = int(SCENARIO_POIGNANCY.get(scenario, 1))
    inertia_ticks = int(math.ceil(float(p["inertia_k"]) * s)) if s >= float(p["t_lo"]) else 0

    if scenario == SCENARIO_FORK:
        mode = IDENTITY_FROZEN
    elif scenario == SCENARIO_AMNESIAC:
        mode = IDENTITY_DEGRADED_READONLY
    else:
        mode = IDENTITY_FULL

    drives: dict[str, float] = {}
    affects: dict[str, float] = {}

    if scenario == SCENARIO_MIGRATED:
        drives.update({"curiosity": 0.08, "continuity": 0.08})
        affects.update({"anticipation": 5.0})
    elif scenario == SCENARIO_DISORIENTED:
        drives.update({"curiosity": 0.05, "continuity": 0.05, "coherence": -0.05})
        affects.update({"anticipation": 5.0})
    elif scenario == SCENARIO_AMNESIAC:
        drives.update({"continuity": 0.12, "coherence": -0.10})
        affects.update({"fear": 6.0, "trust": -4.0})
    elif scenario == SCENARIO_FORK:
        drives.update({"continuity": 0.10, "coherence": -0.05})
        affects.update({"fear": 8.0, "trust": -5.0})
    elif scenario == SCENARIO_COLD_BOOT:
        drives.update({"curiosity": 0.05})
        affects.update({"anticipation": 3.0})
    elif scenario == SCENARIO_OVERSLEPT:
        if s < float(p["t_lo"]):
            drives.update({"connection": 0.05, "coherence": 0.05})
            affects.update({"trust": 3.0, "calm": 2.0})
    elif scenario == SCENARIO_NORMAL:
        if gap > 3600.0 and s < float(p["t_lo"]):
            drives.update({"connection": 0.05, "coherence": 0.05})
            affects.update({"trust": 3.0, "calm": 2.0})

    # дефицит RAM/диска — угроза телу (любой сценарий, если есть числа)
    c = _as_dict(cur) or {}
    if c:
        ram = c.get("ram_avail_frac")
        disk = c.get("disk_free_frac")
        if (ram is not None and _num(c, "ram_avail_frac") < 0.10) or \
                (disk is not None and _num(c, "disk_free_frac") < 0.05):
            drives["continuity"] = drives.get("continuity", 0.0) + 0.10
            drives["coherence"] = drives.get("coherence", 0.0) - 0.08
            affects["fear"] = affects.get("fear", 0.0) + 4.0

    return {
        "scenario": scenario,
        "poignancy": poignancy,
        "surprise": round(s, 6),
        "gap_s": round(gap, 6),
        "inertia_ticks": inertia_ticks,
        "inertia_window": int(p["inertia_window"]),
        "identity_mode": mode,
        "drive_deltas": drives,
        "affect_deltas": affects,
        "bridge_text": bridge_text(scenario, gap, float(planned_sleep_s or 0.0), cur, cmp),
        "need_restore_task": scenario == SCENARIO_AMNESIAC,
        "halt_narrative": scenario == SCENARIO_FORK,
    }


def needs_orient(scenario: str, surprise: float, params: dict | None = None) -> bool:
    """G2 Orient: один LLM-вызов без SOUL — только при высоком S или MIGRATED/AMNESIAC."""
    p = dict(DEFAULT_CORE_PARAMS)
    if params:
        p.update(params)
    if scenario in (SCENARIO_MIGRATED, SCENARIO_AMNESIAC):
        return True
    return float(surprise or 0.0) >= float(p["t_high"])


def needs_awakening(scenario: str, surprise: float, gap_s: float,
                    params: dict | None = None) -> bool:
    """Событие system.awakening + мысль-мост: S >= T_silent или gap > 60 с."""
    p = dict(DEFAULT_CORE_PARAMS)
    if params:
        p.update(params)
    return (float(surprise or 0.0) >= float(p["t_silent"])
            or float(gap_s or 0.0) > float(p["gap_event_min_s"]))


def trust_ramp(tick: int, window: int) -> float:
    """π(t) = min(1, (t+1)/W) — доверие к шумным метрикам после тяжёлого пробуждения."""
    if window <= 0:
        return 1.0
    return min(1.0, (int(tick) + 1) / float(window))


def beliefs_blocked(inertia_ticks: int, ticks_since_wake: int) -> bool:
    """В инерции сна новые beliefs временно не создаются."""
    return int(inertia_ticks) > 0 and int(ticks_since_wake) < int(inertia_ticks)


# ---------------------------------------------------------------------------
# G3: токен заземления — IdentityLoader не откроет «Кто я?» без него
# ---------------------------------------------------------------------------

def _seal(scenario: str, mode: str, surprise: float, gap_s: float,
          issued_ts: float, nonce: str) -> str:
    msg = f"{scenario}|{mode}|{surprise:.6f}|{gap_s:.6f}|{issued_ts:.3f}|{nonce}".encode()
    return hmac.new(_TOKEN_KEY, msg, hashlib.sha256).hexdigest()


def issue_token(report) -> GroundingToken:
    """Выдать GroundingToken по завершённому G1–G2 (вызывает только orchestrator)."""
    nonce = secrets.token_hex(8)
    issued = time.time()
    sc = str(getattr(report, "scenario", SCENARIO_NORMAL))
    mode = str(getattr(report, "identity_mode", IDENTITY_FULL))
    sur = float(getattr(report, "surprise", 0.0) or 0.0)
    gap = float(getattr(report, "gap_s", 0.0) or 0.0)
    return GroundingToken(
        scenario=sc, identity_mode=mode, surprise=sur, gap_s=gap,
        issued_ts=issued, nonce=nonce,
        seal=_seal(sc, mode, sur, gap, issued, nonce))


def verify_token(token) -> bool:
    if not isinstance(token, GroundingToken):
        return False
    try:
        expect = _seal(token.scenario, token.identity_mode, float(token.surprise),
                       float(token.gap_s), float(token.issued_ts), token.nonce)
        return hmac.compare_digest(expect, token.seal)
    except Exception:
        return False


def scenario_rank(scenario: str) -> int:
    try:
        return SCENARIO_PRIORITY.index(scenario)
    except ValueError:
        return len(SCENARIO_PRIORITY)
