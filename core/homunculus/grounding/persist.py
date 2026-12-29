"""persist.py — якорь тела (body_anchor + anchor.json) и журнал воплощения.

v0.7 grounding (ТЗ 29.12.2026, часть Алины). Только SQLite + локальный файл:
ни сети, ни subprocess, ни root.

Что хранится:
  * meta['anchor']            — якорь в БД (JSON);
  * <stem>.anchor.json        — внешняя копия (защита от отката БД);
  * body_anchor               — история якорей (append, аудит);
  * embodiment_log            — журнал пробуждений (ts, place_hash, gap_s,
                                surprise, class, drift_json) — копится в v0.6/0.7,
                                поведение на него НЕ опирается;
  * meta['embodiment_state']  — медленные EMA (surprise_ema, resource_drift_ema,
                                place_history);
  * meta['grounding.pre_sleep'] — pre_sleep_snapshot на входе в dream.

anchor.json лежит рядом с БД и называется по stem'у БД (cortex.db →
cortex.anchor.json, cortex_bender.db → cortex_bender.anchor.json), чтобы два
гомункула в одном каталоге не перетирали якорь друг друга. Явное имя можно
задать в meta['grounding_params']['anchor_file'].
"""
from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from pathlib import Path

META_ANCHOR = "anchor"
META_PRE_SLEEP = "grounding.pre_sleep"
META_EMBODIMENT = "embodiment_state"

DEFAULT_SALT = "homunculus.grounding.v1"
ANCHOR_VERSION = 1
PLACE_HISTORY_MAX = 50


# --- пути -------------------------------------------------------------------

def db_path_of(conn) -> Path | None:
    """Путь файла main-БД из живого соединения (PRAGMA database_list)."""
    try:
        for row in conn.execute("PRAGMA database_list"):
            if row[1] == "main":
                p = row[2]
                return Path(p) if p else None
    except Exception:
        pass
    return None


def _params(conn, params: dict | None = None) -> dict:
    if params is not None:
        return params
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key='grounding_params'").fetchone()
        if row:
            return json.loads(row["value"]) or {}
    except Exception:
        pass
    return {}


def anchor_path(conn, db_path=None, params: dict | None = None) -> Path:
    p = _params(conn, params)
    name = p.get("anchor_file")
    if name:
        return Path(name)
    dbp = Path(db_path) if db_path else db_path_of(conn)
    if dbp is not None:
        return dbp.with_suffix(".anchor.json")
    return Path.home() / ".homunculus-anchor.json"


# --- низкоуровневый JSON -----------------------------------------------------

def _read_json(p: Path) -> dict | None:
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write_json(p: Path, d: dict) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    try:                                   # fsync каталога — best effort
        fd = os.open(str(p.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _meta_anchor(conn) -> dict | None:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (META_ANCHOR,)).fetchone()
        if row and row["value"]:
            d = json.loads(row["value"])
            return d if isinstance(d, dict) else None
    except Exception:
        pass
    return None


# --- якорь -------------------------------------------------------------------

def load_anchor(conn, db_path=None, params: dict | None = None) -> dict:
    """Якорь из двух источников (БД + внешний файл), самый свежий по saved_wall_ns.

    Служебные поля результата:
      _source        — 'db' | 'file' | 'none';
      _meta_behind   — внешний файл новее БД (признак отката БД);
      _file_behind   — БД новее файла (файл отстал / не записался).
    """
    meta_a = _meta_anchor(conn)
    file_a = _read_json(anchor_path(conn, db_path, params))
    if meta_a is None and file_a is None:
        return {"_source": "none", "_meta_behind": False, "_file_behind": False}
    if meta_a is None:
        out = dict(file_a)
        out.update({"_source": "file", "_meta_behind": True, "_file_behind": False})
        return out
    if file_a is None:
        out = dict(meta_a)
        out.update({"_source": "db", "_meta_behind": False, "_file_behind": True})
        return out
    t_meta = int(meta_a.get("saved_wall_ns") or 0)
    t_file = int(file_a.get("saved_wall_ns") or 0)
    if t_file > t_meta:                     # файл новее — берём его (защита от отката)
        out = dict(file_a)
        out.update({"_source": "file", "_meta_behind": True, "_file_behind": False})
    else:
        out = dict(meta_a)
        out.update({"_source": "db", "_meta_behind": False, "_file_behind": t_meta > t_file})
    return out


def save_anchor(conn, anchor: dict, *, db_path=None, params: dict | None = None,
                ts: float | None = None) -> dict:
    """Пишет якорь в три места: meta, внешний JSON (атомарно), body_anchor."""
    a = {k: v for k, v in dict(anchor).items() if not k.startswith("_")}
    a.setdefault("v", ANCHOR_VERSION)
    # метка свежести ДОЛЖНА двигаться: иначе meta и файл всегда несут одну
    # и ту же константу и защита от отката БД (_meta_behind) не срабатывает
    now_ns = max(int(a.get("saved_wall_ns") or 0), time.time_ns())
    now_ts = float(ts if ts is not None else time.time())
    a["saved_wall_ns"] = now_ns
    a["saved_ts"] = now_ts
    blob = json.dumps(a, ensure_ascii=False, sort_keys=True)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (META_ANCHOR, blob))
    conn.execute(
        "INSERT INTO body_anchor(ts, body_uuid, lineage_id, place_hash, soul_hash,"
        " instance_epoch, planned_sleep_s, pre_sleep_json, anchor_json)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (now_ts, a.get("body_uuid"), a.get("lineage_id"), a.get("place_hash"),
         a.get("soul_hash"), int(a.get("instance_epoch") or 0),
         a.get("planned_sleep_s"), None, blob))
    conn.commit()
    _atomic_write_json(anchor_path(conn, db_path, params), a)
    return a


def renew_soul_lease(conn, place_hash: str, ttl_s: float = 300.0, now_ns: int | None = None,
                     *, db_path=None, params: dict | None = None) -> dict | None:
    """Продлить soul_lease живого экземпляра этого тела (FORK-детектор).

    Пишет ТОЛЬКО meta['anchor'] и внешний JSON: продление lease — heartbeat, а не
    смена якоря, поэтому строка в body_anchor НЕ добавляется (аудит не растёт).
    Якоря нет (_source == 'none') — ничего не делает и якорь НЕ создаёт (его
    создаёт orchestrator/init_anchor на COLD_BOOT). Возвращает записанный lease
    {'place_hash', 'expires_ns', 'renewed_ns'} или None, если якоря нет.
    """
    now = int(now_ns if now_ns is not None else time.time_ns())
    if ttl_s is None:
        ttl_s = _params(conn, params).get("lease_ttl_s") or 300.0
    lease = {"place_hash": str(place_hash or ""),
             "expires_ns": now + int(float(ttl_s) * 1e9),
             "renewed_ns": now}
    a = load_anchor(conn, db_path=db_path, params=params)
    if a.get("_source") == "none":
        return None
    a = {k: v for k, v in a.items() if not k.startswith("_")}
    a.setdefault("v", ANCHOR_VERSION)
    a["soul_lease"] = lease
    blob = json.dumps(a, ensure_ascii=False, sort_keys=True)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (META_ANCHOR, blob))
    conn.commit()
    _atomic_write_json(anchor_path(conn, db_path, params), a)
    return lease


def init_anchor(conn, *, ts: float | None = None, db_path=None, params: dict | None = None,
                place_hash: str = "", soul_hash: str = "") -> dict:
    """COLD_BOOT: если якоря нет нигде — создать body_uuid/lineage_id/salt.

    Если якорь существует — вернуть существующий с _created=False (ничего не пишем).
    """
    cur = load_anchor(conn, db_path=db_path, params=params)
    if cur.get("_source") != "none":
        cur["_created"] = False
        return cur
    a = {
        "v": ANCHOR_VERSION,
        "body_uuid": str(uuid.uuid4()),
        "lineage_id": str(uuid.uuid4()),
        "instance_epoch": 0,
        "salt": secrets.token_hex(16),
        "place_hash": place_hash,
        "soul_hash": soul_hash,
        "planned_sleep_s": None,
        "last_sleep_ts": None,
        "last_wake_ts": None,
    }
    a = save_anchor(conn, a, db_path=db_path, params=params, ts=ts)
    a["_source"] = "db"
    a["_created"] = True
    return a


def bump_epoch(conn, *, ts: float | None = None, db_path=None, params: dict | None = None,
               reason: str = "") -> dict:
    """Увеличить instance_epoch (новый экземпляр того же тела после ребута/переезда)."""
    a = load_anchor(conn, db_path=db_path, params=params)
    if a.get("_source") == "none":
        return a
    a["instance_epoch"] = int(a.get("instance_epoch") or 0) + 1
    if reason:
        a["epoch_reason"] = reason
    return save_anchor(conn, a, db_path=db_path, params=params, ts=ts)


def get_salt(conn, db_path=None, params: dict | None = None) -> str:
    a = load_anchor(conn, db_path=db_path, params=params)
    return str(a.get("salt") or DEFAULT_SALT)


# --- pre-sleep ---------------------------------------------------------------

def write_pre_sleep_snapshot(conn, *, now: float | None = None,
                             planned_sleep_s: float | None = None,
                             snapshot=None, db_path=None,
                             params: dict | None = None) -> dict:
    """Слепок на входе в dream: meta[grounding.pre_sleep] + отметка в якоре.

    snapshot — ProprioceptiveSnapshot | dict | None (None → собрать заново).
    """
    now = time.time() if now is None else now
    if snapshot is None:
        from homunculus.grounding.providers import collect_snapshot
        snapshot = collect_snapshot(conn, db_path=db_path, params=params)
    snap = snapshot.to_dict() if hasattr(snapshot, "to_dict") else dict(snapshot)
    rec = {"ts": float(now), "planned_sleep_s":
           (float(planned_sleep_s) if planned_sleep_s is not None else None),
           "snapshot": snap}
    blob = json.dumps(rec, ensure_ascii=False)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (META_PRE_SLEEP, blob))
    conn.commit()
    a = load_anchor(conn, db_path=db_path, params=params)
    if a.get("_source") != "none":
        a["last_sleep_ts"] = float(now)
        if planned_sleep_s is not None:
            a["planned_sleep_s"] = float(planned_sleep_s)
        # плановый сон = lease отпущен (expires_ns=0): честный переезд даст
        # MIGRATED, а не ложный FORK (FORK в приоритете выше). Без живого
        # lease запись не создаётся.
        lease = a.get("soul_lease")
        if isinstance(lease, dict) and lease:
            lease = dict(lease)
            lease["expires_ns"] = 0
            lease["released_ts"] = float(now)
            a["soul_lease"] = lease
        save_anchor(conn, a, db_path=db_path, params=params, ts=now)
    return rec


def get_pre_sleep(conn) -> dict | None:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (META_PRE_SLEEP,)).fetchone()
        if row and row["value"]:
            return json.loads(row["value"])
    except Exception:
        pass
    return None


def clear_pre_sleep(conn) -> None:
    conn.execute("DELETE FROM meta WHERE key=?", (META_PRE_SLEEP,))
    conn.commit()


# --- embodiment ledger -------------------------------------------------------

def log_embodiment(conn, *, ts: float, place_hash: str, gap_s: float = 0.0,
                   surprise: float | None = None, klass: str | None = None,
                   drift: dict | None = None) -> int:
    """Одна строка журнала пробуждения (embodiment_log)."""
    cur = conn.execute(
        "INSERT INTO embodiment_log(ts, place_hash, gap_s, surprise, class, drift_json)"
        " VALUES(?,?,?,?,?,?)",
        (float(ts), place_hash, float(gap_s), surprise, klass,
         json.dumps(drift, ensure_ascii=False) if drift is not None else None))
    conn.commit()
    return int(cur.lastrowid)


def embodiment_state(conn) -> dict:
    """Медленные EMA-аккумуляторы (читаются в v0.7, в v0.6 только копятся)."""
    base = {"surprise_ema": 0.0, "resource_drift_ema": 0.0,
            "place_history": [], "n": 0, "place_changes": 0}
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (META_EMBODIMENT,)).fetchone()
        if row and row["value"]:
            d = json.loads(row["value"])
            if isinstance(d, dict):
                base.update(d)
    except Exception:
        pass
    return base


def update_embodiment_state(conn, *, surprise: float | None = None,
                            drift: float | None = None, place_hash: str | None = None,
                            alpha: float = 0.05, now: float | None = None) -> dict:
    """Обновить EMA. alpha — вес нового отсчёта (0.05 ≈ окно ~20 пробуждений)."""
    now = time.time() if now is None else now
    st = embodiment_state(conn)
    a = min(max(float(alpha), 0.0), 1.0)
    n = int(st.get("n") or 0)
    w = a if n > 0 else 1.0                    # первый отсчёт — без стартового нуля
    if surprise is not None:
        st["surprise_ema"] = w * float(surprise) + (1 - w) * float(st.get("surprise_ema") or 0.0)
    if drift is not None:
        st["resource_drift_ema"] = w * float(drift) + (1 - w) * float(st.get("resource_drift_ema") or 0.0)
    if place_hash:
        hist = list(st.get("place_history") or [])
        if hist and hist[-1].get("place_hash") != place_hash:
            st["place_changes"] = int(st.get("place_changes") or 0) + 1
        hist.append({"ts": float(now), "place_hash": place_hash})
        st["place_history"] = hist[-PLACE_HISTORY_MAX:]
    st["n"] = n + 1
    st["updated_ts"] = float(now)
    blob = json.dumps(st, ensure_ascii=False)
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (META_EMBODIMENT, blob))
    conn.commit()
    return st


def recent_embodiment(conn, limit: int = 20) -> list[dict]:
    try:
        rows = conn.execute(
            "SELECT ts, place_hash, gap_s, surprise, class, drift_json"
            " FROM embodiment_log ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []
