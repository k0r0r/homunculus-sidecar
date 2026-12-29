"""wants.py — «желания/намёки» (действие nudge): запись open-намерения для агента.

v0: nudge НЕ влезает агенту в контекст. Пока пишет в таблицу wants(state='open'),
текст — короткая фраза-намёк, strength = urgency драйва. Закрытие (state='done')
— когда агент/владелец отреагировал или истёк срок.
"""
from __future__ import annotations

import time

MAX_OPEN = 20


def add_want(conn, text: str, strength: float = 0.5, *, source: str | None = None) -> int:
    """Добавляет намёк. Возвращает id. Дубли (open, тот же текст) не плодит."""
    text = (text or "").strip()
    if not text:
        raise ValueError("empty want text")
    row = conn.execute(
        "SELECT id FROM wants WHERE state='open' AND text=?", (text,)).fetchone()
    if row:
        conn.execute("UPDATE wants SET strength=MAX(strength, ?) WHERE id=?",
                     (float(strength), row["id"]))
        conn.commit()
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO wants(ts, text, strength, state) VALUES(?,?,?,'open')",
        (time.time(), text, float(strength)))
    conn.commit()
    return int(cur.lastrowid)


def list_open(conn, limit: int = MAX_OPEN) -> list[dict]:
    rows = conn.execute(
        "SELECT id, ts, text, strength FROM wants WHERE state='open' "
        "ORDER BY strength DESC, ts DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def close_want(conn, want_id: int, state: str = "done") -> bool:
    cur = conn.execute("UPDATE wants SET state=? WHERE id=? AND state='open'",
                       (state, want_id))
    conn.commit()
    return cur.rowcount > 0


def expire_old(conn, max_age_s: float = 24 * 3600.0) -> int:
    """Старые open-намёки → state='expired'. Возвращает сколько закрыто."""
    cur = conn.execute(
        "UPDATE wants SET state='expired' WHERE state='open' AND ts < ?",
        (time.time() - max_age_s,))
    conn.commit()
    return cur.rowcount


# --- v0.6b (Q4, 29.12.2026): реакция владельца / истечение срока ------------
# Закрытие пассивное и 0-контактное: никакой доставки, только чтение своей же
# очереди events (user-сообщения) — «поговорили про это» = намёк отработал.
RECONCILE_INTERVAL_S = 900.0        # раз в 15 минут
RECONCILE_JACCARD = 0.3            # как в договорённости (консервативно)
RECONCILE_MIN_OVERLAP = 2           # ≥2 значимых общих токена
WANT_TTL_S = 7 * 86400.0            # 7 дней -> expired
_RECONCILE_META_KEY = "wants_reconcile_ts"


def reconcile(conn, *, now: float | None = None,
              interval_s: float = RECONCILE_INTERVAL_S,
              jaccard_min: float = RECONCILE_JACCARD,
              min_overlap: int = RECONCILE_MIN_OVERLAP,
              ttl_s: float = WANT_TTL_S, force: bool = False) -> dict:
    """Раз в interval_s: закрыть open-wants по ответу владельца в events.

    Пользовательские события (kind='user') с ts > прошлой проверки:
    ≥ min_overlap общих токенов И Jaccard >= jaccard_min -> state='done'.
    open-wants старше ttl_s -> state='expired'. Метка проверки — meta.
    Возвращает {"skipped": bool, "checked": N, "done": N, "expired": N}.
    """
    from homunculus import memory          # lazy: без циклов импорта
    now = time.time() if now is None else float(now)
    row = conn.execute(
        "SELECT value FROM meta WHERE key=?", (_RECONCILE_META_KEY,)).fetchone()
    last = None
    if row is not None and row["value"] not in (None, ""):
        try:
            last = float(row["value"])
        except (TypeError, ValueError):
            last = None
    if not force and last is not None and 0.0 <= (now - last) < interval_s:
        return {"skipped": True, "checked": 0, "done": 0, "expired": 0}
    since = last if (last is not None and now >= last) else (now - ttl_s)

    ev_rows = conn.execute(
        "SELECT id, payload_json FROM events WHERE ts > ? AND kind='user' "
        "ORDER BY id ASC LIMIT 2000", (since,)).fetchall()
    texts: list[str] = []
    for ev in ev_rows:
        try:
            import json as _json
            payload = _json.loads(ev["payload_json"] or "{}")
        except Exception:
            payload = {}
        t = (payload.get("content") or "").strip()
        if t:
            texts.append(t)

    open_wants = conn.execute(
        "SELECT id, ts, text FROM wants WHERE state='open' ORDER BY id").fetchall()
    done = 0
    checked = 0
    for w in open_wants:
        wt = memory.tokens(w["text"])
        if not wt:
            continue
        checked += 1
        for text in texts:
            et = memory.tokens(text)
            if not et:
                continue
            overlap = len(wt & et)
            if overlap < min_overlap:
                continue
            if overlap / len(wt | et) >= jaccard_min:
                if close_want(conn, w["id"], "done"):
                    done += 1
                break
    cur = conn.execute(
        "UPDATE wants SET state='expired' WHERE state='open' AND ts < ?",
        (now - ttl_s,))
    expired = cur.rowcount
    conn.commit()
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (_RECONCILE_META_KEY, str(now)))
    conn.commit()
    return {"skipped": False, "checked": checked, "done": done, "expired": expired}
