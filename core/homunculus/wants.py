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
