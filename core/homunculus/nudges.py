"""nudges.py — «намёки» агентам в режиме ЧЕРНОВИКА (status='draft').

Доставки нет и не будет, пока нет моста к агенту (слово Тохи / этап 3):
здесь только генерация кандидата «кому / что / почему + evidence» и статусы
draft -> approved -> sent (нужно внешнее подтверждение) / dropped.

nudge собирается детерминированно: top-мысль по poignancy (или переданный
текст) + evidence от recall.
"""
from __future__ import annotations

import time

ALLOWED_TARGETS = ("owner", "self")
NUDGE_MIN_INTERVAL_S = 7200.0  # не чаще одного черновика в 2 часа (v0.2)


def create_draft(conn, what: str, *, to_who: str = "owner", why: str | None = None,
                 evidence_ids: str | None = None, drive: str | None = None,
                 urgency: float | None = None, ts: float | None = None) -> int:
    """Создаёт черновик намёка. Дубликат (draft с тем же what) не плодит."""
    what = (what or "").strip()
    if not what:
        raise ValueError("empty nudge text")
    row = conn.execute(
        "SELECT id FROM nudges WHERE status='draft' AND what=?", (what,)).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO nudges(ts, to_who, what, why, evidence_ids, drive, urgency, status)"
        " VALUES(?,?,?,?,?,?,?,'draft')",
        (time.time() if ts is None else ts, to_who, what, why, evidence_ids, drive,
         urgency))
    conn.commit()
    return int(cur.lastrowid)


def from_recall(conn, query: str, k: int = 3, *, to_who: str = "owner",
                drive: str | None = None, urgency: float | None = None,
                now: float | None = None,
                min_interval_s: float = NUDGE_MIN_INTERVAL_S) -> int | None:
    """Кандидат из лучшей мысли/рефлексии по recency+relevance+importance.

    v0.2: не чаще одного черновика в min_interval_s (2 ч) и только с evidence —
    черновик без evidence_ids не считается (27.12.2026).
    """
    from homunculus import memory
    now = time.time() if now is None else now
    if min_interval_s and min_interval_s > 0:
        row = conn.execute("SELECT ts FROM nudges ORDER BY id DESC LIMIT 1").fetchone()
        if row is not None and (now - float(row["ts"])) < min_interval_s:
            return None
    hits = memory.recall(conn, query, k=k, now=now)
    if not hits:
        return None
    top = hits[0]
    if not top.get("ref"):
        return None
    why = f"recall score {top['score']} ({top['kind']}#{top['id']}, query={query!r})"
    return create_draft(conn, top["text"][:280], to_who=to_who, why=why,
                        evidence_ids=top["ref"], drive=drive, urgency=urgency,
                        ts=now)


def list_drafts(conn, limit: int = 50) -> list[dict]:
    rows = conn.execute(
        "SELECT id, ts, to_who, what, why, evidence_ids, drive, urgency "
        "FROM nudges WHERE status='draft' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def set_status(conn, nudge_id: int, status: str) -> bool:
    if status not in ("draft", "approved", "sent", "dropped"):
        raise ValueError(f"bad status: {status}")
    cur = conn.execute("UPDATE nudges SET status=? WHERE id=?", (status, nudge_id))
    conn.commit()
    return cur.rowcount > 0
