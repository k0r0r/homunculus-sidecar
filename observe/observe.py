#!/usr/bin/env python3
"""Observation daemon: tail Hermes state.db (ro) -> cortex.db `events`.

Usage:
  python3 observe.py --once                 # одна порция из state.db
  python3 observe.py --loop --interval 5    # опрос вечно
  python3 observe.py --state-db /path/state.db --cortex-db /path/cortex.db

Правила (согласовано 27.12.2026):
  * state.db открывается ТОЛЬКО на чтение (mode=ro, uri=True);
  * берём только active=1 (после компакции старые строки inactive -> дублей нет);
  * курсор — `cursor.state_db_msg_id` = последний обработанный messages.id;
  * дедуп — по `events.message_uid` (UNIQUE, INSERT OR IGNORE);
  * payload_json: id, role, tool_name, content[:2000], content_len, has_tool_calls.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
from homunculus import db as cdb  # noqa: E402
from homunculus.events import event_poignancy  # noqa: E402  (v0.6b, Q2)

DEFAULT_STATE_DB = "/var/lib/homunculus/state.db"
DEFAULT_CORTEX_DB = "/var/lib/homunculus/cortex.db"
CURSOR_NAME = "state_db_msg_id"
MAX_CONTENT = 2000


def open_state_ro(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA query_only=ON")  # защита: запись физически невозможна (SQLITE_READONLY)
    return conn


def fetch_batch(state: sqlite3.Connection, after_id: int, limit: int) -> list[sqlite3.Row]:
    # v0.3.2: тело режем в SQL (substr) + длина отдельно — мегабайты вывода
    # инструментов не тащим в память observe вообще
    return state.execute(
        "SELECT id, session_id, role, substr(content, 1, 4000) AS content, "
        "       length(content) AS content_len, "
        "       length(CAST(content AS BLOB)) AS content_bytes, "
        "       tool_name, timestamp, message_uid, "
        "       active, compacted, tool_calls "
        "FROM messages WHERE id > ? AND active = 1 ORDER BY id ASC LIMIT ?",
        (after_id, limit),
    ).fetchall()


_ERR_TEXT = re.compile(r"^\s*(Error|Traceback|Exception|Command failed|Failed)", re.I)


def tool_status(content: str) -> str:
    """ok | error по телу tool-сообщения (JSON error/exit_code или текст ошибки)."""
    t = (content or "").strip()
    if not t:
        return "ok"
    try:
        j = json.loads(t)
    except Exception:
        j = None
    if isinstance(j, dict):
        if j.get("error") or j.get("is_error") or j.get("ok") is False:
            return "error"
        ec = j.get("exit_code")
        if ec not in (None, 0, "0"):
            return "error"
        return "ok"
    if _ERR_TEXT.match(t):
        return "error"
    return "ok"


def tool_summary(tool_name: str | None, content: str, size: int) -> tuple[str, str]:
    """v0.3.2 (решение Тохи 27.12.2026): сырой вывод инструмента НЕ в события —
    одна строка: tool:<имя> status=<ok|error> size=<байт> (+ первая строка
    ошибки при status=error). Факт вызова и статус остаются, «слепоты» нет."""
    status = tool_status(content)
    line = f"tool:{tool_name or '?'} status={status} size={size}"
    if status == "error":
        first = next((ln.strip() for ln in (content or "").splitlines() if ln.strip()), "")
        if first:
            line += f" | {first[:200]}"
    return line, status


def row_to_event(row: sqlite3.Row) -> tuple:
    content = row["content"] or ""
    keys = row.keys()
    content_len = int(row["content_len"]) if "content_len" in keys and row["content_len"] is not None \
        else len(content)
    content_bytes = int(row["content_bytes"]) if "content_bytes" in keys and row["content_bytes"] is not None \
        else len(content.encode("utf-8"))
    if row["role"] == "tool":
        line, status = tool_summary(row["tool_name"], content, content_bytes)
        payload = {
            "message_id": row["id"],
            "role": "tool",
            "tool_name": row["tool_name"],
            "content": line,
            "status": status,
            "size": content_bytes,
            "content_len": content_len,
            "has_tool_calls": False,
            "compacted": row["compacted"],
            "raw_omitted": True,
        }
        poig = event_poignancy("tool", status)      # v0.6b (Q2)
    else:
        payload = {
            "message_id": row["id"],
            "role": row["role"],
            "tool_name": row["tool_name"],
            "content": content[:MAX_CONTENT],
            "content_len": content_len,
            "has_tool_calls": bool(row["tool_calls"]),
            "compacted": row["compacted"],
        }
        poig = event_poignancy(row["role"])          # v0.6b (Q2)
    uid = row["message_uid"] or f"state_db:{row['id']}"
    return (
        float(row["timestamp"] or 0.0),
        "state_db",
        row["role"],
        row["session_id"],
        uid,
        json.dumps(payload, ensure_ascii=False),
        poig,
    )


def poll_once(state: sqlite3.Connection, cortex: sqlite3.Connection, limit: int = 500) -> dict:
    cur_val = cdb.get_cursor(cortex, CURSOR_NAME, default="0")
    after_id = int(cur_val or 0)
    rows = fetch_batch(state, after_id, limit)
    inserted = 0
    skipped = 0
    last_id = after_id
    for row in rows:
        ev = row_to_event(row)
        cur = cortex.execute(
            "INSERT OR IGNORE INTO events(ts, source, kind, session_id, message_uid, "
            "payload_json, poignancy) VALUES(?,?,?,?,?,?,?)",
            ev,
        )
        if cur.rowcount:
            inserted += 1
        else:
            skipped += 1
        last_id = row["id"]
    if rows:
        cortex.commit()
        cdb.set_cursor(cortex, CURSOR_NAME, last_id)
    return {"read": len(rows), "inserted": inserted, "skipped": skipped, "cursor": last_id}


def init_cursor(state: sqlite3.Connection, cortex: sqlite3.Connection,
                since_ts: float | None = None) -> int:
    """Поставить курсор на «сейчас» — НЕ тянуть историю при первом старте.

    since_ts=None -> MAX(id) по всей таблице messages (всё старое отсекается).
    since_ts=<unix> -> MAX(id) среди сообщений с timestamp < since_ts
                       (т.е. первым делом заберём только то, что новее даты).
    Возвращает новый курсор. Идемпотентно.
    """
    if since_ts is None:
        row = state.execute("SELECT MAX(id) AS mid FROM messages").fetchone()
    else:
        row = state.execute(
            "SELECT MAX(id) AS mid FROM messages WHERE timestamp < ?",
            (since_ts,)).fetchone()
    new = int(row["mid"] or 0)
    cdb.set_cursor(cortex, CURSOR_NAME, new)
    return new


MAX_ERR_SLEEP = 60.0


def run_loop(state, cortex, limit: int, interval: float,
             max_iterations: int | None = None, sleep=time.sleep,
             poll=poll_once, log=None) -> int:
    """Бесконечный/ограниченный опрос с защитой от падения.

    Одна ошибка (занятая база, пропавший state.db, миграция на лету) не
    должна убивать демона: печатаем в stderr, спим с бэкоффом, продолжаем.
    Возвращает число обработанных исключений (для тестов).
    """
    err_sleep = interval
    errors = 0
    i = 0
    while max_iterations is None or i < max_iterations:
        i += 1
        try:
            res = poll(state, cortex, limit)
            if res["read"]:
                print(json.dumps(res, ensure_ascii=False), flush=True)
            err_sleep = interval          # успех сбрасывает бэкофф
            sleep(interval)
        except Exception as e:            # noqa: BLE001
            errors += 1
            err_sleep = min(max(err_sleep * 2, interval), MAX_ERR_SLEEP)
            msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} observe error: {type(e).__name__}: {e}"
            if log is not None:
                log(msg)
            else:
                print(msg, file=sys.stderr, flush=True)
            sleep(err_sleep)
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-db", default=DEFAULT_STATE_DB)
    ap.add_argument("--cortex-db", default=DEFAULT_CORTEX_DB)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--init-cursor", action="store_true",
                    help="поставить курсор на MAX(id) (не тянуть историю) и выйти")
    ap.add_argument("--since", type=float, default=None,
                    help="курсор = MAX(id) старше этой unix-метки времени; новее — заберём")
    args = ap.parse_args()

    state = open_state_ro(args.state_db)
    cortex = cdb.connect(args.cortex_db)

    if args.init_cursor or args.since is not None:
        new = init_cursor(state, cortex, since_ts=args.since)
        print(json.dumps({"cursor_init": new, "since": args.since}, ensure_ascii=False))
        return 0

    if args.loop:
        run_loop(state, cortex, args.limit, args.interval)
    else:
        res = poll_once(state, cortex, args.limit)
        print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
