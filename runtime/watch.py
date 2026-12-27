#!/usr/bin/env python3
"""watch.py — сторож живого прогона гомункула.

Проверки (по RUN-PLAN-live.md):
  1. нет строки tick_log дольше 3× интервала (180 с при 60 с) -> АЛЕРТ;
  2. рестартов юнита > 3 за час -> АЛЕРТ;
  3. thoughts не растут при processed-событиях > 0 дольше 6 ч -> запись в лог (не алерт).

Алерт — в R&D-комнату через ~/.hermes/bin/mx_send_text.py (без @упоминаний,
чтобы не будить соседнего агента). Троттлинг: не чаще 1 раза в THROTTLE_S.
Состояние — runtime/watch_state.json. Запуск: таймером каждые 5 мин.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = "/var/lib/homunculus/cortex.db"
DEFAULT_STATE = str(Path(__file__).resolve().parent / "watch_state.json")


UNIT = "homunculus-loop.service"
THROTTLE_S = 1800
THOUGHTS_STALL_S = 6 * 3600


def _load_state(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _save_state(path: str, st: dict) -> None:
    Path(path).write_text(json.dumps(st, ensure_ascii=False, indent=1))


def _db_metrics(db: str) -> dict:
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    c.execute("PRAGMA busy_timeout=3000")
    try:
        row = c.execute("SELECT MAX(ts) FROM tick_log").fetchone()
        last_tick = float(row[0]) if row and row[0] is not None else None
        live_start = None
        if last_tick is None:
            ls = c.execute("SELECT value FROM meta WHERE key='live_start_ts'").fetchone()
            if ls is not None:
                live_start = float(ls[0])
        ev = c.execute("SELECT count(*), sum(processed) FROM events").fetchone()
        n_thoughts, last_thought = c.execute(
            "SELECT count(*), MAX(ts) FROM thoughts").fetchone()
        n_events = int(ev[0] or 0)
        n_proc = int(ev[1] or 0)
        return {"last_tick": last_tick, "events": n_events, "processed": n_proc,
                "thoughts": int(n_thoughts or 0),
                "last_thought": float(last_thought) if last_thought is not None else None,
                "live_start": live_start}
    finally:
        c.close()


def _unit_info(unit: str = UNIT) -> dict:
    try:
        out = subprocess.run(
            ["systemctl", "--user", "show", unit,
             "-p", "NRestarts", "-p", "ActiveState", "-p", "SubState"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    d = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d


def _alert(room: str, text: str) -> bool:
    """Публичная версия: алерт идёт в stdout/journal (внешняя нотификация — плагин)."""
    print(text, flush=True)
    return True


def check(db: str, interval: float, state_path: str, room: str,
          alert: bool = True, now: float | None = None,
          stop_file: str | None = None, unit: str = UNIT) -> dict:
    now = time.time() if now is None else now
    st = _load_state(state_path)
    m = _db_metrics(db)
    u = _unit_info(unit)
    alerts = []
    notes = []
    if stop_file is None:
        stop_file = str(Path(__file__).resolve().parent / "STOP")
    paused = Path(stop_file).exists()

    # 1) свежесть tick_log
    last_tick = m["last_tick"]
    stale_s = None if last_tick is None else now - last_tick
    if last_tick is None:
        ls = m.get("live_start")
        if ls is not None and now - ls < 3 * interval:
            notes.append(f"старт живого прогона {now - ls:.0f} с назад — первого тика ещё нет")
        else:
            alerts.append("tick_log пуст — ни одного тика")
    elif stale_s > 3 * interval:
        if paused:
            # пауза по STOP-файлу — это не сбой: loopd спит намеренно
            notes.append(f"loop на паузе (STOP-файл {stop_file}), "
                         f"последний тик {stale_s:.0f} с назад")
        else:
            alerts.append(f"нет tick_log дольше 3×интервала ({stale_s:.0f} с при {interval:.0f} с)")

    # 2) рестарты юнита за час
    try:
        nr = int(u.get("NRestarts", "0"))
    except ValueError:
        nr = 0
    prev = st.get("nrestarts")
    restarts_log = [t for t in st.get("restarts", []) if now - t < 3600]
    if prev is not None and nr > prev:
        restarts_log.append(now)          # не знаем точного времени — помечаем сейчас
    st["nrestarts"] = nr
    st["restarts"] = restarts_log
    if len(restarts_log) > 3:
        alerts.append(f"рестартов юнита {len(restarts_log)} за час (NRestarts={nr})")

    # 3) thoughts не растут при непустом входе — заметка, не алерт
    lt = m["last_thought"]
    if m["processed"] > 0 and (lt is None or now - lt > THOUGHTS_STALL_S):
        notes.append(f"thoughts не растут {0 if lt is None else now - lt:.0f} с при "
                     f"processed={m['processed']} (events={m['events']})")

    notified = False
    if alerts:
        raw = " · ".join(alerts)
        if alert and now - float(st.get("last_alert_ts") or 0) >= THROTTLE_S:
            text = f"⚠️ гомункул loop: {raw}"
            notified = _alert(room, text)
            if notified:
                st["last_alert_ts"] = now
        st["last_alert_text"] = raw

    _save_state(state_path, st)
    return {"ts": now, "stale_s": stale_s, "alerts": alerts, "notes": notes,
            "notified": notified, "unit": u, "metrics": m}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--state", default=DEFAULT_STATE)
    ap.add_argument("--room", default="")   # публичная версия: нотификация — stdout/journal
    ap.add_argument("--no-alert", action="store_true")
    ap.add_argument("--stop-file", default=str(Path(__file__).resolve().parent / "STOP"))
    ap.add_argument("--unit", default=UNIT)
    args = ap.parse_args()
    res = check(args.db, args.interval, args.state, args.room, alert=not args.no_alert,
                stop_file=args.stop_file, unit=args.unit)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
