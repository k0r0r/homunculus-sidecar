#!/usr/bin/env python3
"""loopd.py — раннер thought-loop гомункула (живой прогон).

Один оборот = run_once(conn) (tick -> действие -> settle). Цикл с фиксированным
интервалом; ошибка не убивает процесс (лог, переоткрытие conn, continue).
Выключатель — файл STOP (по умолчанию <runtime>/STOP): пока он есть, loopd
стоит на паузе (спит, не тикает). systemctl --user stop — полный стоп.

Использование:
  python3 loopd.py --db /var/lib/homunculus/cortex.db --interval 60
  python3 loopd.py --db ... --once
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from homunculus import db as cdb          # noqa: E402
from homunculus.loop import run_once      # noqa: E402

DEFAULT_STOP = str(Path(__file__).resolve().parent / "STOP")


def run(db_path: str, *, interval: float = 60.0, once: bool = False,
        stop_file: str | None = DEFAULT_STOP, max_iterations: int | None = None,
        sleep=time.sleep, log=print) -> dict:
    """Цикл тиков. Возвращает {'ticks': N, 'errors': N, 'paused': N}."""
    conn = None
    ticks = 0
    errors = 0
    paused = 0
    iters = 0
    while max_iterations is None or iters < max_iterations:
        iters += 1
        if stop_file and Path(stop_file).exists():
            paused += 1
            log(json.dumps({"event": "paused", "stop_file": stop_file}, ensure_ascii=False))
            sleep(interval)
            continue
        try:
            if conn is None:
                conn = cdb.connect(db_path)
            out = run_once(conn)
            ticks += 1
            log(json.dumps({
                "event": "tick", "n": ticks,
                "action": out.get("action"), "reason": out.get("reason"),
            }, ensure_ascii=False))
        except Exception as e:                # noqa: BLE001
            errors += 1
            log(f"loopd error: {type(e).__name__}: {e}")
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            conn = None                        # переоткрыть на следующей итерации
        if once:
            break
        sleep(interval)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    return {"ticks": ticks, "errors": errors, "paused": paused}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "cortex.db"))
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stop-file", default=DEFAULT_STOP)
    ap.add_argument("--max-iterations", type=int, default=None)
    args = ap.parse_args()
    res = run(args.db, interval=args.interval, once=args.once,
              stop_file=args.stop_file, max_iterations=args.max_iterations)
    print(json.dumps({"event": "done", **res}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
