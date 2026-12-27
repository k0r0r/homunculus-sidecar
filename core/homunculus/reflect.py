"""reflect.py — рефлексия (идеи generative_agents, детерминированная v0).

importance_trigger (meta, старт 150) уменьшается на poignancy каждой записанной
мысли; при <= 0 -> рефлексия: берём 3 focal points по последним мыслям,
формируем insight (без LLM, шаблоном — LLM подключится, когда будет модель),
пишем в reflections с evidence_ids и depth = 1 + max(parent.depth), trigger сбрасываем.
"""
from __future__ import annotations

import json
import time

from homunculus import memory

DEFAULT_REFLECT_PARAMS = {
    "importance_trigger": 150.0,
    "focal_points": 3,
    "max_depth": 3,  # потолок глубины: матрёшка из рефлексий не растёт бесконечно
}

META_TRIGGER = "importance_trigger"


def _get_trigger(conn, p):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (META_TRIGGER,)).fetchone()
    if row is None:
        return float(p.get("importance_trigger", 150.0))
    try:
        return float(row["value"])
    except Exception:
        return float(p.get("importance_trigger", 150.0))


def _set_trigger(conn, v):
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (META_TRIGGER, str(v)))
    conn.commit()


def load_params(conn=None) -> dict:
    p = dict(DEFAULT_REFLECT_PARAMS)
    if conn is None:
        return p
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='reflect_params'").fetchone()
        if row:
            p.update(json.loads(row["value"]))
    except Exception:
        pass
    return p


def note_poignancy(conn, poignancy: float = 1.0) -> float:
    """Списывает poignancy с триггера. Возвращает остаток."""
    p = load_params(conn)
    t = _get_trigger(conn, p) - float(poignancy)
    _set_trigger(conn, t)
    return t


def due(conn) -> bool:
    p = load_params(conn)
    return _get_trigger(conn, p) <= 0.0


def reflect(conn, k: int | None = None, source: str = "heuristic",
            llm: int = 0, insight_fn=None, reset_trigger: bool = True) -> dict | None:
    """Одна рефлексия: focal points -> insight -> reflections. None, если мыслей нет.

    insight_fn — опциональный генератор текста (LLM): принимает список текстов
    focal-мыслей -> возвращает строку или None. Если вернул пусто/упал — падаем
    на шаблон (source='heuristic', llm=0), чтобы рефлексия не терялась.
    """
    p = load_params(conn)
    k = int(k or p.get("focal_points", 3))
    rows = conn.execute(
        "SELECT id, text, poignancy, depth FROM thoughts ORDER BY id DESC LIMIT ?", (k,)
    ).fetchall()
    if not rows:
        return None

    # focal points: самые «значимые» из последних (по poignancy, затем по свежести)
    focal = sorted(rows, key=lambda r: (float(r["poignancy"] or 1.0), r["id"]), reverse=True)[:k]
    evidence = ",".join(str(r["id"]) for r in focal)

    # depth = 1 + max(depth) у focal-мыслей; на потолке max_depth — стоп
    depth = 1 + max(int(r["depth"] or 0) for r in focal)
    max_depth = int(p.get("max_depth", 3))
    if depth > max_depth:
        if reset_trigger:                     # v0.4a: только due-рефлексия сбрасывает счётчик
            _set_trigger(conn, float(p.get("importance_trigger", 150.0)))
        return {"skipped": "max_depth", "depth_candidate": depth,
                "max_depth": max_depth}

    # insight: LLM-генератор (если передан), иначе детерминированный шаблон
    text = None
    if insight_fn is not None:
        try:
            got = insight_fn([r["text"] or "" for r in focal])
            if got and str(got).strip():
                text = str(got).strip()
                source, llm = "llm", 1
        except Exception:
            text = None
    if not text:
        heads = "; ".join((r["text"] or "")[:120].replace("\n", " ") for r in focal)
        text = f"Рефлексия по {len(focal)} focal points: {heads}"

    cur = conn.execute(
        "INSERT INTO reflections(ts, text, evidence_ids, depth, source, llm) "
        "VALUES(?,?,?,?,?,?)",
        (time.time(), text, evidence, depth, source, int(llm)))

    # сброс триггера: v0.4a — только у due-рефлексии (importance_trigger <= 0);
    # continuity-рефлексия счётчик НЕ трогает, иначе он не доживёт до нуля
    if reset_trigger:
        _set_trigger(conn, float(p.get("importance_trigger", 150.0)))
    conn.commit()
    return {"id": cur.lastrowid, "depth": depth, "evidence_ids": evidence,
            "text": text, "source": source, "llm": int(llm)}
