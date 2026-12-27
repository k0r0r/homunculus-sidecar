"""beliefs.py — живые убеждения (v0.4b, решение владельца 27.12.2026).

Схема:
  * LLM-вызов kind='belief' по top-k свежих мыслей и рефлексий;
  * evidence_ids ОБЯЗАТЕЛЬНЫ (без них не пишем — убеждение без опоры = фантазия);
  * дедуп по similarity (memory.similarity, как T2 мыслей):
        >= dup_threshold        -> не плодим: confidence += step (повтор = подкрепление)
        псевдо-противоречие     -> старое state='superseded', новое active
        иначе                   -> новое active, confidence 0.5
  * ворота в выборе действия (no_events + urgency >= 0.6) — в action.py,
    здесь только исполнение;
  * цена 1 ед. энергии — через meta.action_params.cost_tokens.belief (не код).

Столбцы beliefs.evidence_ids/embedding/updated_ts — миграция 7.
"""
from __future__ import annotations

import json
import time

from homunculus import llm, memory

DEFAULT_BELIEF_PARAMS = {
    "top_k": 5,
    "recount_reflections": 2,
    "dup_threshold": 0.80,
    "near_threshold": 0.60,   # v0.4b.1: почти-повтор (перефраз) — тоже подкрепление
    "contradict_min": 0.55,
    "confidence_step": 0.10,
    "max_confidence": 0.95,
    "min_confidence": 0.10,
    "max_active": 200,
    "min_text_chars": 12,
    "nothing_new": ("нечего добавить", "нечего добавить.", "нет нового убеждения"),
}

_NEG = {"не", "нет", "нельзя", "никогда", "никто", "ничто", "ничего", "без"}


def load_params(conn=None) -> dict:
    p = dict(DEFAULT_BELIEF_PARAMS)
    if conn is None:
        return p
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='belief_params'").fetchone()
        if row:
            p.update(json.loads(row["value"]) or {})
    except Exception:
        pass
    return p


def _sources(conn, p: dict) -> tuple[list[str], list[str]]:
    """Свежие мысли (top_k) + рефлексии -> (тексты, evidence refs)."""
    k = int(p.get("top_k", 5))
    rk = int(p.get("recount_reflections", 2))
    texts: list[str] = []
    refs: list[str] = []
    for r in conn.execute(
            "SELECT id, text FROM thoughts ORDER BY id DESC LIMIT ?", (k,)).fetchall():
        texts.append(r["text"] or "")
        refs.append(f"t:{r['id']}")
    for r in conn.execute(
            "SELECT id, text FROM reflections ORDER BY id DESC LIMIT ?", (rk,)).fetchall():
        texts.append(r["text"] or "")
        refs.append(f"r:{r['id']}")
    pairs = [(t, ref) for t, ref in zip(texts, refs) if (t or "").strip()]
    return [t for t, _ in pairs], [ref for _, ref in pairs]


def _neg_count(text: str) -> int:
    return sum(1 for w in memory.normalize(text).split() if w in _NEG)


def _contradicts(a: str, b: str, p: dict) -> bool:
    """Противоречие-эвристика: высокая лексическая близость + разное число отрицаний.

    ⚠️ Сравниваем ЧИСЛО «не»-слов, а не множество токенов: «люблю, когда меня
    не слышат» и «не люблю, когда меня не слышат» дают одинаковое множество
    токенов (Jaccard 1.0), но разное число отрицаний (1 vs 2) — иначе дубль
    навсегда закреплял бы противоречие как «подкрепление» (поймано тестом).
    """
    ta, tb = memory.tokens(a), memory.tokens(b)
    if not ta or not tb:
        return False
    j = len(ta & tb) / len(ta | tb)
    if j < float(p.get("contradict_min", 0.55)):
        return False
    return _neg_count(a) != _neg_count(b)


def _bump_evidence(conn, belief_id: int, refs: list[str]) -> int:
    row = conn.execute("SELECT evidence_ids FROM beliefs WHERE id=?",
                       (belief_id,)).fetchone()
    if row is None:
        return 0
    cur = [x for x in (row["evidence_ids"] or "").split(",") if x]
    new = [x for x in refs if x and x not in cur]
    if not new:
        return 0
    cur.extend(new)
    conn.execute("UPDATE beliefs SET evidence_ids=? WHERE id=?",
                 (",".join(cur), belief_id))
    return len(new)


def form(conn, now: float | None = None) -> dict | None:
    """Одно убеждение за вызов. None — если источников нет или LLM выключена."""
    if not llm.enabled(conn):
        return None
    now = time.time() if now is None else now
    p = load_params(conn)
    texts, refs = _sources(conn, p)
    if not texts or not refs:
        return None

    res = llm.generate_belief(conn, texts)
    info = {"ok": res.get("ok"), "latency_ms": res.get("latency_ms"),
            "response_tokens": res.get("response_tokens"),
            "error": res.get("error")}
    if not res.get("ok") or not (res.get("text") or "").strip():
        return {"written": False, "reason": "llm_error", "llm": info,
                "evidence_ids": ",".join(refs)}

    text = str(res["text"]).strip()[: llm.MAX_THOUGHT_CHARS]
    if len(text) < int(p.get("min_text_chars", 12)) or \
            any(n in text.lower() for n in p.get("nothing_new", ())):
        return {"written": False, "reason": "nothing_new", "llm": info,
                "evidence_ids": ",".join(refs)}

    ev = ",".join(refs)
    rows = conn.execute(
        "SELECT id, text, confidence FROM beliefs WHERE state='active' "
        "ORDER BY id DESC LIMIT ?", (int(p.get("max_active", 200)),)).fetchall()
    best_id, best_sim, best_text, best_conf = None, 0.0, "", 0.0
    for r in rows:
        s = memory.similarity(text, r["text"] or "")
        if s > best_sim:
            best_id, best_sim = r["id"], s
            best_text, best_conf = r["text"] or "", float(r["confidence"] or 0.5)

    dup_th = float(p.get("dup_threshold", 0.80))
    step = float(p.get("confidence_step", 0.10))
    contradicted = best_id if (best_id is not None and _contradicts(text, best_text, p)) else None
    if contradicted is not None:
        best_id = None          # не «повтор»: пойдём веткой superseded + new
        best_sim = 0.0
    # v0.4b.1: перефраз того же убеждения даёт similarity 0.67-0.77 (замер на
    # qwen3-эмбеддингах/лексике), т.е. ниже dup_threshold 0.80 -> копились бы
    # почти-дубли. Поэтому band [near_threshold, dup_threshold) тоже подкрепляет,
    # но половинным шагом.
    near_th = float(p.get("near_threshold", 0.60))
    if best_id is not None and best_sim >= near_th:
        near = best_sim < dup_th
        conf = min(float(p.get("max_confidence", 0.95)),
                   best_conf + (step / 2.0 if near else step))
        conn.execute(
            "UPDATE beliefs SET confidence=?, updated_ts=? WHERE id=?",
            (conf, now, best_id))
        added = _bump_evidence(conn, best_id, refs)
        conn.commit()
        return {"written": False, "action": "reinforced", "id": best_id,
                "near": near, "confidence": round(conf, 3),
                "sim": round(best_sim, 4), "evidence_added": added, "llm": info}

    superseded = None
    if contradicted is not None:
        conn.execute("UPDATE beliefs SET state='superseded', updated_ts=? WHERE id=?",
                     (now, contradicted))
        superseded = contradicted

    cur = conn.execute(
        "INSERT INTO beliefs(ts, text, confidence, centrality, rigidity, state, "
        " evidence_ids, updated_ts) VALUES(?,?,?,?,?,?,?,?)",
        (now, text, 0.5, 0.5, 0.5, "active", ev, now))
    conn.commit()
    return {"written": True, "action": "new", "id": cur.lastrowid,
            "superseded": superseded, "evidence_ids": ev, "llm": info}


def list_active(conn, limit: int = 20) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, ts, text, confidence, state, evidence_ids FROM beliefs "
        "WHERE state='active' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
