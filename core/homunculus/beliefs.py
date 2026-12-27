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
    "max_active_hard": 200,   # v0.5: активных больше -> самые слабые в dormant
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


def _enforce_max_active(conn, p: dict) -> int:
    """v0.5: активных больше max_active_hard -> самые слабые в state='dormant'.

    Dormant исключены из дедуп-скана и из top-3 промпта (там только active).
    """
    hard = int(p.get("max_active_hard", 200))
    cnt = conn.execute("SELECT count(*) FROM beliefs WHERE state='active'").fetchone()[0]
    if cnt <= hard:
        return 0
    extra = cnt - hard
    rows = conn.execute(
        "SELECT id FROM beliefs WHERE state='active' "
        "ORDER BY confidence ASC, COALESCE(updated_ts, ts) ASC LIMIT ?",
        (extra,)).fetchall()
    for r in rows:
        conn.execute("UPDATE beliefs SET state='dormant' WHERE id=?", (r["id"],))
    conn.commit()
    return len(rows)


def form(conn, now: float | None = None) -> dict | None:
    """Одно убеждение за вызов. None — если источников нет или LLM выключена.

    v0.5: LLM получает top-3 активных убеждений и отвечает строкой
    «Отношение: новое|повтор <id>|противоречие <id>»; есть строка с валидным
    id — верим ей (снимает антонимы и перефразы); нет строки / id не из
    промпта — падаем на лексическую эвристику (dup 0.80 / near 0.60 / negation).
    """
    if not llm.enabled(conn):
        return None
    now = time.time() if now is None else now
    p = load_params(conn)
    texts, refs = _sources(conn, p)
    if not texts or not refs:
        return None

    rows = conn.execute(
        "SELECT id, text, confidence FROM beliefs WHERE state='active' "
        "ORDER BY COALESCE(updated_ts, ts) DESC, id DESC LIMIT ?",
        (int(p.get("max_active", 200)),)).fetchall()
    existing = [(int(r["id"]), r["text"] or "") for r in rows[:3]]
    res = llm.generate_belief(conn, texts, existing=existing)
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
    dup_th = float(p.get("dup_threshold", 0.80))
    near_th = float(p.get("near_threshold", 0.60))
    step = float(p.get("confidence_step", 0.10))
    max_conf = float(p.get("max_confidence", 0.95))
    active_ids = {int(r["id"]) for r in rows}
    kind = (res.get("relation") or "").lower() or None
    rid = res.get("relation_id")

    # --- v0.5: отношение от LLM (top-3 active были в промпте) ------------------
    if kind == "повтор" and rid in active_ids:
        row = next(r for r in rows if int(r["id"]) == rid)
        conf = min(max_conf, float(row["confidence"] or 0.5) + step)
        conn.execute("UPDATE beliefs SET confidence=?, updated_ts=? WHERE id=?",
                     (conf, now, rid))
        added = _bump_evidence(conn, rid, refs)
        conn.commit()
        return {"written": False, "action": "reinforced", "id": rid,
                "via": "llm_relation", "confidence": round(conf, 3),
                "evidence_added": added, "llm": info}

    superseded = None
    if kind == "противоречие" and rid in active_ids:
        conn.execute("UPDATE beliefs SET state='superseded', updated_ts=? WHERE id=?",
                     (now, rid))
        superseded = rid

    # v0.5.1 (P2-1, ревизия 28.12.2026): similarity-скан работает и при
    # kind=='новое' — железный сигнал (dup >= 0.80 / near 0.60-0.80) важнее
    # слова модели; иначе «новое» при similarity=1.0 плодило точный дубль
    # (active 1->2). Исключения: «противоречие» с валидным id уже отработано
    # (superseded выше, скан не нужен), а negation-ветку для «новое» не
    # применяем — модель сказала: новое.
    if not (kind == "противоречие" and rid in active_ids):
        best_id, best_sim, best_text, best_conf = None, 0.0, "", 0.0
        for r in rows:
            s = memory.similarity(text, r["text"] or "")
            if s > best_sim:
                best_id, best_sim = int(r["id"]), s
                best_text, best_conf = r["text"] or "", float(r["confidence"] or 0.5)
        contradicted = None
        if kind != "новое":
            contradicted = (best_id if (best_id is not None and
                                        _contradicts(text, best_text, p)) else None)
            if contradicted is not None:
                best_id = None
                best_sim = 0.0
        if best_id is not None and best_sim >= near_th:
            near = best_sim < dup_th
            conf = min(max_conf, best_conf + (step / 2.0 if near else step))
            conn.execute(
                "UPDATE beliefs SET confidence=?, updated_ts=? WHERE id=?",
                (conf, now, best_id))
            added = _bump_evidence(conn, best_id, refs)
            conn.commit()
            return {"written": False, "action": "reinforced", "id": best_id,
                    "near": near,
                    "via": "llm_new_similarity" if kind == "новое" else "heuristic",
                    "confidence": round(conf, 3), "sim": round(best_sim, 4),
                    "evidence_added": added, "llm": info}
        if contradicted is not None:
            conn.execute("UPDATE beliefs SET state='superseded', updated_ts=? WHERE id=?",
                         (now, contradicted))
            superseded = contradicted

    cur = conn.execute(
        "INSERT INTO beliefs(ts, text, confidence, centrality, rigidity, state, "
        " evidence_ids, updated_ts) VALUES(?,?,?,?,?,?,?,?)",
        (now, text, 0.5, 0.5, 0.5, "active", ev, now))
    conn.commit()
    dormant = _enforce_max_active(conn, p)
    out = {"written": True, "action": "new", "id": cur.lastrowid,
           "superseded": superseded, "evidence_ids": ev, "llm": info}
    if dormant:
        out["dormant"] = dormant
    return out


def list_active(conn, limit: int = 20) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT id, ts, text, confidence, state, evidence_ids FROM beliefs "
        "WHERE state='active' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
