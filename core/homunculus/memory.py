"""memory.py — эпизодическая память: запись мыслей с анти-петлёй (T2) и recall.

T2 (коллега, 27.12.2026): дубль мысли ищется НЕ по точному тексту, а по
нормализованной похожести (регистр/пунктуация/ё→е + множество токенов +
SequenceMatcher). Меняешь слова местами — всё ещё та же мысль: Jaccard по
set токенов = 1.0.

Порог и веса — в конфиге (meta.memory_params):
  dup_threshold  0.80  >= -> НЕ пишем (затухает)
  near_threshold 0.60  >= -> пишем с флагом near_dup (poignancy 1)
  recency_decay  0.99  ^ часов
  weights        recency 0.5 / relevance 3.0 / importance 2.0  (min-max 1..1..1)

Recall: 0.5·recency + 3·relevance + 2·importance (min-max по кандидатам).
importance (poignancy) ставится ОДИН РАЗ при записи и на чтении не пересчитывается.
"""
from __future__ import annotations

import json
import re
import time
from difflib import SequenceMatcher

DEFAULT_MEMORY_PARAMS = {
    "dup_threshold": 0.80,
    "near_threshold": 0.60,
    "recency_decay": 0.99,
    "weights": {"recency": 0.5, "relevance": 3.0, "importance": 2.0},
    "dup_window": 200,
    "reflection_importance": 5.0,  # рефлексия «тяжелее» факта в recall
    # v0.5: episodes/semantic в recall (флаги — чтобы отключить в soak/тестах)
    "include_episodes": True,
    "include_semantic": True,
    "semantic_importance": 6.0,
}

_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = (text or "").lower().replace("ё", "е")
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def tokens(text: str) -> set:
    return {w for w in normalize(text).split() if len(w) > 1}


def jaccard(a: str, b: str) -> float:
    A, B = tokens(a), tokens(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def similarity(a: str, b: str) -> float:
    """max(Jaccard по set токенов, SequenceMatcher по нормализованным строкам)."""
    ja = jaccard(a, b)
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return 1.0
    sm = SequenceMatcher(None, na, nb).ratio()
    return max(ja, sm)


def load_params(conn=None) -> dict:
    params = dict(DEFAULT_MEMORY_PARAMS)
    if conn is None:
        return params
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='memory_params'").fetchone()
    except Exception:
        return params
    if not row:
        return params
    try:
        user = json.loads(row["value"])
    except Exception:
        return params
    params.update(user or {})
    return params


def find_duplicate(conn, text: str, params: dict | None = None):
    """Ищет самую похожую мысль среди последних dup_window. -> (id, sim) | None."""
    p = params or load_params(conn)
    limit = int(p.get("dup_window", 200))
    rows = conn.execute(
        "SELECT id, text FROM thoughts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    best = (None, 0.0)
    for r in rows:
        s = similarity(text, r["text"])
        if s > best[1]:
            best = (r["id"], s)
    return best if best[0] is not None else None


def record_thought(conn, text: str, *, motive: str | None = None,
                   poignancy: float = 1.0, emotion_snapshot: str | None = None,
                   depth: int = 0, parent_id: int | None = None,
                   evidence_ids: str | None = None,
                   source: str = "heuristic", llm: int = 0,
                   params: dict | None = None) -> dict:
    """Пишет мысль в thoughts, если она не дубль. Возвращает квитанцию T2."""
    p = params or load_params(conn)
    dup_th = float(p.get("dup_threshold", 0.80))
    near_th = float(p.get("near_threshold", 0.60))

    dup = find_duplicate(conn, text, p)
    if dup and dup[1] >= dup_th:
        return {"written": False, "dup_of": dup[0], "sim": round(dup[1], 4),
                "near": True}
    near = bool(dup and dup[1] >= near_th)
    if near:
        poignancy = 1.0  # почти-дубль: значимость сбрасывается, не копится

    cur = conn.execute(
        "INSERT INTO thoughts(ts, text, motive, emotion_snapshot, depth, parent_id,"
        " evidence_ids, tokens, poignancy, source, llm) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (time.time(), text, motive, emotion_snapshot, depth, parent_id,
         evidence_ids, len(tokens(text)), float(poignancy), source, int(llm)))
    conn.commit()
    return {"written": True, "id": cur.lastrowid, "sim": round(dup[1], 4) if dup else 0.0,
            "near": near}


def append_evidence(conn, thought_id: int, evidence_ids) -> int:
    """T2 (v0.2, коллега 27.12.2026): дубль не выбрасывает вход — новые события
    прилепляются к существующей мысли в evidence_ids. Возвращает число добавленных."""
    row = conn.execute("SELECT evidence_ids FROM thoughts WHERE id=?",
                       (thought_id,)).fetchone()
    if row is None:
        return 0
    cur = [x for x in (row["evidence_ids"] or "").split(",") if x]
    new = [x for x in evidence_ids if x and x not in cur]
    if not new:
        return 0
    cur.extend(new)
    conn.execute("UPDATE thoughts SET evidence_ids=? WHERE id=?",
                 (",".join(cur), thought_id))
    conn.commit()
    return len(new)


def recall(conn, query: str, k: int = 5, now: float | None = None,
           params: dict | None = None, relevance_fn=None) -> list[dict]:
    """Recall: 0.5·recency + 3·relevance + 2·importance, min-max по кандидатам.

    ⚠️ В generative_agents relevance = косинус эмбеддингов. Здесь, в v0, это
    лексическая похожесть (Jaccard по токенам) — ЦИФРЫ recall с оригиналом не
    сравнивать до подмены relevance_fn на эмбеддинг-косинус (qwen3-embedding:4b / :8083).
    Подмена — один аргумент relevance_fn(query, text)->float, без переписывания.
    """
    p = params or load_params(conn)
    w = p.get("weights", DEFAULT_MEMORY_PARAMS["weights"])
    decay = float(p.get("recency_decay", 0.99))
    now = time.time() if now is None else now

    rows = []
    for r in conn.execute(
            "SELECT id, ts, text, poignancy FROM thoughts ORDER BY id DESC LIMIT 500"):
        rows.append({"ref": f"t:{r['id']}", "kind": "thought", "id": r["id"],
                     "ts": r["ts"], "text": r["text"],
                     "poignancy": float(r["poignancy"] or 1.0)})
    # рефлексии — тоже кандидаты recall («тяжелее» факта: importance = refl_imp)
    refl_imp = float(p.get("reflection_importance",
                           DEFAULT_MEMORY_PARAMS["reflection_importance"]))
    for r in conn.execute(
            "SELECT id, ts, text FROM reflections ORDER BY id DESC LIMIT 200"):
        rows.append({"ref": f"r:{r['id']}", "kind": "reflection", "id": r["id"],
                     "ts": r["ts"], "text": r["text"], "poignancy": refl_imp})
    # v0.5: эпизоды (dissolved=0) и семантика — тоже кандидаты recall
    if p.get("include_episodes", True):
        try:
            for r in conn.execute(
                    "SELECT id, ts, summary, importance FROM episodes "
                    "WHERE dissolved=0 ORDER BY id DESC LIMIT 200"):
                rows.append({"ref": f"ep:{r['id']}", "kind": "episode", "id": r["id"],
                             "ts": r["ts"], "text": r["summary"] or "",
                             "poignancy": float(r["importance"] or 1.0)})
        except Exception:
            pass
    if p.get("include_semantic", True):
        sem_imp = float(p.get("semantic_importance",
                              DEFAULT_MEMORY_PARAMS["semantic_importance"]))
        try:
            for r in conn.execute(
                    "SELECT id, ts, fact FROM semantic ORDER BY id DESC LIMIT 200"):
                rows.append({"ref": f"sem:{r['id']}", "kind": "semantic", "id": r["id"],
                             "ts": r["ts"], "text": r["fact"] or "",
                             "poignancy": sem_imp})
        except Exception:
            pass
    if not rows:
        return []

    rec = [decay ** max(0.0, (now - float(r["ts"])) / 3600.0) for r in rows]
    rel_fn = relevance_fn or jaccard
    rel = [rel_fn(query, r["text"]) for r in rows]
    imp = [float(r["poignancy"] or 1.0) for r in rows]

    def mm(v):
        lo, hi = min(v), max(v)
        if hi - lo <= 1e-12:
            return [0.0 for _ in v]
        return [(x - lo) / (hi - lo) for x in v]

    nr, nl, ni = mm(rec), mm(rel), mm(imp)
    scored = []
    for i, r in enumerate(rows):
        s = w["recency"] * nr[i] + w["relevance"] * nl[i] + w["importance"] * ni[i]
        scored.append((s, r))
    scored.sort(key=lambda t: t[0], reverse=True)
    out = []
    for s, r in scored[:k]:
        out.append({"ref": r["ref"], "kind": r["kind"], "id": r["id"],
                    "score": round(s, 4), "text": r["text"],
                    "poignancy": float(r["poignancy"] or 1.0)})
    return out
