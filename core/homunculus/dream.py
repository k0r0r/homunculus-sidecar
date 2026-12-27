"""dream.py — сон/консолидация памяти (v0.4b, решение владельца 27.12.2026).

Три шага (все детерминированные, эмбеддинги — только здесь):
  1) episodes: свежие мысли (cursor dream_thought_cursor) свёртываются в эпизод
     (summary = склейка мыслей) + embedding (Ollama /api/embed, keep_alive по
     дефолту -> 5 мин и выгрузка, VRAM освобождается);
  2) консолидация: пары эпизодов с косинусом >= semantic_threshold сливаются
     в semantic (fact = склейка summary, embedding = среднее, source_ids)
     и помечаются dissolved=1;
  3) phi: эпизод старше суток, чей средний косинус к последним эпизодам
     ниже phi_threshold, «оторван» от свежего опыта -> semantic (fact=summary)
     + dissolved=1;
  4) ностальгия: самый старый эпизод (age >= nostalgia_age_s) всплывает:
     last_access=now, возвращается в квитанции dream.

Без эмбеддингов (embed вернул None) шаг 2/3 пропускается: эпизоды копятся,
консолидация случится, когда модель доступна. Цена — cost_tokens.dream (2 ед.),
эмбеддинги 0 ед. (телеметрия — embed_calls).
"""
from __future__ import annotations

import json
import time

from homunculus import embeddings

DEFAULT_DREAM_PARAMS = {
    "episode_batch": 8,            # сколько мыслей свёртывается в один эпизод
    "semantic_threshold": 0.80,    # cos >= -> пара эпизодов сливается в semantic
    "phi_threshold": 0.35,         # cos < -> эпизод оторван от свежих (-> semantic)
    "phi_age_s": 24 * 3600,        # phi проверяем только для эпизодов старше суток
    "phi_neighbours": 5,           # к скольким последним эпизодам считаем phi
    "nostalgia_age_s": 24 * 3600,
    "nostalgia_cooldown_s": 6 * 3600,   # v0.4b.1: не всплывать чаще раза в 6 ч
    "max_episodes": 200,
}

_CURSOR = "dream_thought_cursor"


def load_params(conn=None) -> dict:
    p = dict(DEFAULT_DREAM_PARAMS)
    if conn is None:
        return p
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='dream_params'").fetchone()
        if row:
            p.update(json.loads(row["value"]) or {})
    except Exception:
        pass
    return p


def _mean_vec(vecs):
    if not vecs:
        return None
    n = len(vecs[0])
    out = [0.0] * n
    for v in vecs:
        for i, x in enumerate(v):
            out[i] += x
    return [x / len(vecs) for x in out]


def _get_cursor(conn) -> int:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (_CURSOR,)).fetchone()
        return int(row["value"]) if row else 0
    except Exception:
        return 0


def _set_cursor(conn, v: int) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (_CURSOR, str(int(v))))
    conn.commit()


def dream(conn, now: float | None = None) -> dict:
    """Один сон. Возвращает квитанцию (episodes / consolidated / phi / nostalgia)."""
    now = time.time() if now is None else now
    p = load_params(conn)
    out = {"episodes_made": 0, "consolidated": 0, "phi_semantic": 0,
           "nostalgia": None, "embed_ok": None}

    # --- 1. эпизод из свежих мыслей -------------------------------------------
    cur = _get_cursor(conn)
    rows = conn.execute(
        "SELECT id, ts, text, poignancy FROM thoughts WHERE id > ? "
        "ORDER BY id ASC LIMIT ?", (cur, int(p.get("episode_batch", 8)))).fetchall()
    if rows:
        summary = " | ".join((r["text"] or "").strip()[:200] for r in rows
                             if (r["text"] or "").strip())[:2000]
        if summary:
            imp = max(1.0, sum(float(r["poignancy"] or 1.0) for r in rows) / len(rows))
            vecs = embeddings.embed(conn, [summary], kind="dream")
            out["embed_ok"] = bool(vecs)
            blob = embeddings.pack(vecs[0]) if vecs else None
            conn.execute(
                "INSERT INTO episodes(ts, summary, embedding, importance, last_access) "
                "VALUES(?,?,?,?,?)", (now, summary, blob, imp, now))
            out["episodes_made"] = 1
        _set_cursor(conn, rows[-1]["id"])
        conn.commit()

    # --- 2. консолидация: похожие эпизоды -> semantic -------------------------
    eps = conn.execute(
        "SELECT id, summary, embedding, ts FROM episodes "
        "WHERE dissolved=0 AND embedding IS NOT NULL ORDER BY id DESC LIMIT ?",
        (int(p.get("max_episodes", 200)),)).fetchall()
    vecs = {r["id"]: embeddings.unpack(r["embedding"]) for r in eps}
    thr = float(p.get("semantic_threshold", 0.80))
    merged_ids: set[int] = set()
    for i in range(len(eps)):
        if eps[i]["id"] in merged_ids:
            continue
        for j in range(i + 1, len(eps)):
            if eps[j]["id"] in merged_ids:
                continue
            cos = embeddings.cosine(vecs[eps[i]["id"]], vecs[eps[j]["id"]])
            if cos < thr:
                continue
            a, b = eps[i], eps[j]
            fact = (a["summary"][:900] + " ~ " + b["summary"][:900])[:1900]
            mv = _mean_vec([vecs[a["id"]], vecs[b["id"]]])
            cur2 = conn.execute(
                "INSERT INTO semantic(ts, fact, embedding, source_ids) VALUES(?,?,?,?)",
                (now, fact, embeddings.pack(mv) if mv else None,
                 f"ep:{a['id']},ep:{b['id']}"))
            conn.execute("UPDATE episodes SET dissolved=1 WHERE id IN (?,?)",
                         (a["id"], b["id"]))
            merged_ids.update({a["id"], b["id"]})
            out["consolidated"] += 1
            out.setdefault("semantic_ids", []).append(cur2.lastrowid)
            break
    conn.commit()

    # --- 3. phi: оторванные старые эпизоды -> semantic ------------------------
    fresh = eps[:int(p.get("phi_neighbours", 5))]
    fresh_vecs = [vecs[r["id"]] for r in fresh]
    for r in eps:
        if r["id"] in merged_ids or (now - float(r["ts"] or 0)) < float(p.get("phi_age_s", 86400)):
            continue
        others = [v for rr, v in zip(fresh, fresh_vecs) if rr["id"] != r["id"]]
        if not others:
            continue
        phi = sum(embeddings.cosine(vecs[r["id"]], v) for v in others) / len(others)
        if phi < float(p.get("phi_threshold", 0.35)):
            conn.execute(
                "INSERT INTO semantic(ts, fact, embedding, source_ids) VALUES(?,?,?,?)",
                (now, r["summary"][:1900], r["embedding"], f"ep:{r['id']}"))
            conn.execute("UPDATE episodes SET dissolved=1 WHERE id=?", (r["id"],))
            out["phi_semantic"] += 1
    conn.commit()

    # --- 4. ностальгия: самый старый эпизод всплывает --------------------------
    # v0.4b.1 (коллега 27.12.2026): раньше запрос всегда отдавал ОДИН и тот же
    # самый старый эпизод (проверено: 3 сна подряд -> id 1,1,1). Теперь —
    # наименее недавно всплывавший и не чаще раза в nostalgia_cooldown_s.
    # v0.5.4 (ревизия z): миграция 8 делает backfill last_access=ts и кладёт
    # индекс idx_episodes_last_access — ORDER BY больше не сканирует таблицу
    # целиком каждый сон (COALESCE индексом не покрывался).
    old = conn.execute(
        "SELECT id, ts, summary FROM episodes WHERE ts <= ? "
        "  AND (last_access IS NULL OR last_access <= ?) "
        "ORDER BY last_access ASC, ts ASC LIMIT 1",
        (now - float(p.get("nostalgia_age_s", 86400)),
         now - float(p.get("nostalgia_cooldown_s", 6 * 3600)))).fetchone()
    if old is not None:
        conn.execute("UPDATE episodes SET last_access=? WHERE id=?", (now, old["id"]))
        conn.commit()
        out["nostalgia"] = {"id": old["id"], "summary": (old["summary"] or "")[:300],
                            "age_h": round((now - float(old["ts"])) / 3600.0, 1)}

    return out
