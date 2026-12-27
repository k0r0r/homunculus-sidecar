"""loop.py — один оборот thought-loop на эвристиках (без LLM).

tick() -> решение -> исполнение действия -> запись -> settle() (расчёт по факту).

Действия v0:
  note    -> взять новые события (processed=0) -> мысль (heuristic) -> events.processed=1
  reflect -> reflect.reflect() (эвристический insight)
  nudge   -> nudges.from_recall(...) -> черновик (НЕ отправка)
  dream   -> noop (консолидация — позже)
  belief  -> noop (пересмотр убеждений — позже, когда будут beliefs)
  silence -> ничего

v0.2 (коллега, 27.12.2026), по soak-тесту 48 ч:
  * note без событий больше не выбирается (гейт no_events_actions), а если
    исполнитель всё же ничего не записал — settle(done=False) не списывает энергию;
  * T2-дубль не выбрасывает вход: события прилепляются к мысли в evidence_ids;
  * запрос/адресат nudge — из meta.action_params, не литералами;
  * мысль пишется с evidence_ids и emotion_snapshot (доминирующий аффект).
"""
from __future__ import annotations

import json
import time

from homunculus import affect, beliefs, dream, drives, llm, memory, nudges, reflect
from homunculus.action import Decision, load_params
from homunculus.tick import settle, tick


def _event_lines(events: list) -> list[str]:
    """Строки «роль: текст» из событий (для LLM и эвристики)."""
    parts = []
    for r in events:  # v0.3.2: размер чанка задаёт events_per_thought (caller)
        try:
            p = json.loads(r["payload_json"] or "{}")
        except Exception:
            p = {}
        txt = (p.get("content") or "").strip().replace("\n", " ")
        if not txt:
            continue
        role = p.get("role") or r["kind"] or "?"
        parts.append(f"{role}: {txt[:160]}")
    return parts


def heuristic_thought(events: list) -> str:
    """Собрать одну мысль-наблюдение из последних событий (без LLM).

    Без постоянного префикса «Наблюдение:»: он раздувал similarity в T2 и
    превращал любые две мысли в дубль (96 событий -> 2 мысли, остальные в утиль).
    """
    parts = _event_lines(events)
    if not parts:
        return ""
    return " | ".join(parts)


def _mark_events(conn, ids):
    if ids:
        q = ",".join("?" for _ in ids)
        conn.execute(f"UPDATE events SET processed=1 WHERE id IN ({q})", tuple(ids))
        conn.commit()


def _consume_events(conn, limit: int, motive: str, emo: str, *,
                    now: float, drive: str | None = None,
                    urgency: float | None = None,
                    emotion: str | None = None,
                    chunk_size: int = 5) -> dict:
    """Взять до limit необработанных событий и записать мысли (по 5 событий).

    v0.3 (коллега, 27.12.2026): один note берёт note_batch событий (4 мысли по 5) —
    иначе 5 событий на note при входе ~48 соб/ч копят очередь (6 ч: 3.5%).
    Дубль T2 не теряет вход: события уходят в evidence существующей мысли.
    v0.3-llm: если LLM включена — текст мысли из LLM (fallback на эвристику);
    если событий нет — мысль ПО ПАМЯТИ (recall -> LLM), только при LLM.
    """
    rows = conn.execute(
        "SELECT id, kind, payload_json FROM events WHERE processed=0 "
        "ORDER BY id ASC LIMIT ?", (limit,)).fetchall()
    written = merged = 0
    detail = None
    llm_info = None
    n_llm = 0
    emotions: list = []          # v0.6 (Q5): квитанции apply_emotion за note

    if not rows:
        # мысль ПО ПАМЯТИ: драйв сработал (urgency>=0.6), новых событий нет.
        # recall даёт контекст, LLM формулирует (драйв -> выборка -> мысль).
        # v0.5.4: query по-русски (drives.DRIVE_RU) — латинское имя драйва
        # давало relevance 0.0 по русским мыслям
        if not llm.enabled(conn):
            return {"events": 0, "written": 0, "merged": 0, "detail": None}
        rec = memory.recall(conn, query=drives.drive_query(drive), k=3, now=now)
        lines = [f"воспоминание: {str(x['text'])[:200]}" for x in rec]
        evidence = [x["ref"] for x in rec if x.get("ref")]
        if not lines:
            return {"events": 0, "written": 0, "merged": 0, "detail": None}
        res = llm.generate_thought(conn, lines, drive=drive,
                                   urgency=urgency, emotion=emotion)
        n_llm = 1
        llm_info = {"ok": res.get("ok"), "latency_ms": res.get("latency_ms"),
                    "response_tokens": res.get("response_tokens"),
                    "error": res.get("error")}
        text = res["text"] if (res.get("ok") and res.get("text")) else ""
        if not text:
            return {"events": 0, "written": 0, "merged": 0, "detail": None,
                    "llm_calls": n_llm,
                    "llm": llm_info, "memory_recall": evidence}
        poig = float(res.get("poignancy") or 1.0)          # v0.4a: 1..10 от LLM
        r = memory.record_thought(conn, text, motive=motive, poignancy=poig,
                                  evidence_ids=(",".join(evidence) or None),
                                  emotion_snapshot=emo, source="llm", llm=1)
        emotions = []
        if r.get("written"):
            reflect.note_poignancy(conn, poig)
            written = 1
            # v0.6 (Q5): эмоция из LLM -> affect (только source='llm')
            if res.get("emotion"):
                emotions.append(affect.apply_emotion(
                    conn, res.get("emotion"), poig, now, source="llm"))
        else:
            r["merged_evidence"] = memory.append_evidence(
                conn, r["dup_of"], evidence)
            merged = int(bool(r["merged_evidence"]))
        r["source"], r["llm"] = "llm", 1
        return {"events": 0, "written": written, "merged": merged, "detail": r,
                "llm_calls": n_llm,
                "llm": llm_info, "memory_recall": evidence,
                "emotions": emotions}

    chunk_size = max(1, int(chunk_size or 5))
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i:i + chunk_size]
        ids = [r["id"] for r in chunk]
        lines = _event_lines(chunk)
        evidence = [f"e:{x}" for x in ids]
        text, src, llm_flag = "", "heuristic", 0
        poig = 1.0                                               # v0.4a: 1..10 от LLM
        emo_label = None                                         # v0.6 (Q5)
        if lines and llm.enabled(conn):
            res = llm.generate_thought(conn, lines, drive=drive,
                                       urgency=urgency, emotion=emotion)
            n_llm += 1
            llm_info = {"ok": res.get("ok"), "latency_ms": res.get("latency_ms"),
                        "response_tokens": res.get("response_tokens"),
                        "error": res.get("error")}
            if res.get("ok") and res.get("text"):
                text, src, llm_flag = res["text"], "llm", 1
                poig = float(res.get("poignancy") or 1.0)
                emo_label = res.get("emotion")
        if not text:
            text = heuristic_thought(chunk)
        if not text:
            _mark_events(conn, ids)
            continue
        ev = ",".join(evidence)
        r = memory.record_thought(conn, text, motive=motive, poignancy=poig,
                                  evidence_ids=ev, emotion_snapshot=emo,
                                  source=src, llm=llm_flag)
        if r.get("written"):
            reflect.note_poignancy(conn, poig)
            written += 1
            # v0.6 (Q5, условие 1 ревью): эмоция применяется ТОЛЬКО из LLM
            if llm_flag == 1 and emo_label:
                emotions.append(affect.apply_emotion(
                    conn, emo_label, poig, now, source="llm"))
        else:
            r["merged_evidence"] = memory.append_evidence(
                conn, r["dup_of"], evidence)
            if r["merged_evidence"]:
                merged += 1
        _mark_events(conn, ids)
        r["source"], r["llm"] = src, llm_flag
        detail = r
    out = {"events": len(rows), "written": written, "merged": merged,
           "detail": detail, "llm_calls": n_llm}
    if emotions:
        out["emotions"] = emotions
    if llm_info is not None:
        out["llm"] = llm_info
    return out


def run_once(conn, *, now: float | None = None, dt: float | None = None,
             has_events: bool | None = None) -> dict:
    """Один оборот: тик + исполнение выбранного действия + settle по факту."""
    # v0.5.4 (ревизия z): явная проверка None — `now or time.time()` молча
    # подменяла переданное now=0.0 (эпоха) на текущее время и ломала
    # воспроизводимость прогонов с фиксированными часами
    now = time.time() if now is None else now
    dec: Decision = tick(conn, now=now, dt=dt, has_events=has_events)
    out = {"action": dec.action, "reason": dec.reason, "detail": None}
    done = False
    cost = None   # v0.3.1: фактическая цена действия (LLM-вызовы), None -> dec.cost_tokens

    aff = affect.load(conn)
    # v0.6 (Q3): на нулях dominant() = None -> в снимок честный "neutral"
    dom = aff.dominant()
    emo = json.dumps({"dominant": dom or "neutral",
                      "vad": [round(x, 2) for x in aff.vad]}, ensure_ascii=False)

    if dec.action == "note":
        p_note = load_params(conn)
        batch = int(p_note.get("note_batch", 5))
        res = _consume_events(conn, batch, dec.reason, emo, now=now,
                              drive=dec.top_drive, urgency=dec.top_urgency,
                              emotion=dom,
                              chunk_size=int(p_note.get("events_per_thought", 5)))
        out["detail"] = res
        if res.get("llm") is not None:
            out["llm"] = res["llm"]
        if res.get("memory_recall") is not None:
            out["memory_recall"] = res["memory_recall"]
        done = bool(res.get("written") or res.get("merged"))
        n_llm = int(res.get("llm_calls") or 0)
        if n_llm:
            llm_cost = int(load_params(conn).get("llm_cost_tokens", 1))
            cost = max(dec.cost_tokens, n_llm * llm_cost)

    elif dec.action == "reflect":
        insight_fn = None
        if llm.enabled(conn):
            def insight_fn(texts):          # noqa: F811
                res = llm.generate_reflection(conn, texts)
                out["llm"] = {"ok": res.get("ok"), "latency_ms": res.get("latency_ms"),
                              "response_tokens": res.get("response_tokens"),
                              "error": res.get("error")}
                return res.get("text") if res.get("ok") else None
        # v0.4a: счётчик importance_trigger сбрасывает ТОЛЬКО due-рефлексия
        # (reason due:importance_trigger); continuity-рефлексия его не трогает
        out["detail"] = reflect.reflect(conn, insight_fn=insight_fn,
                                        reset_trigger=dec.reason.startswith("due:"))
        done = out["detail"] is not None

    elif dec.action == "nudge":
        p = load_params(conn)
        terms = list(p.get("nudge_query_terms", []) or [])
        # v0.5.4 (ревизия z): query по-русски — recall лексический, латинское
        # имя драйва обнуляло relevance по русским мыслям (см. drives.DRIVE_RU)
        query = drives.drive_query(dec.top_drive, terms)
        out["detail"] = nudges.from_recall(
            conn, query=query, to_who=p.get("nudge_to_who", "owner"),
            drive=dec.top_drive, urgency=dec.top_urgency, now=now)
        done = out["detail"] is not None

    elif dec.action == "belief":
        # v0.4b: живые убеждения — LLM kind='belief' + evidence_ids + дедуп
        res = beliefs.form(conn, now=now)
        out["detail"] = res
        if res and res.get("llm") is not None:
            out["llm"] = res["llm"]
        done = bool(res and (res.get("written") or res.get("action") == "reinforced"))

    elif dec.action == "dream":
        # v0.4b: сон/консолидация — episodes + эмбеддинги (только здесь) + semantic
        res = dream.dream(conn, now=now)
        out["detail"] = res
        done = bool(res.get("episodes_made") or res.get("consolidated")
                    or res.get("phi_semantic") or res.get("nostalgia"))

    # v0.6 (Q5, условие 2 ревью): не двойной счёт — для note stub-APPRAISAL
    # в settle() НЕ применяем (эмоцию даёт LLM-строка; при выключенной LLM
    # note аффект не меняет вовсе — детерминизм soak цел). Stub остаётся для
    # silence/boredom и прочих действий.
    settle(conn, dec, done=done, now=now, cost=cost,
           appraisal=(dec.action != "note"))
    return out
