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

from homunculus import affect, beliefs, dream, drives, llm, memory, nudges, reflect, wants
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
            # v0.6 (Q5, условие 1 Дональда): эмоция применяется ТОЛЬКО из LLM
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


def _grounding_auto(conn) -> bool:
    """v0.7 grounding hook (Дональд): автопробуждение включается флагом
    meta['grounding_params']['auto'] = true. Без флага поведение v0.6b/v0.7
    не меняется ни на один тик (все старые тесты зелёные без правок)."""
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key='grounding_params'").fetchone()
        if not row or not row["value"]:
            return False
        return bool((json.loads(row["value"]) or {}).get("auto"))
    except Exception:
        return False


_GROUNDING_BOOTED: set = set()          # ключи БД, где BOOT уже случился
_GROUNDING_INERTIA_KEY = "grounding.inertia"


def _grounding_boot_key(conn) -> str:
    """BOOT-пробуждение — один раз на БД, а не на процесс: в одном процессе
    может быть несколько соединений/баз (bench, тесты). Ключ — путь main-БД."""
    try:
        for row in conn.execute("PRAGMA database_list"):
            if row[1] == "main" and row[2]:
                return str(row[2])
    except Exception:
        pass
    return f"id:{id(conn)}"


class _WallPinnedClock:
    """wall_ns = now (переданный loop'ом), mono/boot — реальные системные.

    Нужен, чтобы слепок grounding не разъезжался с now: loop передаёт свой
    now (в тестах/прогонах — фиксированный), а SystemClock дал бы wall_ns
    реального времени -> ложный clock_resync и отрицательный gap.
    """

    def __init__(self, wall_ns: int):
        from homunculus.grounding.providers import SystemClock
        self._base = SystemClock()
        self._wall = int(wall_ns)

    def wall_ns(self) -> int:
        return self._wall

    def mono_ns(self) -> int:
        return self._base.mono_ns()

    def boot_ns(self) -> int:
        return self._base.boot_ns()

    def unbiased_ns(self):
        return self._base.unbiased_ns()


def _grounding_inertia(conn) -> dict | None:
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key=?", (_GROUNDING_INERTIA_KEY,)).fetchone()
        if row and row["value"]:
            return json.loads(row["value"])
    except Exception:
        pass
    return None


def _grounding_wake(conn, now: float, *, reason: str = "boot") -> dict:
    """BOOT/DREAM_EXIT: вызвать orchestrator.wake (G0→G3) и запомнить инерцию.

    Сбой grounding не валит тик — возвращаем {"error": ...}.
    """
    try:
        from homunculus.grounding import orchestrator as _gorch
        res = _gorch.wake(conn, clock=_WallPinnedClock(int(float(now) * 1e9)),
                          now=now, load_identity=False)
        rep = res.report
        ticks = int(getattr(rep, "inertia_ticks", 0) or 0)
        if ticks > 0:
            st = json.dumps({"ticks": ticks, "since": 0})
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (_GROUNDING_INERTIA_KEY, st))
        else:
            conn.execute("DELETE FROM meta WHERE key=?", (_GROUNDING_INERTIA_KEY,))
        conn.commit()
        return {"reason": reason, "scenario": rep.scenario,
                "surprise": rep.surprise, "gap_s": rep.gap_s,
                "inertia_ticks": ticks, "identity_mode": rep.identity_mode}
    except Exception as ge:                          # noqa: BLE001
        return {"reason": reason, "error": f"{type(ge).__name__}: {ge}"}


def _grounding_tick(conn) -> None:
    """Сдвинуть ticks_since в meta (рампа доверия / блок beliefs)."""
    st = _grounding_inertia(conn)
    if not st:
        return
    try:
        st["since"] = int(st.get("since", 0)) + 1
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (_GROUNDING_INERTIA_KEY, json.dumps(st)))
        conn.commit()
    except Exception:
        pass


def _grounding_beliefs_blocked(conn) -> bool:
    """Инерция сна: новые убеждения временно не создаются (ТЗ §3.3)."""
    st = _grounding_inertia(conn)
    if not st:
        return False
    try:
        from homunculus.grounding import core as _gcore
        return bool(_gcore.beliefs_blocked(int(st.get("ticks", 0)),
                                           int(st.get("since", 0))))
    except Exception:
        return False


def run_once(conn, *, now: float | None = None, dt: float | None = None,
             has_events: bool | None = None) -> dict:
    """Один оборот: тик + исполнение выбранного действия + settle по факту."""
    # v0.5.4 (ревизия z): явная проверка None — `now or time.time()` молча
    # подменяла переданное now=0.0 (эпоха) на текущее время и ломала
    # воспроизводимость прогонов с фиксированными часами
    now = time.time() if now is None else now
    # v0.7 grounding hook: BOOT-пробуждение один раз на процесс, дальше — тик инерции
    g_auto = _grounding_auto(conn)
    g_boot = None
    if g_auto:
        bkey = _grounding_boot_key(conn)
        if bkey not in _GROUNDING_BOOTED:
            _GROUNDING_BOOTED.add(bkey)
            g_boot = _grounding_wake(conn, now, reason="boot")
        else:
            _grounding_tick(conn)
    # v0.6b (Q4): пассивное закрытие wants (раз в 15 мин; 0-контактно, без доставки)
    wrec = wants.reconcile(conn, now=now)
    dec: Decision = tick(conn, now=now, dt=dt, has_events=has_events)
    out = {"action": dec.action, "reason": dec.reason, "detail": None}
    if g_boot:
        out["grounding_boot"] = g_boot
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
        nid = nudges.from_recall(
            conn, query=query, to_who=p.get("nudge_to_who", "owner"),
            drive=dec.top_drive, urgency=dec.top_urgency, now=now)
        out["detail"] = nid
        done = nid is not None
        # v0.6b (Q4): nudge-черновик рождает want (открытую петлю) — 1 nudge -> 1
        # want, strength=urgency; дубль по тексту гасит add_want сам.
        if nid is not None:
            nrow = conn.execute("SELECT what FROM nudges WHERE id=?", (nid,)).fetchone()
            if nrow is not None and 0 < len(str(nrow["what"]).split()):
                wants.add_want(conn, nrow["what"],
                               strength=float(dec.top_urgency or 0.5),
                               source=f"nudge:{nid}")

    elif dec.action == "belief":
        # v0.4b: живые убеждения — LLM kind='belief' + evidence_ids + дедуп
        # v0.7 grounding hook: инерция сна блокирует новые убеждения (ТЗ §3.3)
        if g_auto and _grounding_beliefs_blocked(conn):
            out["belief_blocked"] = "inertia"
        else:
            res = beliefs.form(conn, now=now)
            out["detail"] = res
            if res and res.get("llm") is not None:
                out["llm"] = res["llm"]
            done = bool(res and (res.get("written") or res.get("action") == "reinforced"))

    elif dec.action == "dream":
        # v0.7 grounding (Алина): pre_sleep_snapshot на входе в dream — якорь
        # для DREAM_EXIT (G0 при пробуждении сравнит тело с этим слепком).
        # Сбой grounding не имеет права сорвать сон.
        try:
            from homunculus.grounding import persist as _gpersist
            from homunculus.grounding.providers import collect_snapshot
            _clk = _WallPinnedClock(int(float(now) * 1e9))
            _snap = collect_snapshot(conn, clock=_clk)
            out["pre_sleep"] = _gpersist.write_pre_sleep_snapshot(
                conn, now=now, snapshot=_snap)
        except Exception as _ge:                     # noqa: BLE001
            out["grounding_error"] = f"{type(_ge).__name__}: {_ge}"
        # v0.4b: сон/консолидация — episodes + эмбеддинги (только здесь) + semantic
        res = dream.dream(conn, now=now)
        out["detail"] = res
        done = bool(res.get("episodes_made") or res.get("consolidated")
                    or res.get("phi_semantic") or res.get("nostalgia"))
        # v0.7 grounding hook: DREAM_EXIT — сравнить тело с pre_sleep-слепком
        if g_auto:
            out["grounding_dream_exit"] = _grounding_wake(conn, now, reason="dream_exit")

    # v0.6 (Q5, условие 2 Дональда): не двойной счёт — для note stub-APPRAISAL
    # в settle() НЕ применяем (эмоцию даёт LLM-строка; при выключенной LLM
    # note аффект не меняет вовсе — детерминизм soak цел). Stub остаётся для
    # silence/boredom и прочих действий.
    settle(conn, dec, done=done, now=now, cost=cost,
           appraisal=(dec.action != "note"))
    if not wrec.get("skipped") and (wrec.get("done") or wrec.get("expired")):
        out["wants_reconcile"] = wrec
    return out
