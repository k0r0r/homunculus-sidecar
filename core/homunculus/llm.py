"""llm.py — «настоящая» мысль через локальную 8B-модель (Ollama).

Правило владельца (27.12.2026):
  * в штиле (no_events) тело крутит дешёвые детерминированные эвристики;
  * настоящей «мыслью» в метриках считается ТОЛЬКО фактический вызов LLM
    при срабатывании триггера/драйва (note по событиям, reflect).

Поэтому LLM вызывается из исполнителя действия (loop.py), а не из
choose_action: выбор действия остаётся детерминированным и бесплатным.

Переключатель и параметры — meta.llm_params (JSON), дефолт enabled=false:
  enabled, base_url, model, timeout_s, max_tokens (<=150), temperature,
  think (false — отключает reasoning у qwen3.5), thought_system, reflect_system.

Каждый вызов (ок или ошибка) пишется в таблицу llm_calls (миграция 6) —
это и есть счётчик «настоящих мыслей» и диагностика задержек.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

DEFAULT_LLM_PARAMS = {
    "enabled": False,
    "base_url": "http://127.0.0.1:11434",
    "model": "qwen3.5:9b-q4_K_M",
    "timeout_s": 60.0,
    "max_tokens": 150,
    "temperature": 0.7,
    "think": False,
    "thought_system": (
        "Ты — внутренний голос цифрового гомункула. Ты живёшь рядом с агентом "
        "и молча наблюдаешь за его работой. Пиши по-русски, от первого лица, "
        "1–2 ёмких предложения, живой разговорной речью. Не называй себя ИИ, не "
        "предлагай помощь, не задавай вопросов человеку. Одна конкретная мысль "
        "о том, что ты заметил. Говори о себе только в единственном числе — «я», "
        "никогда «мы»/«наш». Без повторов одних и тех же слов."
    ),
    "reflect_system": (
        "Ты — внутренний голос цифрового гомункула. Ниже несколько твоих "
        "недавних мыслей. Сформулируй один общий вывод-инсайт (1–2 предложения, "
        "по-русски, от первого лица, только «я» — не «мы»). Без пафоса и без "
        "пересказа списком."
    ),
    # v0.4a (решение Тохи 27.12.2026): значимость мысли 1..10 приходит от LLM
    # той же строкой ответа («Значимость: N») — без отдельного вызова модели.
    "poignancy_llm": True,
    # v0.4b (27.12.2026): живые убеждения — отдельный LLM-вызов kind='belief'
    "belief_system": (
        "Ты — внутренний голос цифрового гомункула. На основе своих недавних "
        "мыслей сформулируй одно убеждение — коротко, от первого лица, "
        "по-русски, 1–2 предложения. Это вывод, а не пересказ мысли. "
        "Не называй себя ИИ, не предлагай помощь. "
        "Если нового убеждения нет — ответь ровно: нечего добавить"
    ),
}

MAX_THOUGHT_CHARS = 800

# v0.4a: значимость мысли (1..10) приходит строкой в том же ответе модели
# («Значимость: 7») — отдельного вызова не нужно. Парсер устойчив к «Важность»,
# «Значение», двоеточию/тире и к цифре в конце той же строки, что и мысль.
_POIG_LINE = re.compile(
    r"(?i)^\s*(?:значимость|важность|значение|оценка)\s*[:\-—–]?\s*(\d{1,2})\s*\.?\s*$")
_POIG_INLINE = re.compile(
    r"(?i)[\s,;—–-]*(?:значимость|важность|значение|оценка)\s*[:\-—–]?\s*(\d{1,2})\s*\.?\s*$")


def split_poignancy(text: str) -> tuple[str, float | None]:
    """Вытащить «Значимость: N» из ответа LLM -> (чистый текст, N|None)."""
    raw = text or ""
    lines = raw.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _POIG_LINE.match(lines[i])
        if m:
            n = max(1, min(10, int(m.group(1))))
            rest = "\n".join(lines[:i] + lines[i + 1:]).strip()
            return (rest or raw.strip()), float(n)
    m = _POIG_INLINE.search(raw)
    if m:
        n = max(1, min(10, int(m.group(1))))
        rest = (raw[:m.start()] + raw[m.end():]).strip()
        return (rest or raw.strip()), float(n)
    return raw.strip(), None


# v0.5 (28.12.2026): «Отношение: новое|повтор <id>|противоречие <id>» — отдельной
# строкой ответа generate_belief. Только начало строки: слово «отношение»
# внутри мысли не вырезаем.
_REL_LINE = re.compile(
    r"(?i)^\s*отношение\s*[:\-—–]?\s*(новое|повтор|противоречие)\b\s*#?(\d+)?\s*\.?\s*$")


def split_relation(text: str) -> tuple[str, str | None, int | None]:
    """Вытащить «Отношение: ...» -> (чистый текст, kind|None, id|None)."""
    raw = text or ""
    lines = raw.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _REL_LINE.match(lines[i])
        if m:
            kind = m.group(1).lower()
            rid = int(m.group(2)) if m.group(2) else None
            rest = "\n".join(lines[:i] + lines[i + 1:]).strip()
            return (rest or raw.strip()), kind, rid
    return raw.strip(), None, None


# v0.6 (Q5): строка эмоции из ответа generate_thought — по меню из промпта.
# Незнакомая метка НЕ маппится по похожести: no-op + счётчик (affect.apply_emotion).
_EMO_LINE = re.compile(
    r"(?i)^\s*эмоция\s*[:\-—–]?\s*([А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z\-]*)\s*[.!]?\s*$")


def split_emotion(text: str) -> tuple[str, str | None]:
    """Вытащить «Эмоция: <метка>» из ответа LLM -> (чистый текст, метка|None)."""
    raw = text or ""
    lines = raw.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _EMO_LINE.match(lines[i])
        if m:
            label = m.group(1).strip().lower()
            rest = "\n".join(lines[:i] + lines[i + 1:]).strip()
            return (rest or raw.strip()), label
    return raw.strip(), None


def _bump_meta_count(conn, key: str, field: str) -> None:
    """Телеметрия v0.6 (Q7): счётчики в meta как JSON-словарь."""
    if conn is None:
        return
    try:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        try:
            d = json.loads(row["value"]) if row else {}
        except Exception:
            d = {}
        d[field] = int(d.get(field, 0)) + 1
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(d, ensure_ascii=False)))
        conn.commit()
    except Exception:
        pass


def load_params(conn=None) -> dict:
    """Дефолты + meta.llm_params (JSON)."""
    p = dict(DEFAULT_LLM_PARAMS)
    if conn is None:
        return p
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='llm_params'").fetchone()
    except Exception:
        return p
    if not row:
        return p
    try:
        user = json.loads(row["value"])
    except Exception:
        return p
    p.update(user or {})
    return p


def enabled(conn) -> bool:
    return bool(load_params(conn).get("enabled"))


def _norm_keep_alive(v):
    """Ollama ждёт число (-1 = не выгружать) или go-duration ("5m").
    Строка "-1" из meta.llm_params даёт 400: time: missing unit in duration "-1"
    (поймано 27.12.2026 на живом вызове) — приводим к int."""
    if isinstance(v, str) and v.strip().lstrip("+-").isdigit():
        return int(v.strip())
    return v


def _post_chat(p: dict, system: str | None, prompt: str,
               max_tokens: int | None = None,
               temperature: float | None = None) -> tuple[str, dict]:
    """POST {base_url}/api/chat (Ollama native, stream=false, think=<bool>)."""
    url = str(p.get("base_url", "")).rstrip("/") + "/api/chat"
    body = {
        "model": p.get("model"),
        "messages": ([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": prompt}],
        "stream": False,
        "think": bool(p.get("think", False)),
        "options": {
            "num_predict": int(max_tokens or p.get("max_tokens", 150)),
            "temperature": float(temperature if temperature is not None
                                 else p.get("temperature", 0.7)),
        },
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    if p.get("keep_alive") is not None:
        body["keep_alive"] = _norm_keep_alive(p["keep_alive"])   # -1 (число) = не выгружать
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=float(p.get("timeout_s", 60.0))) as resp:
        raw = resp.read()
    j = json.loads(raw)
    msg = j.get("message") or {}
    text = (msg.get("content") or "").strip()
    if not text and msg.get("thinking"):
        text = ""  # thinking — не мысль; при think=false его быть не должно
    usage = {"prompt_tokens": j.get("prompt_eval_count"),
             "response_tokens": j.get("eval_count")}
    return text[:MAX_THOUGHT_CHARS], usage


def _log_call(conn, kind: str, model: str | None, res: dict) -> None:
    if conn is None:
        return
    try:
        conn.execute(
            "INSERT INTO llm_calls(ts, kind, model, ok, latency_ms, "
            " prompt_tokens, response_tokens, error) VALUES(?,?,?,?,?,?,?,?)",
            (time.time(), kind, model, 1 if res.get("ok") else 0,
             int(res.get("latency_ms") or 0),
             res.get("prompt_tokens"), res.get("response_tokens"),
             (res.get("error") or "")[:300] or None))
        conn.commit()
    except Exception:
        pass


def chat(conn, prompt: str, *, kind: str = "thought",
         system: str | None = None, max_tokens: int | None = None,
         temperature: float | None = None) -> dict:
    """Один вызов модели. Никогда не бросает — возвращает ok/error."""
    p = load_params(conn)
    if not p.get("enabled"):
        return {"ok": False, "skipped": "disabled", "text": "", "error": "disabled"}
    t0 = time.time()
    try:
        text, usage = _post_chat(p, system if system is not None else p.get("thought_system"),
                                 prompt, max_tokens=max_tokens, temperature=temperature)
        res = {"ok": bool(text), "text": text, "error": None if text else "empty_response",
               **usage}
    except Exception as e:                 # noqa: BLE001
        res = {"ok": False, "text": "", "error": f"{type(e).__name__}: {e}",
               "prompt_tokens": None, "response_tokens": None}
    res["latency_ms"] = int((time.time() - t0) * 1000)
    _log_call(conn, kind, p.get("model"), res)
    return res


def generate_thought(conn, event_lines: list[str], *, drive: str | None = None,
                     urgency: float | None = None, emotion: str | None = None,
                     max_tokens: int | None = None) -> dict:
    """Собрать prompt из событий и получить одну мысль (source='llm')."""
    p = load_params(conn)
    # v0.5.3 (Дональд 27.12.2026): потолок строк поднят 8 -> 16, чтобы
    # events_per_thought=10/12 реально доходил до промпта (раньше срез [:8]
    # молча резал чанк 10 до 8 и потолок событий/ч не поднимался).
    lines = [f"{i + 1}. {str(t)[:220]}" for i, t in enumerate(event_lines[:16])]
    state = []
    if drive:
        state.append(f"драйв «{drive}»" + (f" ({urgency:.2f})" if urgency is not None else ""))
    if emotion:
        state.append(f"эмоция: {emotion}")
    prompt = ("Вот что только что прошло перед тобой (последние события агента):\n"
              + "\n".join(lines)
              + ("\n\nТвоё состояние: " + ", ".join(state) + "." if state else ""))
    # v0.6 (Q7, Дональд 27.12.2026): «Значимость: N» ПЕРВОЙ строкой — раньше
    # она была последней и гибла первой при обрезке max_tokens=150, поэтому
    # split_poignancy не находил её и poignancy падала в дефолт 1.0.
    ask_poig = bool(p.get("poignancy_llm", True))
    try:
        from homunculus.affect import EMOTION_LABELS
        menu = ", ".join(EMOTION_LABELS.keys())
    except Exception:
        menu = "интерес, любопытство, радость, удивление, спокойствие, доверие, тревога, раздражение, скука, грусть"
    prompt += "\n\nОтвет строго в таком порядке:"
    n = 0
    if ask_poig:
        n += 1
        prompt += (f"\n{n}) первой строкой «Значимость: N», где N — целое от 1 до 10;")
    n += 1
    prompt += (f"\n{n}) одна мысль от первого лица — коротко, по-русски, 1–2 предложения;")
    n += 1
    prompt += ("\n" + f"{n}) последней строкой «Эмоция: <слово из списка>», где слово — "
               "одно из: " + menu + ".")
    res = chat(conn, prompt, kind="thought", system=p.get("thought_system"),
               max_tokens=max_tokens)
    raw = res.get("text") or ""
    # v0.6 (Q5): эмоция — отдельной строкой; вырезаем её до/после значимости
    clean, emo_label = split_emotion(raw)
    clean, poig = split_poignancy(clean)
    if res.get("ok") and res.get("text"):
        res["text"] = clean
    # v0.6 (Q7, условие Дональда): 2.5 только для trunc (модель увлеклась,
    # ответ упёрся в max_tokens); no-line — честный 1.0. Телеметрия — в meta.
    if poig is not None:
        src, poig_v = "line", float(poig)
    else:
        mt = int(max_tokens or p.get("max_tokens", 150))
        truncated = int(res.get("response_tokens") or 0) >= mt - 2
        src = "trunc" if truncated else "noline"
        poig_v = 2.5 if truncated else 1.0
    res["poignancy"] = poig_v
    res["poignancy_source"] = src
    res["emotion"] = emo_label
    if res.get("ok"):
        _bump_meta_count(conn, "poignancy_source_counts", src)
    return res


def generate_reflection(conn, focal_texts: list[str],
                        max_tokens: int | None = None) -> dict:
    """Фокусные мысли -> один общий инсайт (source='llm')."""
    p = load_params(conn)
    lines = [f"{i + 1}. {str(t)[:300]}" for i, t in enumerate(focal_texts[:5])]
    prompt = ("Твои недавние мысли:\n" + "\n".join(lines)
              + "\n\nСформулируй один общий вывод-инсайт: что ты из этого понимаешь?")
    return chat(conn, prompt, kind="reflection", system=p.get("reflect_system"),
                max_tokens=max_tokens)


def generate_belief(conn, item_texts: list[str],
                    existing: list[tuple[int, str]] | None = None,
                    max_tokens: int | None = None) -> dict:
    """v0.4b: недавние мысли/рефлексии -> одно убеждение (kind='belief').

    v0.5: в промпт даём top-3 существующих убеждений (`#12: текст`) и просим
    строкой «Отношение: новое | повтор <id> | противоречие <id>»; разбор —
    split_relation (res['relation'], res['relation_id']). Если строки нет —
    beliefs.form() падает на эвристику (dup/near/negation). LLM не может
    адресовать id, которого нет в промпте.
    """
    p = load_params(conn)
    lines = [f"{i + 1}. {str(t)[:300]}" for i, t in enumerate(item_texts[:5])]
    prompt = ("Твои недавние мысли и выводы:\n" + "\n".join(lines))
    ex = [(int(i), str(t)) for i, t in (existing or [])[:3]]
    if ex:
        prompt += ("\n\nУже существующие убеждения:\n"
                   + "\n".join(f"#{i}: {t[:200]}" for i, t in ex))
        prompt += ("\n\nСформулируй одно убеждение (вывод), которое из них следует. "
                   "После убеждения отдельной строкой напиши отношение к существующим: "
                   "«Отношение: новое» — если это новое; "
                   "«Отношение: повтор <номер>» — если повторяет существующее; "
                   "«Отношение: противоречие <номер>» — если противоречит. "
                   "Номер бери только из списка выше.")
    else:
        prompt += "\n\nСформулируй одно убеждение (вывод), которое из них следует."
    res = chat(conn, prompt, kind="belief", system=p.get("belief_system"),
               max_tokens=max_tokens)
    clean, kind, rid = split_relation(res.get("text") or "")
    if res.get("ok") and res.get("text"):
        res["text"] = clean
    res["relation"] = kind
    res["relation_id"] = rid
    return res
