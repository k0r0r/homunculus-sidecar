"""action.py — детерминированный выбор действия тика (без LLM).

Вход: drive-вектор (urgency 0..1) + запас энергии + факт «есть ли новые события».
Выход: Decision(action, reason, top_drive, top_urgency, cost_tokens).

Инвариант проверяемости (договорено 27.12.2026): меняется состояние -> меняется
решение. Поменяй drive-вектор в БД -> choose_action() обязан вернуть другое действие.

Действия и драйв-источник (v0):
  curiosity  -> note      наблюдение/вопрос в thoughts
  coherence  -> belief    пересмотр убеждения
  connection -> nudge     намёк агенту (wants)
  rest       -> dream     сон/консолидация
  continuity -> reflect   рефлексия по ленте
  competence -> (убрано из v0: библиотеки навыков ещё нет — вернётся вместе с ней)

Параметры (порог, стоимости, разрешённые без событий действия) живут в КОНФИГЕ —
таблица meta, ключ `action_params` (JSON). В коде — только дефолты.

Ворота (сначала):
  energy_total <= 0                          -> silence(no_energy), 0 токенов
  max urgency < min_urgency                  -> silence(low_drive)
  нет событий:
      action в no_events_actions (память)    -> выполняем, reason no_events_memory:<d>
      иначе                                  -> silence(no_events)
  energy_total < cost                        -> silence(low_energy)
  иначе                                      -> action по top-драйву

ВОССТАНОВЛЕНИЕ ЭНЕРГИИ (ответ на вопрос коллега 27.12.2026):
  energy.py: Energy.tick(dt_hours) — +10/ч в резерв (макс 20), излишек в банк
  (макс 60, распад t½ = 12 ч). Тик-цикл ОБЯЗАН звать energy.tick(dt) ДО
  choose_action — без этого «energy<=0» была бы вечной комой.
  Цифры: выжиг до нуля -> 12 мин тишины на note (2 ед.), 18 мин на nudge (3),
  полный резерв за 2 ч; dream стоит 2 ед. (самое дешёвое действие).

Тик пишется в tick_log ВСЕГДА, включая silence (record_tick).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict

DEFAULT_PARAMS = {
    "min_urgency": 0.25,
    "action_by_drive": {
        "curiosity": "note",
        "coherence": "belief",
        "connection": "nudge",
        "rest": "dream",
        "continuity": "reflect",
    },
    "cost_tokens": {
        "silence": 0,
        "note": 2,
        "dream": 2,
        "nudge": 3,
        "belief": 1,   # v0.4b.1: решение Тохи — убеждение стоит 1 ед. (как мысль)
        "skill": 4,
        "reflect": 5,
    },
    # без событий среды мысль ПО ПАМЯТИ разрешена; внешний контакт (nudge) — только по событию
    # v0.2 (коллега, 27.12.2026): note убран из no-events — без событий писать мысль
    # не из чего (heuristic_thought читает только events), а гейт, пропускавший note,
    # сжигал энергию в no-op (48 ч -> 248 no-op, 0 мыслей). Мысль по памяти вернётся
    # вместе с LLM-генератором.
    "no_events_actions": ["dream", "reflect", "belief"],
    # повышённый порог для belief по памяти (коллега 27.12): иначе «пересмотр убеждений»
    # без входа = самозаглубление веры в себя (belief -> усиливает belief)
    "no_events_min_urgency": {"belief": 0.6, "note": 0.6},
    # nudge: адресат и слова запроса — в конфиге, не литералами в loop.py (коллега 27.12)
    "nudge_to_who": "owner",
    "nudge_query_terms": [],
    # v0.3 (коллега, 27.12.2026, по 6-часовому срезу живого прогона):
    # note_batch — сколько событий берёт один note (мысль = 5 событий, т.е. 2 мысли);
    # events_first — пока есть необработанные события, curiosity поднимается до
    # порога (восприятие первым): иначе note раз в ~2 ч по 5 событий = 12.5 соб/ч
    # при входе ~48 соб/ч (6 ч: processed 3.5%). Энергетический гейт остаётся.
    "note_batch": 20,
    "note_max_wait_s": 1800,
    # v0.6b (Q2, 29.12.2026): сумма poignancy очереди (user=5, tool-error=8,
    # tool-ok=1, assistant=2) — гейт «значимость набралась». 0 -> выключен
    # (поведение v0.6a: только count/max_wait).
    "note_poignancy_ready": 60,
    "events_first": True,
    # v0.3.1 (коллега, 27.12.2026): цена LLM-мысли в единицах энергии. Стоимость
    # note при включённой LLM = max(cost_tokens, число_LLM_вызовов * llm_cost_tokens):
    # 4 мысли (batch 20) = 4 ед. -> реген 10/ч даёт 2.5 note/ч * 20 = 50 соб/ч
    # (вход ~48/ч). При выключенной LLM цена прежняя — cost_tokens.note (2).
    "llm_cost_tokens": 1,
    # v0.3.2 (решение Тохи 27.12.2026): событий на одну мысль. При LLM и входе
    # ~62 соб/ч (если фильтр tool не срежет) 8 даёт 80 соб/ч при регене 10 ед/ч.
    "events_per_thought": 5,
}

MIN_URGENCY = DEFAULT_PARAMS["min_urgency"]
ACTION_BY_DRIVE = dict(DEFAULT_PARAMS["action_by_drive"])
COST_TOKENS = dict(DEFAULT_PARAMS["cost_tokens"])
NO_EVENTS_ACTIONS = tuple(DEFAULT_PARAMS["no_events_actions"])


@dataclass
class Decision:
    action: str
    reason: str
    top_drive: str | None
    top_urgency: float
    cost_tokens: int
    # v0.5.4 (ревизия z, 28.12.2026): драйвы, чей urgency поднят бустом
    # events_first (в т.ч. обнулённый кулдауном curiosity). В журнале видно,
    # что выбор сделан «восприятием первым», а не естественным накоплением;
    # аффект-модуляция на буст не действует (см. tick.py).
    boosted: tuple = ()


def load_params(conn=None) -> dict:
    """Параметры из meta.action_params (JSON) с fallback на дефолты."""
    if conn is None:
        return dict(DEFAULT_PARAMS)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='action_params'").fetchone()
    except Exception:
        return dict(DEFAULT_PARAMS)
    if not row:
        return dict(DEFAULT_PARAMS)
    try:
        user = json.loads(row["value"])
    except Exception:
        return dict(DEFAULT_PARAMS)
    params = dict(DEFAULT_PARAMS)
    params.update(user or {})
    return params


def choose_action(drive_urgencies: dict, energy_total: float,
                  has_events: bool, params: dict | None = None,
                  *, boosted: tuple = ()) -> Decision:
    """Чистая функция выбора действия. Без БД, без LLM, без времени.

    boosted — кортеж имён драйвов, чей urgency уже поднят снаружи (v0.5.4:
    events_first в tick.py поднимает curiosity ДО минимального порога, но
    только не находящийся на кулдауне; сюда же попадают иные бусты). Для
    бустнутых драйвов порог min_urgency не проверяется повторно.
    """
    p = params or DEFAULT_PARAMS
    min_urgency = float(p.get("min_urgency", MIN_URGENCY))
    by_drive = p.get("action_by_drive", ACTION_BY_DRIVE)
    costs = p.get("cost_tokens", COST_TOKENS)
    no_ev_ok = set(p.get("no_events_actions", NO_EVENTS_ACTIONS))

    ranked = sorted(drive_urgencies.items(), key=lambda kv: kv[1], reverse=True) \
        if drive_urgencies else []
    # v0.2: драйв без действия (competence — библиотеки навыков ещё нет) не участвует
    # в выборе: иначе он копится до 1.0, всегда наверху и глушит всё через
    # silence(no_action_for:competence) — soak 48 ч дал 2374 таких тика.
    ranked = [(d, u) for d, u in ranked if by_drive.get(d)]
    boosted = tuple(d for d in boosted if by_drive.get(d))
    # v0.5.4 (ревизия z): внутренний буст curiosity при has_events УДАЛЁН.
    # «Восприятие первым» — обязанность вызывающего (tick.py): он знает время и
    # кулдаун и передаёт уже поднятый urgency + boosted сюда. Чистая функция
    # больше не притворяется, что urgency 0.10 «достаточно» (старый behaviour
    # отменял кулдаун: satisfy() разряжал curiosity, а буст тут же поднимал его
    # до порга — при постоянном потоке событий note глодил rest/continuity).
    if not has_events:
        # без событий рассматриваем ТОЛЬКО драйвы, чьё действие разрешено по памяти:
        # иначе «залипший» curiosity с запрещённым note глушил бы rest/continuity/belief
        ranked = [(d, u) for d, u in ranked if by_drive.get(d) in no_ev_ok]
    top_drive, top_urgency = ranked[0] if ranked else (None, 0.0)
    tu = round(top_urgency, 4)

    if energy_total <= 0.0:
        return Decision("silence", "no_energy", top_drive, tu, 0, boosted)

    if top_drive is None or (top_urgency < min_urgency and top_drive not in boosted):
        if not has_events and drive_urgencies and not ranked:
            return Decision("silence", "no_events", None, 0.0, 0, boosted)
        return Decision("silence", "low_drive", top_drive, tu, 0, boosted)

    action = by_drive.get(top_drive)
    if action is None:
        return Decision("silence", f"no_action_for:{top_drive}", top_drive, tu, 0)

    cost = int(costs.get(action, 0))

    if not has_events:
        if action in no_ev_ok:
            need = float(p.get("no_events_min_urgency", {}).get(action, min_urgency))
            if top_urgency < need:
                return Decision("silence", f"no_events_low_urgency:{top_drive}",
                                top_drive, tu, 0, boosted)
            if energy_total < cost:
                return Decision("silence", "low_energy", top_drive, tu, 0, boosted)
            return Decision(action, f"no_events_memory:{top_drive}", top_drive,
                            tu, cost, boosted)
        return Decision("silence", "no_events", top_drive, tu, 0, boosted)

    if energy_total < cost:
        return Decision("silence", "low_energy", top_drive, tu, 0, boosted)
    return Decision(action, f"drive:{top_drive}", top_drive, tu, cost, boosted)


def read_latest_drives(conn) -> dict:
    """Последняя запись urgency по каждому драйву из таблицы drives."""
    rows = conn.execute(
        "SELECT d.name, d.urgency FROM drives d JOIN ("
        "  SELECT name, MAX(id) AS mid FROM drives GROUP BY name"
        ") m ON d.id = m.mid"
    ).fetchall()
    return {r["name"]: float(r["urgency"]) for r in rows}


def decide_from_db(conn, energy_total: float, has_events: bool) -> Decision:
    return choose_action(read_latest_drives(conn), energy_total, has_events,
                         load_params(conn))


def record_tick(conn, tick_id: str, decision: Decision, *, dt=None,
                ts: float | None = None) -> None:
    """Пишет tick_log ВСЕГДА — и для silence тоже. what = JSON решения."""
    ts = time.time() if ts is None else ts
    what = json.dumps(asdict(decision), ensure_ascii=False, sort_keys=True)
    conn.execute(
        "INSERT OR IGNORE INTO tick_log(tick_id, ts, dt, what, cost_tokens) VALUES(?,?,?,?,?)",
        (tick_id, ts, dt, what, decision.cost_tokens),
    )
    conn.commit()
