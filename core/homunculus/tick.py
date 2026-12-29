"""tick.py — тик-цикл гомункула: регенерация -> драйвы/аффект -> выбор действия -> лог.

ИНВАРИАНТ (коллега, 27.12.2026): energy.tick(dt) — ПЕРВЫЙ шаг тика, внутри кода.
Докстринг не исполняется: обход невозможен, потому что энергия восстанавливается
именно здесь, до choose_action. Тест test_tick_regenerates_energy ловит «обход».

v0.2 (коллега, 27.12.2026) — после soak-теста 48 ч (см. soak_48h.py):
  * энергия НЕ списывается в tick(): списание — по факту в settle() (P0-2);
  * драйв, получивший ход, разряжается и уходит на кулдаун в settle() (P0-1);
  * affect подключён: decay в тике, appraisal в settle(), модуляция urgency в выборе;
  * состояние (drives/energy/affect) пишется только при изменении (P1-5).
"""
from __future__ import annotations

import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from homunculus import affect as aff_mod  # noqa: E402
from homunculus import action as act  # noqa: E402
from homunculus import llm as llm_mod  # noqa: E402
from homunculus import reflect as reflect_mod  # noqa: E402
from homunculus.action import Decision, choose_action, load_params, record_tick  # noqa: E402
from homunculus.drives import DriveSet, DRIVE_NAMES, DEFAULTS  # noqa: E402
from homunculus.energy import Energy  # noqa: E402

DEFAULT_TICK_INTERVAL_S = 60.0
BOREDOM_EVERY_S = 600.0  # скука капает не чаще раза в 10 мин тишины (не каждый тик)
STATE_SAVE_EVERY_S = 900.0  # снимок drives/energy: при действии или раз в 15 мин тишины


def load_energy(conn) -> Energy:
    row = conn.execute(
        "SELECT reserve, bank FROM energy ORDER BY id DESC LIMIT 1").fetchone()
    if row:
        return Energy(reserve=float(row["reserve"]), bank=float(row["bank"]))
    return Energy()


def save_energy(conn, e: Energy, ts: float) -> None:
    conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                 (ts, e.reserve, e.bank))


def load_drives(conn) -> DriveSet:
    """Собирает DriveSet из последних строк drives (по имени)."""
    ds = DriveSet.default()
    rows = conn.execute(
        "SELECT d.name, d.value, d.cooldown_until FROM drives d JOIN ("
        "  SELECT name, MAX(id) AS mid FROM drives GROUP BY name"
        ") m ON d.id = m.mid").fetchall()
    for r in rows:
        n = r["name"]
        if n in ds.drives:
            ds.drives[n].value = float(r["value"])
            ds.drives[n].cooldown_until = float(r["cooldown_until"] or 0.0)
    return ds


def save_drives(conn, ds: DriveSet, ts: float, now: float) -> None:
    conn.executemany(
        "INSERT INTO drives(ts, name, value, urgency, cooldown_until) VALUES(?,?,?,?,?)",
        ds.to_rows(ts, now))


def has_new_events(conn) -> bool:
    row = conn.execute("SELECT 1 FROM events WHERE processed=0 LIMIT 1").fetchone()
    return row is not None


def events_ready(conn, params: dict, now: float) -> bool:
    """Пора ли делать note (v0.3 + v0.6b Q2): пачка note_batch набрана ЛИБО
    сумма значимости очереди >= note_poignancy_ready (default 60) ЛИБО
    старейшее необработанное событие ждёт дольше note_max_wait_s.

    note_poignancy_ready = 0 (или ключа нет в meta) -> sum-гейт выключен,
    ворота ровно как в v0.6a (count + max_wait). NULL в poignancy (легаси)
    даёт SUM=NULL -> срабатывает только счётный гейт.
    """
    row = conn.execute(
        "SELECT count(*) AS n, MIN(ts) AS oldest, SUM(poignancy) AS s "
        "FROM events WHERE processed=0"
    ).fetchone()
    n = int(row["n"] or 0)
    if n <= 0:
        return False
    if n >= int(params.get("note_batch", 10)):
        return True
    ready = float(params.get("note_poignancy_ready", 0) or 0)
    if ready > 0:
        s = row["s"]
        if s is not None and float(s) >= ready:
            return True
    oldest_raw = row["oldest"]
    oldest = float(oldest_raw) if oldest_raw is not None else now
    return (now - oldest) >= float(params.get("note_max_wait_s", 1800))


def _has_rows(conn, table: str) -> bool:
    return conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None


def save_state(conn, ds: DriveSet, energy: Energy, aff, now: float, *,
               ds_prev=None, e_prev=None, aff_prev=None) -> bool:
    """Пишет снимок состояния ТОЛЬКО если оно изменилось (v0.2)."""
    changed = False
    if ds_prev is None or not _has_rows(conn, "drives") or ds.snapshot_key() != ds_prev:
        save_drives(conn, ds, now, now)
        changed = True
    if e_prev is None or not _has_rows(conn, "energy") or energy.key() != e_prev:
        save_energy(conn, energy, now)
        changed = True
    if aff_prev is None or not _has_rows(conn, "affect") or aff.snapshot_key() != aff_prev:
        aff_mod.save(conn, aff, now)
        changed = True
    return changed


def tick(conn, *, now: float | None = None, dt: float | None = None,
         tick_id: str | None = None, has_events: bool | None = None) -> Decision:
    """Один тик: energy.tick(dt) -> drives/affect -> choose_action -> запись.

    dt — часы. Если None: (now - meta.last_tick_ts)/3600, не меньше
    интервала по умолчанию.
    """
    now = time.time() if now is None else now
    iv = float(act.load_params(conn).get("tick_interval_s",
                                        DEFAULT_TICK_INTERVAL_S)) or DEFAULT_TICK_INTERVAL_S
    if dt is None:
        last = conn.execute(
            "SELECT value FROM meta WHERE key='last_tick_ts'").fetchone()
        if last is None:
            dt = iv / 3600.0
        else:
            dt = max(0.0, (now - float(last["value"])) / 3600.0)
    tick_id = tick_id or f"tick-{int(now * 1000)}"

    # 1) энергия регенерирует ДО выбора действия (инвариант)
    energy = load_energy(conn)
    e_prev = energy.key()
    energy.tick(dt)

    # 2) драйвы накапливаются/спадают по времени, аффект затухает
    ds = load_drives(conn)
    ds_prev = ds.snapshot_key()
    ds.tick(dt, now)
    aff = aff_mod.load(conn)
    aff_prev = aff.snapshot_key()
    aff.decay(dt)

    # 3) есть ли готовые события: пачка note_batch набрана ИЛИ самый старый ждёт
    #    дольше note_max_wait_s (v0.3: иначе note раз в ~2 ч по 5 событий и
    #    очередь растёт при входе ~48 соб/ч)
    params = load_params(conn)
    he = events_ready(conn, params, now) if has_events is None else has_events

    # 4) выбор действия: urgency драйвов с поправкой на эмоцию
    urgencies = {n: d.urgency(now) for n, d in ds.drives.items()}
    # v0.5.4 (ревизия z, 28.12.2026): events_first — восприятие первым, НО
    # буст получает только curiosity ВНЕ кулдауна. Раньше буст применялся
    # внутри choose_action к уже обнулённому кулдауном urgency (Drive.urgency
    # в кулдауне = 0.0) и де-факто отменял его: при постоянном потоке событий
    # гомункул думал только note, rest/continuity голодали. Буст применяется
    # ДО аффект-модуляции: эмоция — поправка к естественному драйву, не к форсу.
    boosted: tuple = ()
    if he and params.get("events_first", True) \
            and "curiosity" in ds.drives \
            and now >= float(ds.drives["curiosity"].cooldown_until or 0.0) \
            and params.get("action_by_drive", {}).get("curiosity") == "note":
        mu = float(params.get("min_urgency", 0.25))
        urgencies["curiosity"] = max(urgencies["curiosity"], mu)
        boosted = ("curiosity",)
    # v0.3: мысль ПО ПАМЯТИ без событий разрешена только при включённой LLM —
    # драйв сработал (urgency>=0.6), recall даёт контекст, LLM формулирует.
    # При выключенной LLM (и в soak) поведение v0.2 не меняется: note в
    # no_events не выбирается.
    if not he and llm_mod.enabled(conn):
        na = list(params.get("no_events_actions", []))
        if "note" not in na:
            na.append("note")
        params = dict(params, no_events_actions=na)
    dec = choose_action(aff_mod.modulate_urgencies(urgencies, aff),
                        energy.total(), he, params, boosted=boosted)

    # v0.4a (решение Тохи 27.12.2026): рефлексия по накопленной значимости —
    # importance_trigger <= 0 (reflect.due) перебивает обычный выбор действия.
    # top_drive=None: это не действие драйва, settle() не разряжает чужие драйвы;
    # счётчик сбрасывает сама due-рефлексия (reflect(..., reset_trigger=True)).
    if dec.action != "reflect":
        rcost = int(params.get("cost_tokens", {}).get("reflect", 5))
        if reflect_mod.due(conn) and _has_rows(conn, "thoughts"):
            if energy.total() >= rcost:
                dec = Decision("reflect", "due:importance_trigger", None, 0.0, rcost)
            elif dec.action != "silence":
                # v0.5.2 (27.12.2026, живой прогон): due назрела, но энергии
                # меньше rcost — НЕ тратим её на note/dream/belief, копим.
                # Иначе note по 2 ед. съедает всё, что капает (реген 0.167/мин),
                # и due-рефлексия голодает вечно (trigger=-72, energy=0).
                dec = Decision("silence", "due_pending:save_energy", None, 0.0, 0)

    # 5) списание энергии и разрядка драйва — ПО ФАКТУ, в settle() после исполнения.
    #    Снимок состояния: при действии или раз в STATE_SAVE_EVERY_S. Тишина не пишет
    #    строку каждую минуту; last_tick_ts тогда не двигаем — dt следующего тика
    #    покроет весь пропущенный интервал (операции тика композиционны по dt).
    row = conn.execute("SELECT value FROM meta WHERE key='last_state_ts'").fetchone()
    last_state_ts = float(row["value"]) if row else 0.0
    force = dec.action != "silence" or (now - last_state_ts) >= STATE_SAVE_EVERY_S
    if force:
        save_state(conn, ds, energy, aff, now, ds_prev=ds_prev, e_prev=e_prev,
                   aff_prev=aff_prev)
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('last_tick_ts', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(now),))
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('last_state_ts', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(now),))
    record_tick(conn, tick_id, dec, dt=dt, ts=now)
    conn.commit()
    return dec


def _mark_appraisal(conn, now: float) -> None:
    """v0.2 (27.12.2026): помечаем в meta, что оценки пока заглушечные.
    При подключении LLM appraise сменит appraisal_source на 'llm' — по
    appraisal_since видно, с какой даты пошли настоящие оценки."""
    row = conn.execute("SELECT value FROM meta WHERE key='appraisal_source'").fetchone()
    if row is None:
        conn.execute("INSERT INTO meta(key,value) VALUES('appraisal_source','stub')")
        conn.execute("INSERT INTO meta(key,value) VALUES('appraisal_since', ?)",
                     (str(now),))


def settle(conn, dec: Decision, *, done: bool, now: float | None = None,
           cost: int | None = None, appraisal: bool = True) -> None:
    """Расчёт по факту действия (v0.2).

    done=True — действие реально что-то произвело: списываем энергию,
    разряжаем драйв-инициатор (кулдаун), начисляем аффект.
    done=False — действие пустое (no-op): энергию не тратим, но драйв всё равно
    уходит на кулдаун — «получил свой ход» (иначе он останется наверху и
    следующий тик снова выберет то же самое).
    silence — энергию не тратим, драйвы не трогаем; скука капает не чаще
    раза в BOREDOM_EVERY_S секунд тишины.
    cost — фактическая цена действия (v0.3.1: при LLM — max(cost_tokens,
    число_LLM_вызовов * llm_cost_tokens)); None -> dec.cost_tokens.
    """
    now = time.time() if now is None else now
    energy = load_energy(conn)
    e_prev = energy.key()
    ds = load_drives(conn)
    ds_prev = ds.snapshot_key()
    aff = aff_mod.load(conn)
    aff_prev = aff.snapshot_key()

    if dec.action == "silence":
        row = conn.execute("SELECT value FROM meta WHERE key='last_bored_ts'").fetchone()
        last_b = float(row["value"]) if row else 0.0
        if now - last_b >= BOREDOM_EVERY_S:
            aff.apply(aff_mod.appraise("silence", False))
            _mark_appraisal(conn, now)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('last_bored_ts', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(now),))
    else:
        spend = dec.cost_tokens if cost is None else int(cost)
        if done and spend > 0:
            energy.spend(spend)
        if dec.top_drive:
            ds.satisfy(dec.top_drive, now)
        # v0.6 (Q5): appraisal=False для note — эмоцию даёт LLM-строка
        # (affect.apply_emotion), stub-оценка дала бы двойной счёт.
        if appraisal:
            aff.apply(aff_mod.appraise(dec.action, done))
            _mark_appraisal(conn, now)

    save_state(conn, ds, energy, aff, now, ds_prev=ds_prev, e_prev=e_prev,
               aff_prev=aff_prev)
    conn.commit()
