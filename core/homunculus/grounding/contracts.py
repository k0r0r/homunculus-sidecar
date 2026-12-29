"""contracts.py — контракты модуля пробуждения (черновик v0, 29.12.2026).

Заморозка контрактов — за Дональдом (core.py). Здесь зафиксированы ТОЛЬКО
формы данных, которые нужны пробам Алины (providers.py) и персисту (persist.py);
математика compare/classify/plan_effects и IdentityLoader сюда не входят.

Ничего не пишет, ничего не читает; dataclass'ы frozen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

# --- сценарии (приоритет сверху вниз, раздел 3 ТЗ) -------------------------
SCENARIO_COLD_BOOT = "COLD_BOOT"
SCENARIO_FORK = "FORK"
SCENARIO_AMNESIAC = "AMNESIAC"
SCENARIO_MIGRATED = "MIGRATED"
SCENARIO_REBOOTED = "REBOOTED"
SCENARIO_DISORIENTED = "DISORIENTED"
SCENARIO_OVERSLEPT = "OVERSLEPT"
SCENARIO_NORMAL = "NORMAL"

SCENARIO_PRIORITY = (
    SCENARIO_COLD_BOOT,
    SCENARIO_FORK,
    SCENARIO_AMNESIAC,
    SCENARIO_MIGRATED,
    SCENARIO_REBOOTED,
    SCENARIO_DISORIENTED,
    SCENARIO_OVERSLEPT,
    SCENARIO_NORMAL,
)

# poignancy события system.awakening по классу сценария (детерминированно, 1..10)
SCENARIO_POIGNANCY = {
    SCENARIO_COLD_BOOT: 7,
    SCENARIO_FORK: 10,
    SCENARIO_AMNESIAC: 9,
    SCENARIO_MIGRATED: 8,
    SCENARIO_REBOOTED: 6,
    SCENARIO_DISORIENTED: 6,
    SCENARIO_OVERSLEPT: 4,
    SCENARIO_NORMAL: 1,
}

# режимы гейта личности (G3): полная / урезанная / замороженная
IDENTITY_FULL = "full"
IDENTITY_DEGRADED_READONLY = "degraded_readonly"
IDENTITY_FROZEN = "frozen"


@runtime_checkable
class Clock(Protocol):
    """Источник времени для G1. На Windows — QueryUnbiasedInterruptTime /
    GetTickCount64; на Linux — CLOCK_BOOTTIME / monotonic / time_ns."""

    def wall_ns(self) -> int: ...

    def mono_ns(self) -> int: ...

    def boot_ns(self) -> int: ...

    def unbiased_ns(self) -> int | None: ...


@runtime_checkable
class Probe(Protocol):
    """Одна read-only проба (секция слепка). Не бросает наружу, не пишет."""

    name: str

    def read(self, ctx: "ProbeContext") -> dict[str, Any]: ...


@dataclass(frozen=True)
class ProprioceptiveSnapshot:
    """Слепок тела и среды (раздел 2 ТЗ). Единицы — как в ТЗ.

    L0 — место, L1 — сома, L2 — висцера, L3 — время.
    Сырые идентификаторы хоста (machine-id, hostname) в снапшот НЕ попадают:
    только place_hash.
    """

    # --- L0 Место ---------------------------------------------------------
    place_hash: str

    # --- L1 Сома ----------------------------------------------------------
    os_family: str
    arch: str
    cores_eff: int
    ram_total: int
    ram_avail_frac: float
    load_norm: float
    disk_free_frac: float
    vram_free_frac: float | None

    # --- L2 Висцера -------------------------------------------------------
    body_uuid: str
    lineage_id: str
    instance_epoch: int
    db_ident: tuple[int, int] | None      # (st_dev, st_ino); None если путь не файл
    db_size: int
    wal_size: int
    user_version: int
    quick_header_ok: bool
    soul_hash: str
    energy_reserve: float
    energy_bank: float
    backlog_events: int
    llm_tps_ema: float

    # --- L3 Время ---------------------------------------------------------
    wall_ns: int
    mono_ns: int
    boot_ns: int
    unbiased_ns: int | None
    tick_seq: int

    # --- Служебное (не участвует в математике compare) --------------------
    collected_ms: float = 0.0
    probe_errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["db_ident"] = list(self.db_ident) if self.db_ident else None
        d["probe_errors"] = list(self.probe_errors)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProprioceptiveSnapshot":
        d = dict(d)
        if d.get("db_ident") is not None:
            d["db_ident"] = tuple(d["db_ident"])
        if d.get("probe_errors") is not None:
            d["probe_errors"] = tuple(d["probe_errors"])
        return cls(**d)


@dataclass
class ProbeContext:
    """То, что получает каждая проба. conn — уже открытое соединение cortex.db."""

    conn: Any = None
    db_path: Any = None                 # Path | None
    anchor: dict[str, Any] = field(default_factory=dict)
    salt: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    clock: Clock | None = None
    now_ns: int | None = None           # wall_ns, снятый до чтения секций


@dataclass(frozen=True)
class GroundingReport:
    """v0-набросок отчёта G1–G3; финальную форму замораживает Дональд.

    Здесь только поля, которые пробы/персист реально наполняют или которые
    названы в ТЗ (раздел 3–4): разрыв/сценарий/инерция/гейт личности.
    """

    scenario: str = SCENARIO_NORMAL
    surprise: float = 0.0
    gap_s: float = 0.0
    planned_sleep_s: float = 0.0
    clock_resync: bool = False
    host_rebooted: bool = False
    suspension_s: float = 0.0
    suspend_debt: float = 0.0
    inertia_ticks: int = 0
    poignancy: int = 1
    bridge_text: str = ""
    identity_mode: str = IDENTITY_FULL
    token: str | None = None            # grounding_token для IdentityLoader
    orient_called: bool = False         # G2: был ли 1 LLM-вызов ориентирования
    orient_text: str = ""               # текст G2 (без SOUL)


# --- ЗАМОРОЖЕНО Дональдом (29.12.2026): гейт G3 -----------------------------
# Поля ProprioceptiveSnapshot и ProbeContext НЕ менялись — провайдеры Алины
# и персист совместимы без правок. Ниже добавлены только новые типы.

IDENTITY_MODES = (IDENTITY_FULL, IDENTITY_DEGRADED_READONLY, IDENTITY_FROZEN)


@dataclass(frozen=True)
class GroundingToken:
    """Токен завершённого «Где я?» (G1–G2). Без него IdentityLoader.load() бросает
    TypeError: «Кто я?» не грузится до «Где я?». Подпись — HMAC в core.py."""

    scenario: str = SCENARIO_NORMAL
    identity_mode: str = IDENTITY_FULL
    surprise: float = 0.0
    gap_s: float = 0.0
    issued_ts: float = 0.0
    nonce: str = ""
    seal: str = ""


@dataclass(frozen=True)
class IdentityState:
    """Результат гейта G3 (что именно разрешено загрузить)."""

    loaded: bool = False
    mode: str = IDENTITY_FULL
    scenario: str = SCENARIO_NORMAL
    soul_text: str = ""
    beliefs: tuple = ()          # tuple[dict, ...] — read-only снимок
    wants: tuple = ()            # tuple[dict, ...]
    restore_task: str | None = None
    halted: bool = False         # FORK: самоповествование остановлено до арбитража
    reason: str = ""
