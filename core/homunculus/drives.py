"""drives.py — 6 драйвов (идеи Hexis, MIT): накопление, спад, кулдаун, срочность.

Драйвы: curiosity, coherence, connection, competence, rest, continuity.
Значение 0..1. Растёт, пока не удовлетворён (accumulation/час), падает при удовлетворении.
urgency = clamp(value) — «что хочется прямо сейчас».
"""
from __future__ import annotations

from dataclasses import dataclass, field

DRIVE_NAMES = ("curiosity", "coherence", "connection",
               "competence", "rest", "continuity")

# v0.5.4 (ревизия z, 28.12.2026): русская лексика драйвов для recall-запросов.
# memory.recall считает релевантность лексически (Jaccard по токенам), а мысли
# гомункул пишет по-русски: запрос «curiosity» давал relevance 0.0 по любой
# мысли, и nudge/мысль-по-памяти выбирали просто «самое свежее». Здесь —
# нейтральные слова-темы, которые реально встречаются в тексте мыслей.
DRIVE_RU = {
    "curiosity": "любопытство вопрос наблюдение непонятное новое",
    "coherence": "убеждение вывод согласованность противоречие смысл",
    "connection": "контакт человек общение собеседник намёк",
    "competence": "навык умение практика инструмент работа",
    "rest": "покой тишина сон отдых усталость",
    "continuity": "память вчерашнее нить время повторение",
}


def drive_query(name: str | None, extra: list[str] | None = None) -> str:
    """Query для recall по имени драйва: русская лексика + доп-слова.

    Неизвестный драйв -> просто extra (старое поведение: имя драйва как есть).
    """
    parts: list[str] = []
    if name:
        ru = DRIVE_RU.get(str(name).strip().lower())
        parts.append(ru if ru else str(name))
    if extra:
        parts.extend(str(x) for x in extra if x)
    return " ".join(parts)

# (accum_per_hour, decay_per_hour, cooldown_hours)
DEFAULTS = {
    "curiosity":  (0.08, 0.25, 0.5),
    "coherence":  (0.05, 0.20, 1.0),
    "connection": (0.04, 0.20, 2.0),
    "competence": (0.05, 0.15, 1.0),
    "rest":       (0.06, 0.30, 3.0),
    "continuity": (0.03, 0.10, 6.0),
}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


@dataclass
class Drive:
    name: str
    value: float = 0.0
    accum_per_hour: float = 0.05
    decay_per_hour: float = 0.2
    cooldown_hours: float = 1.0
    cooldown_until: float = 0.0

    def urgency(self, now: float) -> float:
        if now < self.cooldown_until:
            return 0.0
        return _clamp01(self.value)


@dataclass
class DriveSet:
    drives: dict = field(default_factory=dict)

    @classmethod
    def default(cls) -> "DriveSet":
        ds = cls()
        for n in DRIVE_NAMES:
            a, d, c = DEFAULTS[n]
            ds.drives[n] = Drive(n, 0.0, a, d, c)
        return ds

    def tick(self, dt_hours: float, now: float, satisfied: tuple[str, ...] = ()) -> None:
        """dt_hours — сколько прошло; satisfied — какие драйвы удовлетворены."""
        if dt_hours <= 0:
            return
        for n, d in self.drives.items():
            if n in satisfied:
                d.value = _clamp01(d.value - d.decay_per_hour * dt_hours)
                d.cooldown_until = max(d.cooldown_until, now + d.cooldown_hours)
            else:
                if now >= d.cooldown_until:
                    d.value = _clamp01(d.value + d.accum_per_hour * dt_hours)

    def top(self, now: float, k: int = 1) -> list[tuple[str, float]]:
        ranked = sorted(((n, d.urgency(now)) for n, d in self.drives.items()),
                        key=lambda t: t[1], reverse=True)
        return ranked[:k]

    def snapshot_key(self) -> tuple:
        """Ключ состояния (для «писать только при изменении»)."""
        return tuple((n, round(d.value, 3), round(d.cooldown_until, 3))
                     for n, d in sorted(self.drives.items()))

    def satisfy(self, name: str, now: float) -> None:
        """Драйв получил свой ход: значение разряжается, драйв уходит на кулдаун.

        v0.2 (коллега, 27.12.2026): без этого drives только копились до 1.0 и
        выбор вырождался в «всегда curiosity» (soak 48 ч: 2880/2880).
        Разряд = decay_per_hour * cooldown_hours (обычно 0.1–0.3 от шкалы).
        """
        d = self.drives.get(name)
        if d is None:
            return
        d.value = _clamp01(d.value - d.decay_per_hour * max(d.cooldown_hours, 0.25))
        d.cooldown_until = max(d.cooldown_until, now + d.cooldown_hours)

    def to_rows(self, ts: float, now: float) -> list[tuple]:
        return [(ts, n, d.value, d.urgency(now), d.cooldown_until or None)
                for n, d in self.drives.items()]
