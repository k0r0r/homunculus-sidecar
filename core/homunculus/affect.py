"""affect.py — SentiCore-подобная аффектная модель: затухание, антагонисты, дрейф baseline.

Размерность: VAD (3) + 8 аффектов (0..100):
  joy, sadness, anger, calm, anticipation, boredom, fear, trust
Антагонистические пары: joy↔sadness, anger↔calm, anticipation↔boredom, fear↔trust
Формулы (по разбору SentiCore, переписаны с нуля):
  затухание:  E(t) = B + (E0 - B) * exp(-LAMBDA * dt_h),  LAMBDA = 0.05/ч (t½ ≈ 13.86 ч)
  дрейф:      B += (E - B) * DRIFT * dt_h,               DRIFT  = 0.001/ч
  подавление: weaker *= 1 - (stronger - weaker) / 200    при силе > 0, лок 3 хода
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

LAMBDA = 0.05          # 1/ч, half-life ≈ 13.86 ч
DRIFT = 0.001          # 1/ч
LOCK_TURNS = 3
MAX = 100.0

AFFECTS = ("joy", "sadness", "anger", "calm",
           "anticipation", "boredom", "fear", "trust")

ANTAGONISTS = {
    "joy": "sadness", "sadness": "joy",
    "anger": "calm", "calm": "anger",
    "anticipation": "boredom", "boredom": "anticipation",
    "fear": "trust", "trust": "fear",
}


def _clamp(x: float, lo: float = 0.0, hi: float = MAX) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class Affect:
    """Mutable affective state. `turn` — номер хода/тика (для лока)."""
    values: dict = field(default_factory=lambda: {k: 0.0 for k in AFFECTS})
    baseline: dict = field(default_factory=lambda: {k: 0.0 for k in AFFECTS})
    vad: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    turn: int = 0
    locked_until: dict = field(default_factory=dict)  # name -> turn

    # --- decay -----------------------------------------------------------
    def decay(self, dt_hours: float) -> None:
        if dt_hours <= 0:
            return
        f = math.exp(-LAMBDA * dt_hours)
        for k in AFFECTS:
            b = self.baseline[k]
            e = b + (self.values[k] - b) * f
            self.values[k] = _clamp(e)
            self.baseline[k] = _clamp(b + (self.values[k] - b) * DRIFT * dt_hours)

    # --- apply event -----------------------------------------------------
    def apply(self, deltas: dict, *, update_turn: bool = True) -> None:
        """deltas: {affect: ±число}; значения клампятся в 0..100."""
        if update_turn:
            self.turn += 1
        for k, d in deltas.items():
            if k not in self.values:
                continue
            if self.locked_until.get(k, -1) >= self.turn:
                continue
            self.values[k] = _clamp(self.values[k] + d)
        self._resolve_antagonists()

    def _resolve_antagonists(self) -> None:
        for a, b in ANTAGONISTS.items():
            if a >= b:  # пару обрабатываем один раз (лексикографически)
                continue
            sa, sb = self.values[a], self.values[b]
            stronger, weaker = (a, b) if sa >= sb else (b, a)
            s_hi, s_lo = self.values[stronger], self.values[weaker]
            if s_hi <= 0:
                continue
            if self.locked_until.get(weaker, -1) >= self.turn:
                continue  # лок: подавленный не получает второго удара в окне 3 ходов
            factor = 1.0 - (s_hi - s_lo) / 200.0
            factor = _clamp(factor, 0.0, 1.0)
            new_lo = _clamp(s_lo * factor)
            self.values[weaker] = new_lo
            self.locked_until[weaker] = self.turn + LOCK_TURNS

    # --- VAD -------------------------------------------------------------
    def update_vad(self, v=None, a=None, d=None) -> None:
        if v is not None:
            self.vad[0] = _clamp(v, -1.0, 1.0)
        if a is not None:
            self.vad[1] = _clamp(a, -1.0, 1.0)
        if d is not None:
            self.vad[2] = _clamp(d, -1.0, 1.0)

    # --- snapshot --------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "vad": list(self.vad),
            "affects": dict(self.values),
            "baseline": dict(self.baseline),
        }

    def dominant(self) -> str:
        return max(self.values, key=self.values.get)

    def to_row(self) -> tuple:
        return (json.dumps(self.vad), json.dumps(self.values),
                json.dumps(self.baseline), self.dominant())

    def snapshot_key(self) -> tuple:
        return (tuple(round(x, 3) for x in self.vad),
                tuple((k, round(v, 3)) for k, v in sorted(self.values.items())),
                tuple((k, round(v, 3)) for k, v in sorted(self.baseline.items())))


def from_snapshot(snap: dict) -> Affect:
    a = Affect()
    a.vad = list(snap.get("vad", [0.0, 0.0, 0.0]))
    a.values.update({k: float(v) for k, v in snap.get("affects", {}).items() if k in a.values})
    a.baseline.update({k: float(v) for k, v in snap.get("baseline", {}).items() if k in a.baseline})
    return a


# --- cortex.db: таблица `affect` (v0.2, коллега 27.12.2026) -------------------
# До этого модуль не импортировал никто и в таблицу не было ни одной вставки.

def load(conn) -> Affect:
    """Последний снимок аффекта из cortex.db; пусто -> нейтральный Affect()."""
    row = conn.execute(
        "SELECT vad_json, affects_json, baseline_json FROM affect ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return Affect()
    try:
        return from_snapshot({
            "vad": json.loads(row["vad_json"]),
            "affects": json.loads(row["affects_json"]),
            "baseline": json.loads(row["baseline_json"]),
        })
    except Exception:
        return Affect()


def save(conn, a: Affect, ts: float) -> None:
    conn.execute(
        "INSERT INTO affect(ts, vad_json, affects_json, baseline_json, tone) VALUES(?,?,?,?,?)",
        (ts, json.dumps(a.vad), json.dumps(a.values), json.dumps(a.baseline), a.dominant()),
    )


# --- appraisal (детерминированная заглушка до LLM-оценки) --------------------
# Числа подобраны под затухание LAMBDA=0.05/ч: тишина копит скуку до ~20,
# удачное действие даёт радость ~50. При подключении LLM-оценки — заменить.

APPRAISAL = {
    "silence": {"boredom": 0.02},
    "done": {"joy": 0.5, "anticipation": 0.25},
    "noop": {"boredom": 0.1, "sadness": 0.05},
}


def appraise(action: str, done: bool) -> dict:
    if action == "silence":
        return dict(APPRAISAL["silence"])
    return dict(APPRAISAL["done"] if done else APPRAISAL["noop"])


# --- эмоция меняет выбор (критерий «поле в БД или театр») --------------------
# Скука поднимает любопытство, страх гасит тягу к контакту, спокойствие —
# к отдыху. Множители маленькие: эмоция — поправка к драйву, не замена.

MODULATION = {
    "curiosity": ("boredom", +0.30),
    "connection": ("fear", -0.30),
    "rest": ("calm", +0.20),
}


def modulate_urgencies(urgencies: dict, a: Affect) -> dict:
    out = dict(urgencies)
    for drive, (aff, k) in MODULATION.items():
        if drive in out:
            out[drive] = _clamp(out[drive] * (1.0 + k * a.values.get(aff, 0.0) / MAX),
                                0.0, 1.0)
    return out
