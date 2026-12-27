"""energy.py — «энергия» гомункула (идеи Hexis: резерв/банк).

резерв 20, банк 60, реген 10/ч в резерв, излишек уходит в банк,
банк распадается с t½ = 12 ч. spend() тратит сначала резерв, затем банк.
Когда энергии не хватает — не смерть, а сон (is_sleepy()).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

RESERVE_MAX = 20.0
BANK_MAX = 60.0
REGEN_PER_HOUR = 10.0
BANK_HALF_LIFE_H = 12.0


@dataclass
class Energy:
    reserve: float = RESERVE_MAX
    bank: float = 0.0

    def tick(self, dt_hours: float) -> None:
        if dt_hours <= 0:
            return
        # банк распадается
        self.bank = min(BANK_MAX, self.bank * math.exp(-math.log(2) * dt_hours / BANK_HALF_LIFE_H))
        # реген в резерв, излишек — в банк
        self.reserve += REGEN_PER_HOUR * dt_hours
        if self.reserve > RESERVE_MAX:
            self.bank = min(BANK_MAX, self.bank + (self.reserve - RESERVE_MAX))
            self.reserve = RESERVE_MAX

    def spend(self, cost: float) -> bool:
        """Списывает cost; False — не хватило (состояние «спать»)."""
        if cost <= 0:
            return True
        if self.reserve >= cost:
            self.reserve -= cost
            return True
        cost -= self.reserve
        self.reserve = 0.0
        if self.bank >= cost:
            self.bank -= cost
            return True
        self.bank = 0.0
        return False

    def is_sleepy(self) -> bool:
        return self.reserve + self.bank <= 0.0

    def total(self) -> float:
        return self.reserve + self.bank

    def key(self) -> tuple:
        """Ключ состояния (для «писать только при изменении», v0.2)."""
        return (round(self.reserve, 3), round(self.bank, 3))
