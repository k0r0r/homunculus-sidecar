"""identity.py — гейт G3 «Кто я?»: IdentityLoader + GroundingToken.

Заморожено Дональдом (29.12.2026, ТЗ v0.7 grounding).
Инвариант: загрузка SOUL / убеждений / задач разрешена ТОЛЬКО после завершённого
«Где я?» (G1–G2). Доказательство — GroundingToken, выданный orchestrator'ом
после compare/classify/plan_effects. Без токена — TypeError.

Режимы (ТЗ, раздел 1):
  * NORMAL / OVERSLEPT / REBOOTED / DISORIENTED / MIGRATED / COLD_BOOT -> полная загрузка;
  * AMNESIAC (повреждена БД / изменён soul_hash) -> read-only degraded + задача восстановления;
  * FORK (живой .soul-lease с другого хоста при том же body_uuid) -> личность НЕ грузится,
    halted=True (самоповествование остановлено до арбитража оператора).
"""
from __future__ import annotations

from pathlib import Path

from homunculus import beliefs as beliefs_mod
from homunculus import wants as wants_mod
from homunculus.grounding.contracts import (
    IDENTITY_DEGRADED_READONLY,
    IDENTITY_FROZEN,
    IDENTITY_FULL,
    SCENARIO_AMNESIAC,
    SCENARIO_FORK,
    GroundingToken,
    IdentityState,
)
from homunculus.grounding.core import verify_token

RESTORE_TASK = ("Восстановление личности: БД повреждена или изменён soul_hash "
                "(AMNESIAC). Режим read-only; перечитать SOUL/убеждения с резервной "
                "копии, сверить anchor.json, доложить оператору.")


class IdentityLoader:
    """Загрузчик личности, закрытый токеном заземления."""

    def __init__(self, conn, *, params: dict | None = None):
        self.conn = conn
        self.params = dict(params or {})

    # --- внутренние --------------------------------------------------------
    def _soul_text(self) -> str:
        p = self.params
        path = p.get("soul_path") or ""
        if not path:
            return ""
        try:
            return Path(path).read_text(encoding="utf-8")[:65536]
        except OSError:
            return ""

    def _beliefs(self) -> tuple:
        try:
            return tuple(beliefs_mod.list_active(self.conn, limit=20) or ())
        except Exception:
            return ()

    def _wants(self) -> tuple:
        try:
            return tuple(wants_mod.list_open(self.conn) or ())
        except Exception:
            return ()

    # --- публичный ---------------------------------------------------------
    def load(self, token) -> IdentityState:
        """Загрузить личность по GroundingToken завершённого заземления."""
        if token is None or not isinstance(token, GroundingToken):
            raise TypeError(
                "IdentityLoader.load() требует GroundingToken: «Кто я?» "
                "загружается только после завершённого «Где я?» (G1–G2)")
        if not verify_token(token):
            raise TypeError("GroundingToken недействителен (подпись не сходится)")

        sc = token.scenario
        if sc == SCENARIO_FORK:
            return IdentityState(
                loaded=False, mode=IDENTITY_FROZEN, scenario=sc,
                soul_text="", beliefs=(), wants=(),
                restore_task=None, halted=True,
                reason="fork: живой экземпляр того же тела на другом хосте")

        if sc == SCENARIO_AMNESIAC:
            # degraded read-only: контекст на чтение, без записи и без доверия
            return IdentityState(
                loaded=False, mode=IDENTITY_DEGRADED_READONLY, scenario=sc,
                soul_text="", beliefs=self._beliefs(), wants=(),
                restore_task=RESTORE_TASK, halted=False,
                reason="amnesiac: повреждена БД или изменён soul_hash")

        if token.identity_mode != IDENTITY_FULL:
            # любая иная нештатная комбинация — не открываем полный доступ
            return IdentityState(
                loaded=False, mode=IDENTITY_DEGRADED_READONLY, scenario=sc,
                soul_text="", beliefs=self._beliefs(), wants=(),
                restore_task=None, halted=False,
                reason=f"identity_mode={token.identity_mode}")

        return IdentityState(
            loaded=True, mode=IDENTITY_FULL, scenario=sc,
            soul_text=self._soul_text(), beliefs=self._beliefs(),
            wants=self._wants(),
            restore_task=None, halted=False, reason="ok")
