"""grounding — «Где я? → Кто я?»: пробуждение гомункула (v0.7, ТЗ 29.12.2026).

Порядок инварианта: G0 (Sense) → G1 (Proto-Self & Compare) → G2 (Orient, опц.)
→ G3 (Identity Gate). «Кто я?» загружается ТОЛЬКО после завершённого «Где я?».

Разделение работ:
  * Алина — providers.py (read-only пробы тела/среды, <50 мс, без root/сети/
    subprocess), persist.py (anchor.json, body_anchor, embodiment_log,
    pre_sleep_snapshot), contracts.py (черновик контрактов до заморозки).
  * Дональд — core.py (compare/classify/plan_effects), orchestrator.py,
    IdentityLoader/GroundingReport-гейт, тест-матрица T1–T12.

Здесь нет ни одного сетевого вызова, ни subprocess, ни root-операций.
"""
from __future__ import annotations

from homunculus.grounding.contracts import (  # noqa: F401
    SCENARIO_AMNESIAC,
    SCENARIO_COLD_BOOT,
    SCENARIO_DISORIENTED,
    SCENARIO_FORK,
    SCENARIO_MIGRATED,
    SCENARIO_NORMAL,
    SCENARIO_OVERSLEPT,
    SCENARIO_PRIORITY,
    SCENARIO_REBOOTED,
    ProbeContext,
    ProprioceptiveSnapshot,
)
from homunculus.grounding.providers import (  # noqa: F401
    SystemClock,
    collect_snapshot,
    load_params,
)

from homunculus.grounding import core  # noqa: F401
from homunculus.grounding import identity  # noqa: F401
from homunculus.grounding import orchestrator  # noqa: F401
from homunculus.grounding.contracts import (  # noqa: F401
    GroundingReport,
    GroundingToken,
    IdentityState,
)
from homunculus.grounding.identity import IdentityLoader  # noqa: F401
