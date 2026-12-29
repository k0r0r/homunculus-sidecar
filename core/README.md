# homunculus core v0.1 (Дональд, 27.12.2026)

Детерминированное ядро «гонкулуса» без LLM: схема cortex.db, аффект, драйвы, энергия.

## Файлы
- `homunculus/db.py` — открытие SQLite (WAL, FK, busy_timeout), миграции через `PRAGMA user_version`, `meta`/`cursor` helpers.
- `homunculus/affect.py` — 8 аффектов + VAD; затухание `E(t)=B+(E0-B)·exp(-0.05·dt_ч)`, дрейф baseline 0.001/ч, антагонисты (joy↔sadness, anger↔calm, anticipation↔boredom, fear↔trust), лок 3 хода.
- `homunculus/drives.py` — 6 драйвов (curiosity, coherence, connection, competence, rest, continuity): накопление/спад/кулдаун/срочность.
- `homunculus/energy.py` — резерв 20, банк 60, реген 10/ч, банк t½=12 ч, `spend()` → False = «спать».
- `tests/test_core.py` — 12 юнит-тестов (без LLM), `python3 -m unittest discover -s tests -v` → OK.

## Схема v1 (`PRAGMA user_version = 1`)
meta, cursor, events (message_uid UNIQUE — дедуп), thoughts (parent_id, tokens),
affect, drives, energy, episodes, semantic, beliefs, reflections, skills,
genes, capsules, lineage, wants, tick_log.

## Что дальше (по договорённости)
- Алина: observation-демон (tail state.db ro, active=1, cursor по messages.id) + стенд .200 + thought-loop.
- Дональд: memory/reflect (CoALA scoring), genes/capsules (GEP-контракты), гейт регрессии.
