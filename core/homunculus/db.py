"""cortex.db: schema, migrations, helpers (SQLite WAL + FTS5)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

MIGRATION_1 = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cursor (
    name  TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    source       TEXT NOT NULL,
    kind         TEXT NOT NULL,
    session_id   TEXT,
    message_uid  TEXT UNIQUE,
    payload_json TEXT,
    poignancy    REAL,
    processed    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_events_processed ON events(processed, ts);
CREATE INDEX IF NOT EXISTS idx_events_ts        ON events(ts);
CREATE TABLE IF NOT EXISTS thoughts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    text            TEXT NOT NULL,
    motive          TEXT,
    emotion_snapshot TEXT,
    depth           INTEGER NOT NULL DEFAULT 0,
    parent_id       INTEGER REFERENCES thoughts(id),
    evidence_ids    TEXT,
    tokens          INTEGER
);
CREATE INDEX IF NOT EXISTS idx_thoughts_ts ON thoughts(ts);
CREATE TABLE IF NOT EXISTS affect (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    vad_json      TEXT NOT NULL,
    affects_json  TEXT NOT NULL,
    baseline_json TEXT NOT NULL,
    tone          TEXT
);
CREATE TABLE IF NOT EXISTS drives (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             REAL NOT NULL,
    name           TEXT NOT NULL,
    value          REAL NOT NULL,
    urgency        REAL NOT NULL,
    cooldown_until REAL
);
CREATE TABLE IF NOT EXISTS energy (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL NOT NULL,
    reserve REAL NOT NULL,
    bank    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    summary     TEXT NOT NULL,
    embedding   BLOB,
    importance  REAL NOT NULL DEFAULT 1,
    last_access REAL,
    dissolved   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS semantic (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    fact       TEXT NOT NULL,
    embedding  BLOB,
    source_ids TEXT
);
CREATE TABLE IF NOT EXISTS beliefs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    text        TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 0.5,
    centrality  REAL NOT NULL DEFAULT 0.5,
    rigidity    REAL NOT NULL DEFAULT 0.5,
    state       TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS reflections (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    text         TEXT NOT NULL,
    evidence_ids TEXT,
    depth        INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS skills (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT UNIQUE NOT NULL,
    description TEXT,
    code        TEXT,
    confidence  REAL NOT NULL DEFAULT 0.5,
    successes   INTEGER NOT NULL DEFAULT 0,
    failures    INTEGER NOT NULL DEFAULT 0,
    last_used   REAL,
    embedding   BLOB
);
CREATE TABLE IF NOT EXISTS genes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    category        TEXT,
    signals_json    TEXT,
    strategy_json   TEXT,
    validation_json TEXT,
    stats_json      TEXT
);
CREATE TABLE IF NOT EXISTS capsules (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    gene_id      INTEGER REFERENCES genes(id),
    trigger      TEXT,
    confidence   REAL NOT NULL DEFAULT 0.5,
    outcome_json TEXT,
    parent_id    INTEGER REFERENCES capsules(id),
    ast_hash     TEXT
);
CREATE TABLE IF NOT EXISTS lineage (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    parent_id TEXT,
    kind     TEXT NOT NULL,
    ts       REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS wants (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    text     TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 0.5,
    state    TEXT NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS tick_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    tick_id     TEXT NOT NULL,
    ts          REAL NOT NULL,
    dt          REAL,
    what        TEXT,
    cost_tokens INTEGER
);
"""

MIGRATION_2 = """
ALTER TABLE thoughts ADD COLUMN poignancy REAL NOT NULL DEFAULT 1.0;
"""

MIGRATION_3 = """
ALTER TABLE reflections ADD COLUMN source TEXT NOT NULL DEFAULT 'heuristic';
ALTER TABLE reflections ADD COLUMN llm INTEGER NOT NULL DEFAULT 0;
ALTER TABLE thoughts ADD COLUMN source TEXT NOT NULL DEFAULT '';
ALTER TABLE thoughts ADD COLUMN llm INTEGER NOT NULL DEFAULT 0;
"""

MIGRATION_4 = """
CREATE TABLE IF NOT EXISTS nudges (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  ts           REAL NOT NULL,
  to_who       TEXT NOT NULL DEFAULT 'owner',
  what         TEXT NOT NULL,
  why          TEXT,
  evidence_ids TEXT,
  drive        TEXT,
  urgency      REAL,
  status       TEXT NOT NULL DEFAULT 'draft'
);
CREATE INDEX IF NOT EXISTS idx_nudges_status ON nudges(status, ts);
"""

MIGRATION_5 = """
DELETE FROM tick_log WHERE id NOT IN (SELECT MIN(id) FROM tick_log GROUP BY tick_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tick_log_tick_id ON tick_log(tick_id);
"""

MIGRATION_6 = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    kind            TEXT NOT NULL,
    model           TEXT,
    ok              INTEGER NOT NULL,
    latency_ms      INTEGER,
    prompt_tokens   INTEGER,
    response_tokens INTEGER,
    error           TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);
"""

MIGRATION_7 = """
ALTER TABLE beliefs ADD COLUMN evidence_ids TEXT;
ALTER TABLE beliefs ADD COLUMN embedding BLOB;
ALTER TABLE beliefs ADD COLUMN updated_ts REAL;
CREATE TABLE IF NOT EXISTS embed_calls (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    kind       TEXT,
    ok         INTEGER NOT NULL,
    latency_ms INTEGER,
    dim        INTEGER,
    error      TEXT
);
CREATE INDEX IF NOT EXISTS idx_embed_calls_ts ON embed_calls(ts);
"""

MIGRATION_8 = """
-- v0.5.4 (ревизия z, 28.12.2026): ностальгия должна ходить по индексу.
-- ORDER BY COALESCE(last_access, 0) — выражение, индекс не строится, каждый
-- сон — полный скан episodes. Лечим: backfill NULL -> ts (новые эпизоды и так
-- пишутся с last_access=now, NULL остался только у легаси-строк v0.4b) и
-- индекс по (last_access, ts) для ORDER BY last_access ASC, ts ASC.
UPDATE episodes SET last_access = ts WHERE last_access IS NULL;
CREATE INDEX IF NOT EXISTS idx_episodes_last_access ON episodes(last_access, ts);
"""

MIGRATION_9 = """
-- v0.6b (Q2, 29.12.2026): poignancy событий по ролям.
-- Колонка events.poignancy существует с миграции 1, но до v0.6b observe её не
-- писал (NULL). Backfill легаси из payload_json: user=5, assistant=2,
-- tool(error)=8, tool(ok)=1, прочее=1. json_valid защищает от битого JSON.
UPDATE events SET poignancy = CASE
    WHEN json_valid(payload_json)
         AND json_extract(payload_json, '$.role') = 'user' THEN 5
    WHEN json_valid(payload_json)
         AND json_extract(payload_json, '$.role') = 'assistant' THEN 2
    WHEN json_valid(payload_json)
         AND json_extract(payload_json, '$.role') = 'tool'
         AND json_extract(payload_json, '$.status') = 'error' THEN 8
    WHEN json_valid(payload_json)
         AND json_extract(payload_json, '$.role') = 'tool' THEN 1
    ELSE 1
END
WHERE poignancy IS NULL;
"""

MIGRATION_10 = """
-- v0.7 grounding (Алина, 29.12.2026): якорь тела и журнал воплощения.
-- body_anchor — история якорей (append, аудит; истина при загрузке = meta['anchor']
-- + внешний <stem>.anchor.json); embodiment_log — журнал пробуждений, копится
-- в v0.6/0.7 и на поведение в v0.6 не влияет.
CREATE TABLE IF NOT EXISTS body_anchor (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              REAL NOT NULL,
    body_uuid       TEXT,
    lineage_id      TEXT,
    place_hash      TEXT,
    soul_hash       TEXT,
    instance_epoch  INTEGER NOT NULL DEFAULT 0,
    planned_sleep_s REAL,
    pre_sleep_json  TEXT,
    anchor_json     TEXT
);
CREATE INDEX IF NOT EXISTS idx_body_anchor_ts ON body_anchor(ts);
CREATE TABLE IF NOT EXISTS embodiment_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    place_hash  TEXT,
    gap_s       REAL,
    surprise    REAL,
    class       TEXT,
    drift_json  TEXT
);
CREATE INDEX IF NOT EXISTS idx_embodiment_log_ts ON embodiment_log(ts);
"""

MIGRATIONS = [MIGRATION_1, MIGRATION_2, MIGRATION_3, MIGRATION_4, MIGRATION_5, MIGRATION_6,
              MIGRATION_7, MIGRATION_8, MIGRATION_9, MIGRATION_10]


def connect(path: str | Path) -> sqlite3.Connection:
    """Open cortex.db in WAL mode and bring it up to the newest schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply MIGRATIONS above PRAGMA user_version. Returns the resulting version."""
    cur = conn.execute("PRAGMA user_version").fetchone()[0]
    for i, sql in enumerate(MIGRATIONS, start=1):
        if i <= cur:
            continue
        conn.executescript(sql)
        conn.execute(f"PRAGMA user_version={i}")
        conn.commit()
        cur = i
    return cur


def get_meta(conn: sqlite3.Connection, key: str, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value)),
    )
    conn.commit()


def get_cursor(conn: sqlite3.Connection, name: str, default=None):
    row = conn.execute("SELECT value FROM cursor WHERE name=?", (name,)).fetchone()
    return row["value"] if row else default


def set_cursor(conn: sqlite3.Connection, name: str, value) -> None:
    conn.execute(
        "INSERT INTO cursor(name, value) VALUES(?, ?) "
        "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
        (name, str(value)),
    )
    conn.commit()
