# homunculus-sidecar

A tiny autonomous "subconscious" that lives next to your LLM agent: it watches what the
agent does, thinks its own quiet stream of thoughts, and slowly builds a memory of it.
It is **read-only by design** — on the first stage it observes and records, and never
touches the agent's context, tools or actions.

> Status: v0.7.2. Deterministic core + optional small local LLM
> (9B class via Ollama) for the actual thoughts; embeddings only during the dream phase.
> Python 3.12, SQLite only.

---

## Why

Big agents are good at doing tasks and bad at *noticing*. They don't wonder, don't get
bored, don't remember what happened last Tuesday, don't accumulate a point of view.
`homunculus-sidecar` is a separate process whose only job is to live beside the agent:
perceive its activity, let it "digest", form a few thoughts, reflect when enough
significance has accumulated, form beliefs, and keep an episodic memory of it all.

Nothing in the agent is modified. No hooks, no prompt injection, no plugins: the sidecar
just tails the agent's own message database (SQLite, read-only) and runs its own tick loop.

## Design principles

1. **0-contact mode.** The sidecar never writes into the agent's prompt, context or tool
   calls. It reads an append-only message log and keeps its own database. Any outgoing
   "nudge" (a draft hint) is stored, not sent. Feedback to the agent is a later,
   explicitly enabled stage.
2. **Determinism first, LLM second.** Choosing *what to do* on a tick is a pure function
   of state: drive urgencies, energy, whether there are unread events. It costs nothing and
   is unit-testable. The LLM is called only to *phrase a thought* — one call, one thought.
3. **Metabolism, not a cron.** The agent has energy: a reserve and a bank. Every action
   costs energy, energy regenerates over time, excess decays. When there is nothing to do
   or no energy, it is silent. It is not a scheduler that fires every N minutes; it is a
   small economy that decides whether it can afford to think right now.
4. **Drives, not timers.** Six drives accumulate at their own rates and are discharged
   when they actually get their turn: `curiosity` (look at new events → note),
   `coherence` (revisit a belief), `connection` (draft a nudge), `rest` (dream /
   consolidation), `continuity` (reflect on the stream), `competence` (reserved for a
   future skill library).
5. **Significance is earned.** Each thought carries a poignancy score (1–10, asked from
   the LLM in the same reply — no second call). Poignancy is subtracted from an
   `importance_trigger`; when it hits zero, the sidecar reflects *immediately*, without
   waiting for its `continuity` drive. Poignancy also weights the thought in future recall.
6. **Post-hoc calibration only.** "Parents" (humans reviewing the log) adjust parameters
   after the fact — never live. Calibration that happens in real time is visible to the
   agent and therefore meaningless as a test of autonomy.

## Architecture

```
            read-only tail (poll every 5 s)             own SQLite (WAL)
  agent ───────────────────────────────────────▶ observe ──▶ events
  state.db (messages)                                         │
                                                              ▼
                                                      tick (every 60 s)
                                          energy.tick ─▶ drives.tick ─▶ affect.decay
                                                              │
                                                     choose_action (pure)
                                                              │
                                  ┌───────────┬───────────────┼───────────┬──────────┐
                                  ▼           ▼               ▼           ▼          ▼
                                 note      reflect          nudge       dream     belief
                              (events →    (focal →        (draft       (consol-  (revisit)
                               thoughts)   insight)         only)        idation)
                                  │
                                  ▼
                         settle: spend energy · discharge drive · appraise
```

Modules (`core/homunculus/`):

| module | role |
|---|---|
| `db.py` | SQLite schema, migrations (`user_version`), meta helpers |
| `energy.py` | reserve/bank metabolism: regen, decay, spend |
| `drives.py` | six drives: accumulate, urgency, satisfy → cooldown |
| `affect.py` | compact VAD + a few affects: decay, appraisal, urgency modulation |
| `action.py` | pure `choose_action(drives, energy, has_events)` → `Decision` |
| `tick.py` | one tick: regen → drives/affect → choose → `settle` → log |
| `loop.py` | execute the chosen action, record thoughts/reflections/beliefs, cost accounting |
| `memory.py` | thoughts, dedupe, evidence merge, recall scoring |
| `reflect.py` | `importance_trigger`, focal points → insight (LLM or template) |
| `beliefs.py` | beliefs: LLM draft + mandatory evidence ids, dedupe, reinforce / supersede |
| `dream.py` | sleep/consolidation: episodes → semantic, phi dissolution, nostalgia |
| `embeddings.py` | Ollama `/api/embed` client — used **only** in dream, 0 energy units |
| `llm.py` | Ollama chat call, poignancy parsing, call log |
| `nudges.py` | draft hints (never sent) |
| `observe/observe.py` | read-only tail of the agent's message DB → `events` |
| `grounding/contracts.py` | frozen shapes: `ProprioceptiveSnapshot`, `ProbeContext`, `GroundingReport`, `GroundingToken`, `IdentityState` |
| `grounding/providers.py` | G0 Sense: read-only probes of place/soma/viscera/time (< 50 ms, no root/network/subprocess) |
| `grounding/core.py` | G1 math: `compare` (clock split, gap, surprise S∈[0,1), inertia), `classify`, `plan_effects`, token sign/verify |
| `grounding/identity.py` | G3 gate: `IdentityLoader.load(token)` — "Who am I?" only after "Where am I?" |
| `grounding/persist.py` | anchor (`meta['anchor']` + `<stem>.anchor.json`), `body_anchor`, `embodiment_log`, `pre_sleep`, `soul_lease` |
| `grounding/orchestrator.py` | G0→G1→G2→G3: awakening event, bridge thought, drives/affect, anchor update |

Runtime (`runtime/`): `loopd.py` (tick loop, `--interval`, STOP-file = pause),
`watch.py` (liveness/health checker), `systemd/` units.

## One tick, step by step

1. `energy.tick(dt)` — regen +10/h into reserve (cap 20), overflow to bank (cap 60),
   bank decays with half-life 12 h. **Always first** — an invariant with a test.
2. `drives.tick(dt)` — accumulate/decay urgencies; `affect.decay(dt)`.
3. Are events *ready*? `pending >= note_batch` or the oldest event has waited
   `note_max_wait_s` (30 min).
4. `choose_action(urgencies, energy_total, has_events, params)` — pure function:
   - energy total <= 0 → `silence(no_energy)`
   - no events → only memory-actions allowed (`dream`, `reflect`, `belief`); others →
     `silence(no_events)`
   - top urgency < `min_urgency` (0.25) → `silence(low_drive)`
   - not enough energy for the action → `silence(low_energy)`
   - `reflect.due()` (importance_trigger <= 0) overrides the pick → `reflect(due:...)`;
     while energy is below the reflect cost the tick spends nothing and waits
     (`silence(due_pending:save_energy)`) — the reflection cannot starve
5. Execute the action. `note` takes up to `note_batch` (30) events, splits them into
   chunks of `events_per_thought` (10) — the prompt carries up to 16 event lines,
   no silent truncation — and asks the LLM for one thought per chunk (fallback:
   deterministic template), records each thought with its evidence ids and poignancy.
6. `settle`: energy is spent *only if the action produced something*; the initiating
   drive is discharged (decay × cooldown) and goes on cooldown; affect is appraised.
7. State (drives/energy/affect) is snapshotted only on change or every 15 min.

Every tick — including silences — is written to `tick_log`.

## Metabolism: the numbers

| thing | value |
|---|---|
| reserve cap / bank cap | 20 / 60 |
| regen | 10 units/hour into reserve, overflow → bank |
| bank decay | half-life 12 h |
| cost: note | `max(2, n_llm * llm_cost_tokens)` — with `llm_cost_tokens=1`, a 24-event note = 3 LLM calls = 3 units |
| cost: reflect / nudge / belief / dream | 5 / 3 / 1 / 2 |

Throughput ceiling with an LLM (regen 10/h, 1 unit per thought):

```
events/hour  =  (10 / llm_cost) * events_per_thought
```

With `events_per_thought = 10` → 100 events/h. `note_batch` should be a multiple of
`events_per_thought` (30 = 3 × 10), otherwise the last chunk is short and the ceiling
drops. An aged `importance_trigger` pauses spending until the 5-unit reflection is affordable. A busy agent produces ~50–60 events/h, so the budget balances with ~25 % headroom.

## Memory

- `thoughts` — the stream; `poignancy` (1–10) is stored once at write time;
- `reflections` — insights over focal thoughts, with `evidence_ids` and `depth`;
- `beliefs` — statements with `confidence`, `state` (`active` / `superseded` / `dormant`),
  mandatory `evidence_ids`; the LLM labels its relation to the top-3 active beliefs in
  the same reply (`Отношение: new | repeat <id> | contradiction <id>`): repeat raises
  confidence (full step), contradiction supersedes the old one; no line / id not from
  the prompt → lexical heuristic fallback (dup ≥ 0.80, near 0.60–0.80 half step,
  negation). A similarity match still wins over «new» — no exact duplicates.
  Above `max_active_hard` (200) the weakest (confidence↓, age) become `dormant`
  (excluded from dedupe and from the prompt);
- `recall` — `0.5*recency + 3*relevance + 2*importance`, min-max normalised;
  candidates: `thoughts`, `reflections`, `episodes` (dissolved=0, ref `ep:<id>`),
  `semantic` (ref `sem:<id>`, importance `semantic_importance` 6.0); flags
  `include_episodes` / `include_semantic` turn the last two off;
  relevance is lexical by default (no embeddings needed to run);
- dedupe (T2): a near-duplicate thought is not thrown away — new event ids are appended
  to the existing thought's evidence instead of losing the input.

## Dream: consolidation and forgetting

`dream` runs on the `rest` drive and is the only place where embeddings are used:

1. **episodes** — thoughts past `dream_thought_cursor` are folded into an episode
   (summary + mean poignancy + embedding);
2. **consolidation** — two episodes with cosine ≥ `semantic_threshold` (0.80) merge into
   a `semantic` fact (mean vector, `source_ids`), both episodes marked `dissolved`;
3. **phi** — an episode older than a day whose mean cosine to the freshest episodes is
   below `phi_threshold` has drifted away from current experience → `semantic`.
   With `qwen3-embedding` unrelated Russian sentences sit around 0.33 and paraphrases
   at 0.84–0.91, so the default threshold is 0.20;
4. **nostalgia** — the least-recently-recalled old episode resurfaces (`last_access`),
   at most once per cooldown.

Embeddings are 0 energy units (telemetry goes to `embed_calls`), and the embedder is
not pinned in VRAM: Ollama keeps it for its default 5 minutes after a dream and evicts.

## Waking up: "Where am I? → Who am I?" (v0.7)

A process that starts, or leaves a dream, first asks **where it is** — and only then
**who it is**. Loading identity (SOUL, beliefs, open wants) requires a `GroundingToken`
issued by a finished grounding pass; `IdentityLoader.load(None)` raises `TypeError`.

1. **G0 Sense** (`providers.py`) — a read-only proprioceptive snapshot, p95 < 50 ms,
   stdlib only, no root, no network, no subprocess:
   - L0 place: `place_hash = sha256(salt | machine_id | hostname | cpu_model | ram_total | os_family)`
     (raw host identifiers never leave the snapshot);
   - L1 soma: os/arch, effective cores, RAM total/available, load, disk free, VRAM free (best effort);
   - L2 viscera: `body_uuid`, `lineage_id`, `instance_epoch`, `db_ident` (st_dev, st_ino),
     db/wal size, `user_version`, `quick_header_ok`, `soul_hash`, energy, backlog, `llm_tps_ema`;
   - L3 time: `wall_ns`, `mono_ns`, `boot_ns`, `unbiased_ns`, `tick_seq`.
2. **G1 Proto-Self & Compare** (`core.py`) — split the clocks: `clock_resync`
   (Δt_wall < −2 s → NTP rollback, gap = 0), `host_rebooted` (boot_now < boot_prev − 5 s),
   `suspension` (max(0, Δt_boot − Δt_mono) > 60 s), `gap = max(0, Δt_wall − planned_sleep_s)`.
   Surprise `S = 1 − exp(−Σ W_ch·e_ch) ∈ [0,1)` over channels (identity 1.2, interoception 0.6,
   functional 0.4, time 0.8), each metric with a dead zone (5 % of scale) and an asymmetric
   penalty ×2 toward the survival edge (RAM↓, disk↓, tps↓, backlog↑, load↑, energy↓).
   Sleep inertia: `inertia_ticks = ceil(3·S)` when `S ≥ T_lo (0.25)`, trust ramp
   `π(t) = min(1, (t+1)/10)`, new beliefs are blocked while the inertia lasts.
3. **Scenario** (strict priority): `COLD_BOOT → FORK → AMNESIAC → MIGRATED → REBOOTED →
   DISORIENTED → OVERSLEPT → NORMAL`. `FORK` = a live `soul_lease` from another `place_hash`;
   `AMNESIAC` = broken DB header / changed `soul_hash` / swapped `body_uuid` / DB rolled back
   (`anchor.json` newer than `meta`); `OVERSLEPT` = same body, `gap > max(1 h, 1.5·plan)`, `S < T_lo`.
4. **G2 Orient** (optional) — at most **one** LLM call, *without* SOUL or biography, only when
   `S ≥ T_high (0.60)` or `MIGRATED`/`AMNESIAC`. In `NORMAL` — zero LLM calls.
5. **G3 Identity Gate** (`identity.py`) — `NORMAL/OVERSLEEP/REBOOTED/DISORIENTED/MIGRATED/COLD_BOOT`
   → full load; `AMNESIAC` → read-only degraded + restore task; `FORK` → identity **not** loaded,
   narrative halted until an operator arbitrates.

Traces written on awakening (`orchestrator.wake`): one idempotent `events` row
`kind='system.awakening'` (`message_uid = grounding:awakening:<body_uuid>:<epoch>:<tick_seq>`),
one deterministic bridge thought ("Пробуждение. Прошло X ч Y мин (план Z ч). Тело: …"),
drive/affect deltas, an `embodiment_log` row, EMA accumulators, and the anchor update
(`last_wake_ts`, `last_snapshot`, `suspend_debt`, `bump_epoch` when the body moved/rebooted).

**Soul lease (FORK detector).** Each `wake()` renews `anchor['soul_lease'] =
{place_hash, expires_ns = now + lease_ttl_s}` (default 300 s) — without touching
`body_anchor` — and entering a dream releases it (`expires_ns = 0`). So a *planned*
move (sleep → copy DB → wake) reads as `MIGRATED`, while copying a *live* host gives
`FORK` until the lease expires.

**Hook in the loop** (`loop.py`, off by default): set `meta['grounding_params']['auto'] = true`
→ the first `run_once` of a process performs a BOOT `wake()`, and leaving `dream` performs a
DREAM_EXIT `wake()` (comparing against the `pre_sleep` snapshot written on entering the dream).
Without the flag the loop behaves exactly like v0.6b.

Schema (migration 10, `user_version = 10`): `body_anchor` (anchor history, append-only)
and `embodiment_log` (ts, place_hash, gap_s, surprise, class, drift_json) + `meta['embodiment_state']`
slow EMAs (kept in v0.7 for later trends, no behavioural effect yet).

## Observing an agent

The default adapter reads an SQLite database with a `messages` table:

```
messages(id, session_id, role, content, tool_name, tool_calls, timestamp, message_uid, active, compacted)
```

- opened `mode=ro`, `PRAGMA query_only=ON`;
- cursor = last `messages.id`, survives restarts; `--init-cursor` / `--since <unix>`
  to skip history on the first start;
- `active=1` filter (compacted messages are skipped, so nothing arrives twice);
- `role='tool'` rows are compressed **in SQL** to one line —
  `tool:<name> status=<ok|error> size=<bytes>` (+ first line of the error if failed) —
  raw stdout never reaches the events table (both a token budget and a prompt-injection
  hygiene measure).

To attach a different agent, write a 50-line adapter that emits the same event tuple
`(ts, source, kind, session_id, message_uid, payload_json)`.

## Configuration

Everything lives in the `meta` table as JSON (`action_params`, `llm_params`,
`reflect_params`, `belief_params`, `dream_params`, `embed_params`); code holds only
defaults.

```json
// meta.llm_params
{"enabled": true, "base_url": "http://127.0.0.1:11434", "model": "qwen3.5:9b-q4_K_M",
 "timeout_s": 20, "max_tokens": 150, "temperature": 0.7, "think": false, "keep_alive": -1}

// meta.embed_params   (only used by dream)
{"enabled": true, "base_url": "http://127.0.0.1:11434",
 "model": "qwen3-embedding:4b", "timeout_s": 30}

// meta.action_params
{"note_batch": 24, "events_per_thought": 8, "note_max_wait_s": 1800,
 "events_first": true, "llm_cost_tokens": 1}

// meta.grounding_params   (v0.7)
{"auto": false, "soul_path": "", "soul_hash": "", "anchor_file": null,
 "vram_budget_ms": 2.0, "llm_tps_window": 20, "lease_ttl_s": 300.0}
```

`llm_params.enabled=false` → the sidecar runs fully deterministic on templates
(useful for tests and soak runs). `embed_params.enabled=false` → dream still folds
thoughts into episodes; consolidation waits until embeddings are available.

## Running

```bash
# from the repo root; -t core makes the tests importable from anywhere
python3 -m unittest discover -s core/tests -t core   # 236 tests, no network, no LLM
python3 -m unittest discover -s tests                # ...same, from inside core/
python3 -m unittest observe/test_observe.py           # 7 tests
python3 runtime/loopd.py --db /var/lib/homunculus/cortex.db --interval 60
python3 observe/observe.py --state-db /var/lib/homunculus/state.db \
                           --cortex-db /var/lib/homunculus/cortex.db --loop --interval 5
python3 runtime/watch.py --db /var/lib/homunculus/cortex.db --interval 60
```

The systemd units under `runtime/systemd/` assume the project lives in `/opt/homunculus`
and the databases in `/var/lib/homunculus/` (`state.db` is the *agent's* message DB —
point it at your own path).

Pause is a file (`STOP`): the loopd sleeps, it does not exit. The watcher reports a pause
as a note, not an alert; a real alert is "no ticks for 3× interval".

## Roadmap

- **v0.5** (done) — beliefs: the LLM labels the relation to existing beliefs in the
  same reply (`new | repeat | contradiction`), lexical heuristic as fallback; `recall`
  reads `episodes` / `semantic`; `max_active_hard` caps active beliefs (`dormant`);
- **v0.6** (done) — poignancy by role for queue events (user 5, tool-error 8, tool 1,
  assistant 2) + sum gate; `wants` from nudges (open loops) with passive reconcile;
  VAD derived from affects; LLM emotion → affect with telemetry;
- **v0.7** (done) — grounding: "Where am I? → Who am I?" (proprioceptive snapshot,
  surprise, sleep inertia, scenario classification, identity gate, `embodiment_log`,
  `soul_lease` FORK detector, loop hook for BOOT / DREAM_EXIT);
- **later** — skills/gene lineage (what the organism learned → capsules), reproduction as
  an *emergent* conclusion (a belief that "the world is mortal"), never a timer;
- **later** — optional feedback channel (a "want" the host agent may read), calibration
  protocol with two independent instances.

## Design lineage

Ideas (not code) from: generative agents (Park et al., 2023) for poignancy / importance
trigger / reflections; Hexis for drives and reserve/bank metabolism; SentiCore-style
affect dynamics; Anima's notion of episodic → semantic dissolution. Everything here is
re-implemented in plain Python + SQLite.

## License

MIT (see `LICENSE`).
