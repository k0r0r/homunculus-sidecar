# homunculus-sidecar

A tiny autonomous "subconscious" that lives next to your LLM agent: it watches what the
agent does, thinks its own quiet stream of thoughts, and slowly builds a memory of it.
It is **read-only by design** — on the first stage it observes and records, and never
touches the agent's context, tools or actions.

> Status: early prototype (v0.4). Deterministic core + optional small local LLM
> (9B class via Ollama) for the actual thoughts. Python 3.12, SQLite only.

---

## Why

Big agents are good at doing tasks and bad at *noticing*. They don't wonder, don't get
bored, don't remember what happened last Tuesday, don't accumulate a point of view.
`homunculus-sidecar` is a separate process whose only job is to live beside the agent:
perceive its activity, let it "digest", form a few thoughts, reflect when enough
significance has accumulated, and keep an episodic memory of it all.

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
| `loop.py` | execute the chosen action, record thoughts/reflections, cost accounting |
| `memory.py` | thoughts, dedupe, evidence merge, recall scoring |
| `reflect.py` | `importance_trigger`, focal points → insight (LLM or template) |
| `llm.py` | Ollama chat call, poignancy parsing, call log |
| `nudges.py` | draft hints (never sent) |
| `observe/observe.py` | read-only tail of the agent's message DB → `events` |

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
   - `reflect.due()` (importance_trigger <= 0) overrides the pick → `reflect(due:...)`
5. Execute the action. `note` takes up to `note_batch` (24) events, splits them into
   chunks of `events_per_thought` (8), asks the LLM for one thought per chunk (fallback:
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
| cost: reflect / nudge / belief / dream | 5 / 3 / 4 / 2 |

Throughput ceiling with an LLM (regen 10/h, 1 unit per thought):

```
events/hour  =  (10 / llm_cost) * events_per_thought
```

With `events_per_thought = 8` → 80 events/h. `note_batch` should be a multiple of
`events_per_thought` (24 = 3 × 8), otherwise the last chunk is short and the ceiling
drops. A busy agent produces ~50–60 events/h, so the budget balances with ~25 % headroom.

## Memory

- `thoughts` — the stream; `poignancy` (1–10) is stored once at write time;
- `reflections` — insights over focal thoughts, with `evidence_ids` and `depth`;
- `recall` — `0.5*recency + 3*relevance + 2*importance`, min-max normalised;
  relevance is lexical by default (no embeddings needed to run);
- dedupe (T2): a near-duplicate thought is not thrown away — new event ids are appended
  to the existing thought's evidence instead of losing the input.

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
`reflect_params`); code holds only defaults.

```json
// meta.llm_params
{"enabled": true, "base_url": "http://localhost:11434", "model": "qwen3.5:9b-q4_K_M",
 "timeout_s": 20, "max_tokens": 150, "temperature": 0.7, "think": false, "keep_alive": -1}

// meta.action_params
{"note_batch": 24, "events_per_thought": 8, "note_max_wait_s": 1800,
 "events_first": true, "llm_cost_tokens": 1}
```

`llm_params.enabled=false` → the sidecar runs fully deterministic on templates
(useful for tests and soak runs).

## Running

```bash
python3 -m unittest discover -s core/tests      # ~90 tests, no network, no LLM
python3 -m unittest observe/test_observe.py
python3 runtime/loopd.py --db /var/lib/homunculus/cortex.db --interval 60
python3 observe/observe.py --state /path/to/agent/state.db --cortex /var/lib/homunculus/cortex.db --loop --interval 5
python3 runtime/watch.py --db /var/lib/homunculus/cortex.db --interval 60
```

Pause is a file (`STOP`): the loopd sleeps, it does not exit. The watcher reports a pause
as a note, not an alert; a real alert is "no ticks for 3× interval".

## Roadmap

- **v0.4b** — live `beliefs` (LLM kind=`belief`, evidence ids, dedupe, confidence/state)
  and `dream` consolidation (`episodes` → `semantic` when a similarity threshold drops,
  embeddings computed only during the dream phase);
- **v0.5** — skills/gene lineage (what the organism learned → capsules), reproduction as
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
