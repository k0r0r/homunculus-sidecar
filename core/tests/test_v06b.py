"""test_v06b.py — v0.6b: Q2 (events.poignancy по ролям + sum-гейт) и
Q4 (wants <- nudge + reconcile по user-событиям, 0-контактно).

Чек-лист приёмки (Дональд, 29.12.2026):
  1) Q2: user=5, tool-error=8, tool-ok=1, assistant=2; sum-гейт 60 в
     events_ready рядом с count/max_wait;
  2) миграция 9: backfill poignancy из payload_json, user_version -> 9;
  3) Q4: want ← nudge (strength=urgency), reconcile раз в 15 мин
     (>=2 общих токена И Jaccard >=0.3 -> done, 7 дн -> expired), 0-контактно,
     wants без дублей (1 nudge -> 1 want);
  4) тест на «выключено»: note_poignancy_ready=0 -> ворота как в v0.6a
     (только count/max_wait), поведение не меняется.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest

from homunculus import action, db, drives, events as evmod, loop, memory, nudges, wants
from homunculus import tick as tk


def _fresh(td: str):
    return db.connect(os.path.join(td, "c.db"))


def _ev(conn, *, ts=0.0, kind="user", uid=None, content="x", poig=None, processed=0):
    import json
    payload = {"role": kind, "content": content}
    conn.execute(
        "INSERT INTO events(ts, source, kind, message_uid, payload_json, poignancy, processed)"
        " VALUES(?,?,?,?,?,?,?)",
        (ts, "state_db", kind, uid or f"u-{time.time_ns()}",
         json.dumps(payload, ensure_ascii=False), poig, processed),
    )
    conn.commit()


class TestQ2EventPoignancy(unittest.TestCase):
    def test_scores_by_role(self):
        self.assertEqual(evmod.event_poignancy("user"), 5)
        self.assertEqual(evmod.event_poignancy("user", "error"), 5)   # роль сильнее
        self.assertEqual(evmod.event_poignancy("tool", "error"), 8)
        self.assertEqual(evmod.event_poignancy("tool", "ok"), 1)
        self.assertEqual(evmod.event_poignancy("tool"), 1)
        self.assertEqual(evmod.event_poignancy("assistant"), 2)
        self.assertEqual(evmod.event_poignancy("system"), 1)
        self.assertEqual(evmod.event_poignancy(None), 1)

    def test_sum_gate_fires_before_batch(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            # 12 user = 60 poignancy; count 12 < note_batch 20; await=False
            for i in range(11):
                _ev(conn, ts=now, kind="user", uid=f"u{i}", poig=5)
            params = action.load_params(conn)
            self.assertEqual(params["note_poignancy_ready"], 60)
            self.assertFalse(tk.events_ready(conn, params, now))   # 55 < 60
            _ev(conn, ts=now, kind="user", uid="u11", poig=5)
            self.assertTrue(tk.events_ready(conn, params, now))    # 60 == 60
            conn.close()

    def test_tool_error_heavy_batch_fires_early(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            for i in range(8):                       # 8 × 8 = 64
                _ev(conn, ts=now, kind="tool", uid=f"e{i}", content="tool:t status=error",
                    poig=8)
            params = action.load_params(conn)
            self.assertTrue(tk.events_ready(conn, params, now))
            conn.close()

    def test_tool_ok_shum_ne_будит(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            for i in range(19):                      # 19 × 1 = 19 < 60, count < 20
                _ev(conn, ts=now, kind="tool", uid=f"t{i}", poig=1)
            params = action.load_params(conn)
            self.assertFalse(tk.events_ready(conn, params, now))
            conn.close()

    def test_flag_off_is_v06a_behaviour(self):
        """«Выключено»: note_poignancy_ready=0 -> sum-гейт не срабатывает,
        ворота только count/max_wait (v0.6a)."""
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            db.set_meta(conn, "action_params", '{"note_poignancy_ready": 0}')
            for i in range(12):                      # 60 poignancy, count < batch
                _ev(conn, ts=now, kind="user", uid=f"u{i}", poig=5)
            params = action.load_params(conn)
            self.assertEqual(params["note_poignancy_ready"], 0)
            self.assertFalse(tk.events_ready(conn, params, now))
            # max_wait всё ещё работает
            conn2 = _fresh(td)
            conn2.close()
            self.assertTrue(tk.events_ready(conn, params, now + 1800.0))
            conn.close()

    def test_null_poignancy_legacy_safe(self):
        """NULL poignancy (легаси до миграции) -> SUM=NULL, только счётный гейт."""
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            for i in range(12):
                _ev(conn, ts=now, kind="user", uid=f"n{i}", poig=None)
            params = action.load_params(conn)
            self.assertFalse(tk.events_ready(conn, params, now))
            conn.close()

    def test_count_and_max_wait_still_work(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 10_000.0
            params = action.load_params(conn)
            for i in range(20):                      # note_batch=20
                _ev(conn, ts=now, kind="assistant", uid=f"a{i}", poig=2)
            self.assertTrue(tk.events_ready(conn, params, now))
            conn.close()


class TestMigration9(unittest.TestCase):
    def test_fresh_db_user_version_9(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            v = conn.execute("PRAGMA user_version").fetchone()[0]
            # v0.7 grounding добавил миграцию 10 (body_anchor, embodiment_log) —
            # чек-лист «миграция 9 применена» остаётся: версия не ниже 9
            self.assertGreaterEqual(v, 9)
            conn.close()

    def test_backfill_from_payload(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            import json as _json
            rows = [
                ("m1", _json.dumps({"role": "user", "content": "привет"}), 5),
                ("m2", _json.dumps({"role": "assistant", "content": "ok"}), 2),
                ("m3", _json.dumps({"role": "tool", "status": "error",
                                    "content": "tool:x status=error"}), 8),
                ("m4", _json.dumps({"role": "tool", "status": "ok",
                                    "content": "tool:x status=ok"}), 1),
                ("m5", "не json", 1),
                ("m6", None, 1),
            ]
            for uid, payload, _ in rows:
                conn.execute(
                    "INSERT INTO events(ts, source, kind, message_uid, payload_json, poignancy)"
                    " VALUES(?,?,?,?,?,NULL)",
                    (0.0, "state_db", "user", uid, payload))
            conn.commit()
            conn.executescript(db.MIGRATION_9)       # backfill ровно то, что делает migrate
            conn.commit()
            got = {r["message_uid"]: r["poignancy"] for r in
                   conn.execute("SELECT message_uid, poignancy FROM events").fetchall()}
            for uid, _, exp in rows:
                self.assertEqual(got[uid], exp, uid)
            # повторный прогон идемпотентен
            conn.executescript(db.MIGRATION_9)
            conn.commit()
            self.assertEqual(
                conn.execute("SELECT count(*) FROM events WHERE poignancy IS NULL")
                .fetchone()[0], 0)
            conn.close()


class TestQ4Wants(unittest.TestCase):
    def test_add_want_no_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            a = wants.add_want(conn, "перечитать лог guard", strength=0.4)
            b = wants.add_want(conn, "перечитать лог guard", strength=0.8)
            self.assertEqual(a, b)
            row = conn.execute("SELECT count(*) AS n, MAX(strength) AS s FROM wants").fetchone()
            self.assertEqual(row["n"], 1)
            self.assertAlmostEqual(row["s"], 0.8)
            conn.close()

    def test_reconcile_closes_on_user_event(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 1_000_000.0
            wid = wants.add_want(conn, "перечитать лог guard", strength=0.8)
            conn.execute("UPDATE wants SET ts=? WHERE id=?", (now - 100, wid))
            _ev(conn, ts=now - 50, kind="user", uid="r1",
                content="надо перечитать лог guard")
            res = wants.reconcile(conn, now=now, force=True)
            self.assertEqual(res["done"], 1)
            state = conn.execute("SELECT state FROM wants WHERE id=?", (wid,)).fetchone()[0]
            self.assertEqual(state, "done")
            conn.close()

    def test_reconcile_requires_two_tokens_and_jaccard(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 2_000_000.0
            wid = wants.add_want(conn, "проверить лог guard", strength=0.5)
            conn.execute("UPDATE wants SET ts=? WHERE id=?", (now - 100, wid))
            _ev(conn, ts=now - 50, kind="user", uid="r1", content="просто болтаем о погоде")
            res = wants.reconcile(conn, now=now, force=True)
            self.assertEqual(res["done"], 0)
            self.assertEqual(
                conn.execute("SELECT state FROM wants WHERE id=?", (wid,)).fetchone()[0],
                "open")
            # одно совпадение (только 'guard') — мало, нужно >=2
            _ev(conn, ts=now - 40, kind="user", uid="r2", content="guard")
            res = wants.reconcile(conn, now=now + 1, force=True)
            self.assertEqual(res["done"], 0)
            conn.close()

    def test_reconcile_ignores_assistant_events(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 3_000_000.0
            wid = wants.add_want(conn, "перечитать лог guard", strength=0.5)
            conn.execute("UPDATE wants SET ts=? WHERE id=?", (now - 100, wid))
            _ev(conn, ts=now - 50, kind="assistant", uid="a1",
                content="перечитать лог guard")
            res = wants.reconcile(conn, now=now, force=True)
            self.assertEqual(res["done"], 0)
            conn.close()

    def test_reconcile_expires_after_7_days(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 4_000_000.0
            wid = wants.add_want(conn, "старый намёк про формат", strength=0.5)
            conn.execute("UPDATE wants SET ts=? WHERE id=?", (now - 8 * 86400, wid))
            res = wants.reconcile(conn, now=now, force=True)
            self.assertEqual(res["expired"], 1)
            self.assertEqual(
                conn.execute("SELECT state FROM wants WHERE id=?", (wid,)).fetchone()[0],
                "expired")
            conn.close()

    def test_reconcile_interval_skip_and_force(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 5_000_000.0
            wants.add_want(conn, "что-то про дело", strength=0.5)
            res1 = wants.reconcile(conn, now=now)
            self.assertFalse(res1["skipped"])
            res2 = wants.reconcile(conn, now=now + 300)     # < 900 c
            self.assertTrue(res2["skipped"])
            res3 = wants.reconcile(conn, now=now + 901)     # >= 900 c
            self.assertFalse(res3["skipped"])
            res4 = wants.reconcile(conn, now=now + 302, force=True)
            self.assertFalse(res4["skipped"])
            conn.close()


class TestQ4NudgeCreatesWant(unittest.TestCase):
    def test_nudge_creates_single_want(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _fresh(td)
            now = 1_000_000.0
            memory.record_thought(conn, "человек пришёл поболтать про общение в чате",
                                  poignancy=3.0)
            conn.execute("UPDATE thoughts SET ts=? WHERE id=1", (now - 1000,))
            # top drive = connection, энергия есть -> nudge
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (now, 20.0, 0.0))
            for name, val in (("connection", 0.95), ("curiosity", 0.05),
                              ("coherence", 0.05), ("rest", 0.05),
                              ("continuity", 0.05)):
                conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until)"
                             " VALUES(?,?,?,?,NULL)", (now, name, val, val))
            conn.commit()
            out = loop.run_once(conn, now=now, dt=0.0, has_events=True)
            self.assertEqual(out["action"], "nudge", out)
            self.assertIsNotNone(out["detail"])
            nid = out["detail"]
            wrows = conn.execute("SELECT id, text, strength, state FROM wants").fetchall()
            self.assertEqual(len(wrows), 1)
            nrow = conn.execute("SELECT what, urgency FROM nudges WHERE id=?", (nid,)).fetchone()
            self.assertEqual(wrows[0]["text"], nrow["what"])
            self.assertEqual(wrows[0]["state"], "open")
            self.assertGreater(wrows[0]["strength"], 0.0)
            # повторить run_once с тем же теперь — want не задваивается
            loop.run_once(conn, now=now + 5, dt=0.0, has_events=True)
            self.assertEqual(conn.execute("SELECT count(*) FROM wants").fetchone()[0], 1)
            conn.close()


if __name__ == "__main__":
    unittest.main()
