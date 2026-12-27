"""test_loop.py — оборот thought-loop на эвристиках."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from homunculus import db, loop, memory


class TestLoop(unittest.TestCase):
    def test_note_takes_events_and_marks_processed(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            for i, txt in enumerate(["коллега спросил про гомункула", "коллега прислал вердикт"]):
                conn.execute(
                    "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                    " VALUES(?,?,?,?,?,0)",
                    (time.time() + i, "state_db", "user", f"uid-{i}",
                     json.dumps({"role": "user", "content": txt}, ensure_ascii=False)))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            out = loop.run_once(conn, now=time.time(), dt=0.0, has_events=True)
            self.assertEqual(out["action"], "note", out)
            self.assertTrue(out["detail"]["written"])
            row = conn.execute("SELECT text FROM thoughts ORDER BY id DESC LIMIT 1").fetchone()
            self.assertIn("коллега спросил про гомункула", row["text"])
            left = conn.execute("SELECT count(*) FROM events WHERE processed=0").fetchone()[0]
            self.assertEqual(left, 0)
            conn.close()

    def test_second_run_same_events_is_silence(self):
        """События обработаны, драйв разряжен -> повторный оборот = silence;
        новые события снова дают note (v0.2: драйв уходит на кулдаун в settle).
        v0.3: одно событие ждёт пачку note_batch или note_max_wait_s — здесь
        ставим старое событие, чтобы сработал порог ожидания."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time() - 3600, "state_db", "user", "u1",
                 json.dumps({"role": "user", "content": "Тест"})))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            o1 = loop.run_once(conn, now=time.time(), dt=0.0)
            self.assertEqual(o1["action"], "note")
            self.assertTrue(o1["detail"]["written"])
            o2 = loop.run_once(conn, now=time.time(), dt=0.0)
            self.assertEqual(o2["action"], "silence", o2)
            # кулдаун curiosity = 0.5 ч; через час — снова можно, и событие новое
            conn.execute(
                "INSERT INTO events(ts, source, kind, message_uid, payload_json, processed)"
                " VALUES(?,?,?,?,?,0)",
                (time.time(), "state_db", "user", "u2",
                 json.dumps({"role": "user", "content": "Второе событие"})))
            conn.commit()
            o3 = loop.run_once(conn, now=time.time() + 3600, dt=1.0)
            self.assertEqual(o3["action"], "note", o3)
            self.assertTrue(o3["detail"]["written"])
            self.assertEqual(memory.recall(conn, "тест", k=5).__len__() >= 1, True)
            conn.close()

    def test_run_once_accepts_epoch_zero_now(self):
        """v0.5.4 (ревизия z): now=0.0 (эпоха) — валидное значение, его нельзя
        молча подменять на time.time(): `now or time.time()` именно это и
        делал, ломая детерминированные прогоны с фиксированными часами."""
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            out = loop.run_once(conn, now=0.0, dt=0.0, has_events=False)
            self.assertEqual(out["action"], "silence", out)
            row = conn.execute(
                "SELECT ts FROM tick_log ORDER BY id DESC LIMIT 1").fetchone()
            self.assertAlmostEqual(row["ts"], 0.0, places=3)
            conn.close()


if __name__ == "__main__":
    unittest.main()
