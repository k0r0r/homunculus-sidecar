"""Тесты observation-демона (state.db -> events). Запуск: python3 -m unittest observe/test_observe.py -v"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "core"))

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("obs_daemon", str(HERE / "observe.py"))
observe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(observe)

from homunculus import db as cdb  # noqa: E402


def make_state_db(path: str) -> None:
    c = sqlite3.connect(path)
    c.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, role TEXT, content TEXT, tool_name TEXT,
            timestamp REAL, message_uid TEXT, active INTEGER DEFAULT 1,
            compacted INTEGER DEFAULT 0, tool_calls TEXT
        );
        """
    )
    c.executemany(
        "INSERT INTO messages(session_id, role, content, tool_name, timestamp, message_uid, active, compacted) "
        "VALUES(?,?,?,?,?,?,?,?)",
        [
            ("s1", "user", "привет", None, 100.0, "u1", 1, 0),
            ("s1", "assistant", "ответ", None, 101.0, "u2", 1, 0),
            ("s1", "assistant", "сжатый", None, 102.0, "u3", 0, 1),  # inactive -> пропуск
            ("s1", "tool", "вывод", "terminal", 103.0, "u4", 1, 0),
        ],
    )
    c.commit()
    c.close()


class TestObserve(unittest.TestCase):
    def test_poll_and_dedupe(self):
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            state = observe.open_state_ro(sdb)
            cortex = cdb.connect(cdbp)

            r1 = observe.poll_once(state, cortex, 100)
            self.assertEqual(r1["read"], 3)  # inactive строка пропущена
            self.assertEqual(r1["inserted"], 3)
            self.assertEqual(r1["cursor"], 4)

            # повтор с откатом курсора -> дедуп по message_uid
            cdb.set_cursor(cortex, "state_db_msg_id", 0)
            r2 = observe.poll_once(state, cortex, 100)
            self.assertEqual(r2["inserted"], 0)
            self.assertEqual(r2["skipped"], 3)

            n = cortex.execute("SELECT count(*) FROM events").fetchone()[0]
            self.assertEqual(n, 3)
            kinds = dict(cortex.execute("SELECT kind, count(*) FROM events GROUP BY kind").fetchall())
            self.assertEqual(kinds["user"], 1)
            self.assertEqual(kinds["tool"], 1)

            ev = cortex.execute("SELECT payload_json FROM events WHERE kind='tool'").fetchone()[0]
            payload = json.loads(ev)
            self.assertEqual(payload["tool_name"], "terminal")
            # v0.3.2: сырой вывод tool не идёт в события — только строка сводки
            self.assertEqual(payload["content"], "tool:terminal status=ok size=10")
            self.assertEqual(payload["status"], "ok")
            self.assertTrue(payload["raw_omitted"])

    def test_tool_payload_is_summary_not_raw(self):
        """v0.3.2 (решение Тохи): tool → tool:<имя> status=<ok|error> size=<байт>,
        сырой вывод не попадает в события (ни в 5000-байтный, ни в ошибки)."""
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            c = sqlite3.connect(sdb)
            c.executemany(
                "INSERT INTO messages(session_id, role, content, tool_name, timestamp,"
                " message_uid, active, compacted) VALUES(?,?,?,?,?,?,?,?)",
                [("s1", "tool", "x" * 5000 + "\nSECRET-RAW-BODY", "terminal", 104.0, "u5", 1, 0),
                 ("s1", "tool", json.dumps({"error": "boom"}), "write_file", 105.0, "u6", 1, 0),
                 ("s1", "tool", json.dumps({"exit_code": 2, "output": "fail"}), "terminal", 106.0, "u7", 1, 0)])
            c.commit()
            c.close()
            state = observe.open_state_ro(sdb)
            cortex = cdb.connect(cdbp)
            observe.poll_once(state, cortex, 100)
            payloads = [json.loads(r[0]) for r in cortex.execute(
                "SELECT payload_json FROM events WHERE kind='tool' ORDER BY id").fetchall()]
            self.assertEqual(len(payloads), 4)
            big = [p for p in payloads if p["size"] >= 5000][0]
            self.assertEqual(big["status"], "ok")
            self.assertNotIn("SECRET-RAW-BODY", big["content"])
            self.assertIn("tool:terminal status=ok size=", big["content"])
            errs = [p for p in payloads if p["status"] == "error"]
            self.assertEqual(len(errs), 2)                       # error-json + exit_code=2
            self.assertIn("boom", errs[0]["content"])
            self.assertTrue(all(p["content"].startswith("tool:") for p in payloads))

    def test_poignancy_by_role(self):
        """v0.6b (Q2): observe пишет poignancy — user=5, assistant=2,
        tool ok=1, tool error=8."""
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            c = sqlite3.connect(sdb)
            c.executemany(
                "INSERT INTO messages(session_id, role, content, tool_name, timestamp,"
                " message_uid, active, compacted) VALUES(?,?,?,?,?,?,?,?)",
                [("s1", "tool", json.dumps({"error": "boom"}), "terminal", 104.0, "p1", 1, 0)])
            c.commit()
            c.close()
            state = observe.open_state_ro(sdb)
            cortex = cdb.connect(cdbp)
            observe.poll_once(state, cortex, 100)
            got = {r["message_uid"]: r["poignancy"] for r in cortex.execute(
                "SELECT message_uid, poignancy FROM events").fetchall()}
            self.assertEqual(got["u1"], 5)    # user
            self.assertEqual(got["u2"], 2)    # assistant
            self.assertEqual(got["u4"], 1)    # tool ok («вывод»)
            self.assertEqual(got["p1"], 8)    # tool error (json error)

    def test_init_cursor_skips_history(self):
        """Первый запуск: курсор на MAX(id) -> история не затягивается в events."""
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            state = observe.open_state_ro(sdb)
            cortex = cdb.connect(cdbp)

            new = observe.init_cursor(state, cortex)
            self.assertEqual(new, 4)  # MAX(id) всей таблицы, включая inactive

            r = observe.poll_once(state, cortex, 100)
            self.assertEqual(r["read"], 0)  # старое не взяли
            self.assertEqual(cortex.execute("SELECT count(*) FROM events").fetchone()[0], 0)

    def test_since_cursor_takes_only_newer(self):
        """--since: курсор на MAX(id) старше метки, новее — забираем."""
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            state = observe.open_state_ro(sdb)
            cortex = cdb.connect(cdbp)

            new = observe.init_cursor(state, cortex, since_ts=102.5)
            self.assertEqual(new, 3)  # id3 ts=102.0 < 102.5
            r = observe.poll_once(state, cortex, 100)
            self.assertEqual(r["read"], 1)   # только id4 (ts=103)
            self.assertEqual(r["inserted"], 1)
            self.assertEqual(r["cursor"], 4)

    def test_main_init_cursor_flag(self):
        """CLI: --init-cursor печатает JSON и выходит, не полля историю."""
        import io, contextlib
        with tempfile.TemporaryDirectory() as td:
            sdb = str(Path(td) / "state.db")
            cdbp = str(Path(td) / "cortex.db")
            make_state_db(sdb)
            buf = io.StringIO()
            import sys as _sys
            old = _sys.argv
            _sys.argv = ["observe.py", "--state-db", sdb, "--cortex-db", cdbp, "--init-cursor"]
            try:
                with contextlib.redirect_stdout(buf):
                    rc = observe.main()
            finally:
                _sys.argv = old
            self.assertEqual(rc, 0)
            self.assertIn('"cursor_init": 4', buf.getvalue())

    def test_run_loop_survives_errors(self):
        """Ошибка poll_once не должна убивать демона: исключение ловится, бэкофф растёт."""
        calls = {"n": 0}
        slept = []
        logs = []

        def flaky_poll(state, cortex, limit):
            calls["n"] += 1
            if calls["n"] in (1, 2):
                raise sqlite3.OperationalError("database is locked")
            return {"read": 0, "inserted": 0, "skipped": 0, "cursor": 0}

        errs = observe.run_loop(
            None, None, 100, interval=1.0, max_iterations=4,
            sleep=slept.append, poll=flaky_poll, log=logs.append)

        self.assertEqual(errs, 2)
        self.assertEqual(calls["n"], 4)
        self.assertEqual(len(logs), 2)
        self.assertIn("database is locked", logs[0])
        # бэкофф: 1 -> 2 -> 4, успех сбрасывает до интервала
        self.assertEqual(slept, [2.0, 4.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
