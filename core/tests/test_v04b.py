"""test_v04b.py — v0.4b (27.12.2026): живые убеждения + dream/эмбеддинги.

Решения владельца (коллега, 27.12.2026):
  * belief: LLM kind='belief' по top-k свежих мыслей/рефлексий, обязательные
    evidence_ids, гейт no_events + urgency >= 0.6 (в action.py), дедуп по
    similarity (повтор -> confidence+, противоречие -> state), цена 1 ед. (meta);
  * episodes/dream: эмбеддинги (qwen3-embedding:4b) ТОЛЬКО во сне, keep_alive
    по дефолту (5 мин, выгрузка), 0 ед. энергии, телеметрия embed_calls;
  * в бодрствовании recall остаётся лексическим.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from homunculus import beliefs, db, dream, embeddings, llm, loop
from homunculus import tick as tk


def _db(td):
    conn = db.connect(os.path.join(td, "c.db"))
    db.set_meta(conn, "llm_params", json.dumps({"enabled": True}))
    return conn


def _thought(conn, text, poignancy=5.0, ts=1000.0):
    conn.execute(
        "INSERT INTO thoughts(ts, text, motive, depth, poignancy, source, llm) "
        "VALUES(?,?,?,?,?,?,?)", (ts, text, "drive:curiosity", 0, poignancy, "llm", 1))
    conn.commit()
    return conn.execute("SELECT MAX(id) FROM thoughts").fetchone()[0]


class _FakeResp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestEmbeddings(unittest.TestCase):
    def test_pack_unpack_cosine(self):
        v = [1.0, 0.0, -1.0]
        b = embeddings.pack(v)
        self.assertEqual(len(embeddings.unpack(b)), 3)
        self.assertAlmostEqual(embeddings.cosine([1, 0], [1, 0]), 1.0, places=6)
        self.assertAlmostEqual(embeddings.cosine([1, 0], [0, 1]), 0.0, places=6)
        self.assertEqual(embeddings.cosine([], [1]), 0.0)

    def test_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            self.assertIsNone(embeddings.embed(conn, ["текст"]))
            conn.close()

    def test_embed_calls_ollama_and_logs(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "embed_params",
                        json.dumps({"enabled": True, "base_url": "http://x:11434"}))
            with mock.patch.object(embeddings.urllib.request, "urlopen",
                                   return_value=_FakeResp({"embeddings": [[0.5, 0.5], [0.2, 0.8]]})):
                got = embeddings.embed(conn, ["a", "b"], kind="dream")
            self.assertEqual(len(got), 2)
            row = conn.execute("SELECT ok, dim, kind FROM embed_calls").fetchone()
            self.assertEqual((row["ok"], row["dim"], row["kind"]), (1, 2, "dream"))
            conn.close()

    def test_embed_error_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "embed_params", json.dumps({"enabled": True}))
            with mock.patch.object(embeddings.urllib.request, "urlopen",
                                   side_effect=OSError("refused")):
                self.assertIsNone(embeddings.embed(conn, ["a"]))
            row = conn.execute("SELECT ok FROM embed_calls").fetchone()
            self.assertEqual(row["ok"], 0)
            conn.close()


class TestBeliefs(unittest.TestCase):
    def test_new_belief_with_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Я люблю наблюдать за логами.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я чувствую себя спокойно, когда всё логично.",
                                                 {"prompt_tokens": 9, "response_tokens": 12})):
                res = beliefs.form(conn, now=2000.0)
            self.assertTrue(res["written"])
            self.assertEqual(res["action"], "new")
            row = conn.execute("SELECT text, state, evidence_ids FROM beliefs").fetchone()
            self.assertEqual(row["state"], "active")
            self.assertIn("t:", row["evidence_ids"])
            conn.close()

    def test_repeat_raises_confidence(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Логика важна.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я уважаю точность в вычислениях.",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                beliefs.form(conn, now=2000.0)
                conn.execute("UPDATE beliefs SET confidence=0.5")
                conn.commit()
                res2 = beliefs.form(conn, now=2100.0)
            self.assertEqual(res2["action"], "reinforced")
            conf = conn.execute("SELECT confidence FROM beliefs").fetchone()[0]
            self.assertAlmostEqual(conf, 0.6, places=6)
            conn.close()

    def test_contradiction_supersedes(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Мне нравится, что меня не слышат.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я не люблю, когда меня не слышат.",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                beliefs.form(conn, now=2000.0)
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я люблю, когда меня не слышат.",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2100.0)
            self.assertEqual(res["action"], "new")
            self.assertIsNotNone(res["superseded"])
            states = dict(conn.execute("SELECT id, state FROM beliefs").fetchall())
            self.assertEqual(states[res["superseded"]], "superseded")
            self.assertEqual(states[res["id"]], "active")
            conn.close()

    def test_nothing_new_is_not_written(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Мысль.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("нечего добавить", {"prompt_tokens": 5,
                                                                     "response_tokens": 3})):
                res = beliefs.form(conn, now=2000.0)
            self.assertFalse(res["written"])
            self.assertEqual(res["reason"], "nothing_new")
            self.assertEqual(conn.execute("SELECT count(*) FROM beliefs").fetchone()[0], 0)
            conn.close()

    def test_no_sources_no_belief(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self.assertIsNone(beliefs.form(conn, now=2000.0))
            conn.close()


class TestDream(unittest.TestCase):
    def _seed(self, conn, n=3):
        for i in range(n):
            _thought(conn, f"мысль номер {i}", ts=1000.0 + i)

    def test_episodes_created_and_embed_only_via_dream(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn, 3)
            with mock.patch.object(dream.embeddings, "embed",
                                   return_value=[[1.0, 0.0]]) as em:
                res = dream.dream(conn, now=5000.0)
            self.assertEqual(res["episodes_made"], 1)
            self.assertEqual(em.call_count, 1)
            row = conn.execute("SELECT summary, embedding, importance FROM episodes").fetchone()
            self.assertIn("мысль номер 0", row["summary"])
            self.assertIsNotNone(row["embedding"])
            self.assertEqual(conn.execute("SELECT count(*) FROM embed_calls").fetchone()[0], 0)
            conn.close()

    def test_consolidate_similar_episodes(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn, 2)
            with mock.patch.object(dream.embeddings, "embed", return_value=[[1.0, 0.0]]):
                dream.dream(conn, now=5000.0)
            self._seed_more(conn, 3)
            with mock.patch.object(dream.embeddings, "embed", return_value=[[0.99, 0.05]]):
                res = dream.dream(conn, now=5100.0)
            self.assertEqual(res["consolidated"], 1)
            self.assertEqual(conn.execute("SELECT count(*) FROM semantic").fetchone()[0], 1)
            self.assertEqual(conn.execute(
                "SELECT count(*) FROM episodes WHERE dissolved=1").fetchone()[0], 2)
            conn.close()

    def _seed_more(self, conn, n):
        for i in range(n):
            _thought(conn, f"ещё мысль {i}", ts=1010.0 + i)

    def test_phi_dissolves_old_orphan(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn, 2)
            # эпизод 1: вектор [1,0], старое время
            with mock.patch.object(dream.embeddings, "embed", return_value=[[1.0, 0.0]]):
                dream.dream(conn, now=100.0)
            conn.execute("UPDATE episodes SET ts=? WHERE id=1", (100.0,))
            conn.commit()
            self._seed_more(conn, 2)
            # эпизод 2: [0,1] — другой; свежий
            with mock.patch.object(dream.embeddings, "embed", return_value=[[0.0, 1.0]]):
                dream.dream(conn, now=3 * 86400.0)
            row = conn.execute("SELECT count(*) FROM semantic").fetchone()[0]
            self.assertGreaterEqual(row, 1)
            conn.close()

    def test_nostalgia_returns_old_episode(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn, 1)
            with mock.patch.object(dream.embeddings, "embed", return_value=[[1.0, 0.0]]):
                dream.dream(conn, now=100.0)
            conn.execute("UPDATE episodes SET ts=?", (100.0,))
            conn.commit()
            res = dream.dream(conn, now=3 * 86400.0)
            self.assertIsNotNone(res["nostalgia"])
            self.assertEqual(res["nostalgia"]["id"], 1)
            conn.close()

    def test_loop_belief_branch(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Я замечаю, что порядок успокаивает.")
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (1000.0, 20.0, 0.0))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until) "
                         "VALUES(?,?,?,?,NULL)", (1000.0, "coherence", 0.9, 0.9))
            conn.commit()
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Порядок делает меня увереннее.",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                out = loop.run_once(conn, now=1000.0, dt=0.0, has_events=False)
            self.assertEqual(out["action"], "belief")
            self.assertTrue(out["detail"]["written"])
            conn.close()


if __name__ == "__main__":
    unittest.main()
