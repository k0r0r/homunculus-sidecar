"""test_v05.py — v0.5 (28.12.2026): LLM «Отношение» для beliefs, episodes/semantic
в recall, лимит активных убеждений (dormant).

Спека (27.12.2026):
  1. generate_belief получает top-3 active (`#12: text`) и просит строку
     «Отношение: новое | повтор <id> | противоречие <id>»; при валидном id
     верим ей, без строки/id — лексическая эвристика (fallback);
  2. episodes (dissolved=0) и semantic — кандидаты recall (ref ep:/sem:),
     флаги include_episodes/include_semantic, semantic_importance 6.0;
  3. max_active_hard: активных больше — самые слабые (confidence↑, старее)
     -> state='dormant', исключены из дедуп-скана и top-3 промпта.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from unittest import mock

from homunculus import beliefs, db, llm, memory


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


def _belief(conn, text, conf=0.5, ts=1000.0):
    conn.execute(
        "INSERT INTO beliefs(ts, text, confidence, centrality, rigidity, state, "
        " updated_ts) VALUES(?,?,?,?,?,?,?)",
        (ts, text, conf, 0.5, 0.5, "active", ts))
    conn.commit()
    return conn.execute("SELECT MAX(id) FROM beliefs").fetchone()[0]


class TestSplitRelation(unittest.TestCase):
    def test_repeat_with_id(self):
        clean, kind, rid = llm.split_relation("Мысль о деле.\nОтношение: повтор 12")
        self.assertEqual(clean, "Мысль о деле.")
        self.assertEqual((kind, rid), ("повтор", 12))

    def test_new_without_id(self):
        clean, kind, rid = llm.split_relation("Мысль.\nОтношение: новое")
        self.assertEqual(clean, "Мысль.")
        self.assertEqual((kind, rid), ("новое", None))

    def test_contradiction_hash(self):
        _c, kind, rid = llm.split_relation("Мысль.\nОтношение: противоречие #7")
        self.assertEqual((kind, rid), ("противоречие", 7))

    def test_absent(self):
        clean, kind, rid = llm.split_relation("Мысль без строки отношения.")
        self.assertEqual(clean, "Мысль без строки отношения.")
        self.assertEqual((kind, rid), (None, None))

    def test_word_inside_thought_kept(self):
        """«отношение» внутри мысли — не служебная строка, не вырезаем."""
        text = "Я изменил отношение к этому делу."
        clean, kind, rid = llm.split_relation(text)
        self.assertEqual(clean, text)
        self.assertIsNone(kind)


class TestGenerateBeliefPrompt(unittest.TestCase):
    def test_existing_ids_in_prompt_and_relation_parsed(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я уважаю точность.\nОтношение: повтор 5",
                                                 {"prompt_tokens": 10,
                                                  "response_tokens": 12})) as pc:
                res = llm.generate_belief(conn, ["мысль о точности"],
                                          existing=[(5, "точность важна")])
            prompt = pc.call_args[0][2]
            self.assertIn("#5: точность важна", prompt)
            self.assertIn("Отношение", prompt)
            self.assertEqual(res["text"], "Я уважаю точность.")
            self.assertEqual(res["relation"], "повтор")
            self.assertEqual(res["relation_id"], 5)
            conn.close()


class TestBeliefRelation(unittest.TestCase):
    def test_repeat_by_relation_reinforces(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Точность в важных вещах.")
            bid = _belief(conn, "Я уважаю точность в важных вещах.", conf=0.5)
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Совсем другой текст про порядок.\n"
                                                 f"Отношение: повтор {bid}",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "reinforced")
            self.assertEqual(res["id"], bid)
            self.assertEqual(res["via"], "llm_relation")
            conf = conn.execute("SELECT confidence FROM beliefs WHERE id=?", (bid,)).fetchone()[0]
            self.assertAlmostEqual(conf, 0.6, places=6)
            conn.close()

    def test_contradiction_by_relation(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Я люблю, когда меня не слышат.")
            bid = _belief(conn, "Я люблю, когда меня не слышат.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я не люблю, когда меня не слышат.\n"
                                                 f"Отношение: противоречие {bid}",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "new")
            self.assertEqual(res["superseded"], bid)
            states = dict(conn.execute("SELECT id, state FROM beliefs").fetchall())
            self.assertEqual(states[bid], "superseded")
            self.assertEqual(states[res["id"]], "active")
            conn.close()

    def test_new_relation_still_checked_by_similarity(self):
        """v0.5.1 (P2-1): «новое» от модели при точном дубле (sim=1.0) -> reinforce.

        Железный сигнал similarity важнее слова модели: иначе active 1->2 дубль.
        """
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Одно и то же.")
            bid = _belief(conn, "Я уверен в этом утверждении.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я уверен в этом утверждении.\n"
                                                 "Отношение: новое",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "reinforced")
            self.assertEqual(res["id"], bid)
            self.assertEqual(res["via"], "llm_new_similarity")
            self.assertEqual(conn.execute(
                "SELECT count(*) FROM beliefs WHERE state='active'").fetchone()[0], 1)
            conn.close()

    def test_new_relation_near_band_half_step(self):
        """v0.5.1: «новое», но sim в band 0.60-0.80 -> reinforce полшага (+0.05)."""
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Точность в работе.")
            bid = _belief(conn, "Я уважаю точность в вычислениях.", conf=0.5)
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я уважаю точность в работе.\n"
                                                 "Отношение: новое",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "reinforced")
            self.assertTrue(res["near"])
            self.assertEqual(res["id"], bid)
            conf = conn.execute("SELECT confidence FROM beliefs WHERE id=?", (bid,)).fetchone()[0]
            self.assertAlmostEqual(conf, 0.55, places=6)
            conn.close()

    def test_no_relation_falls_back_to_heuristic(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Точность важна.")
            bid = _belief(conn, "Я уважаю точность в вычислениях.")
            # без строки отношения, текст близкий -> эвристика
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Я уважаю точность в вычислениях!",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "reinforced")
            self.assertEqual(res["id"], bid)
            self.assertEqual(res["via"], "heuristic")
            conn.close()

    def test_unknown_relation_id_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Точность важна.")
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Совсем новое убеждение про сон.\n"
                                                 "Отношение: повтор 999",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertEqual(res["action"], "new")
            self.assertEqual(conn.execute("SELECT count(*) FROM beliefs").fetchone()[0], 1)
            conn.close()


class TestMaxActive(unittest.TestCase):
    def test_hard_limit_moves_weakest_to_dormant(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Мысль для нового убеждения.")
            db.set_meta(conn, "belief_params", json.dumps({"max_active_hard": 1}))
            first = _belief(conn, "Слабое первое убеждение про порядок.", conf=0.4)
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Луна влияет на приливы океана.\n"
                                                 "Отношение: новое",
                                                 {"prompt_tokens": 9, "response_tokens": 9})):
                res = beliefs.form(conn, now=2000.0)
            self.assertTrue(res["written"])
            self.assertEqual(res.get("dormant"), 1)
            st = dict(conn.execute("SELECT id, state FROM beliefs").fetchall())
            self.assertEqual(st[first], "dormant")
            self.assertEqual(st[res["id"]], "active")
            conn.close()

    def test_dormant_not_in_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            _thought(conn, "Мысль.")
            b1 = _belief(conn, "Спящее убеждение про сон.")
            conn.execute("UPDATE beliefs SET state='dormant' WHERE id=?", (b1,))
            conn.commit()
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("Новое убеждение.", {"prompt_tokens": 9,
                                                                      "response_tokens": 9})) as pc:
                beliefs.form(conn, now=2000.0)
            prompt = pc.call_args[0][2]
            self.assertNotIn(f"#{b1}:", prompt)
            conn.close()


class TestRecallEpisodes(unittest.TestCase):
    def _seed(self, conn):
        conn.execute("INSERT INTO episodes(ts, summary, importance, dissolved) "
                     "VALUES(?,?,?,0)", (1000.0, "эпизод про перезагрузку сервера", 7.0))
        conn.execute("INSERT INTO semantic(ts, fact, source_ids) VALUES(?,?,?)",
                     (1000.0, "семантический факт про память", "ep:1"))
        conn.commit()

    def test_episodes_and_semantic_in_recall(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn)
            res = memory.recall(conn, "перезагрузку сервера", k=10, now=1000.0)
            kinds = {r["kind"] for r in res}
            self.assertIn("episode", kinds)
            self.assertIn("semantic", kinds)
            self.assertTrue(all(r["ref"].startswith(("ep:", "sem:", "t:", "r:"))
                                for r in res))
            sem = [r for r in res if r["kind"] == "semantic"][0]
            self.assertEqual(sem["poignancy"], 6.0)
            conn.close()

    def test_flags_disable(self):
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            self._seed(conn)
            db.set_meta(conn, "memory_params",
                        json.dumps({"include_episodes": False,
                                    "include_semantic": False}))
            res = memory.recall(conn, "перезагрузку сервера", k=10, now=1000.0)
            self.assertEqual(res, [])
            conn.close()


class TestDueStarvation(unittest.TestCase):
    """v0.5.2 (живой прогон 27.12.2026): due-рефлексия не должна голодать.

    Пока trigger <= 0 и энергии < rcost (5), note по 2 ед. съедает всё, что
    капает (реген 0.167/мин) — due не наступает никогда. Фикс: при назревшей
    due и нехватке энергии тик идёт в silence(due_pending:save_energy) и копит.
    """

    def test_due_blocks_spend_and_waits_for_energy(self):
        from homunculus import tick as tick_mod
        with tempfile.TemporaryDirectory() as td:
            conn = _db(td)
            memory.record_thought(conn, "мысль, накопившая значимость")
            db.set_meta(conn, "importance_trigger", "0")
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 2.0, 0.0))
            conn.execute("INSERT INTO drives(ts, name, value, urgency, cooldown_until)"
                         " VALUES(?,?,?,?,NULL)", (time.time(), "curiosity", 0.9, 0.9))
            conn.commit()
            dec = tick_mod.tick(conn, now=1000.0, dt=0.0, has_events=True)
            self.assertEqual(dec.action, "silence", dec)
            self.assertEqual(dec.reason, "due_pending:save_energy")

            # энергии хватило -> due-рефлексия берёт ход
            conn.execute("INSERT INTO energy(ts, reserve, bank) VALUES(?,?,?)",
                         (time.time(), 5.0, 0.0))
            conn.commit()
            dec2 = tick_mod.tick(conn, now=1001.0, dt=0.0, has_events=True)
            self.assertEqual(dec2.action, "reflect", dec2)
            self.assertEqual(dec2.reason, "due:importance_trigger")
            conn.close()


if __name__ == "__main__":
    unittest.main()
