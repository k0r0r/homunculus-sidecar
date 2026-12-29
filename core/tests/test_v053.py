"""test_v053.py — v0.5.3 (Дональд 27.12.2026): срез event_lines[:8] -> [:16].

Потолок событий/ч = (реген / llm_cost) * events_per_thought, но промпт резал
строки до 8 — events_per_thought 10/12 в промпт не попадал. Тест ловит это.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from homunculus import db, llm


class TestEventLinesCap(unittest.TestCase):
    def test_ten_event_lines_reach_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            conn = db.connect(os.path.join(td, "c.db"))
            db.set_meta(conn, "llm_params", json.dumps({"enabled": True}))
            lines = [f"user: событие номер {i}" for i in range(1, 13)]
            with mock.patch.object(llm, "_post_chat",
                                   return_value=("мысль\nЗначимость: 5",
                                                 {"prompt_tokens": 10,
                                                  "response_tokens": 5})) as pc:
                llm.generate_thought(conn, lines)
            prompt = pc.call_args[0][2]
            self.assertIn("10. user: событие номер 10", prompt)
            self.assertIn("12. user: событие номер 12", prompt)
            conn.close()


if __name__ == "__main__":
    unittest.main()
