"""events.py — значимость события (poignancy) для очереди входа (v0.6b, Q2).

Скоринг по роли сообщения (решение 27.12.2026, реализовано 29.12.2026):
    user      -> 5   голос владельца — всегда значим
    tool      -> 8 если status=error, иначе 1   (шум инструментов дешёвый)
    assistant -> 2   собственное поведение агента
    прочее    -> 1

Зачем: ворота note были только count (note_batch) / max_wait — одиночное
важное сообщение ждало полную пачку. Сумма poignancy в очереди даёт
«значимость набралась» (note_poignancy_ready, default 60 = 30 × avg 2.0),
не дробя пачку на note из 1 события. Гейт остаётся чистой функцией
очереди (SQL), поведение при note_poignancy_ready=0 = v0.6a.
"""
from __future__ import annotations


def event_poignancy(role: str | None, status: str | None = None) -> int:
    role = (role or "").strip().lower()
    if role == "user":
        return 5
    if role == "tool":
        return 8 if (status or "").strip().lower() == "error" else 1
    if role == "assistant":
        return 2
    return 1
