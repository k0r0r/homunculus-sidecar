"""embeddings.py — эмбеддинги для фаз dream/консолидации (Ollama /api/embed).

Решение владельца (27.12.2026):
  * в бодрствовании (note) recall остаётся ЛЕКСИЧЕСКИМ — модель эмбеддингов
    не подгружается (3.4 ГБ VRAM гонять каждые 20 минут не надо);
  * эмбеддинги считаются ТОЛЬКО в dream (консолидация: episodes -> semantic,
    phi, ностальгия), там холодный старт 7 с не мешает;
  * keep_alive по умолчанию НЕ задаём -> Ollama держит модель 5 мин и сама
    выгружает, освобождая VRAM для основной LLM;
  * цена 0 ед. энергии: в llm_calls не пишем (бюджет мысли не ломаем),
    телеметрия — таблица embed_calls (миграция 7).

Параметры — meta.embed_params (JSON): enabled, base_url, model, timeout_s,
keep_alive (None = дефолт Ollama).
"""
from __future__ import annotations

import json
import math
import struct
import time
import urllib.request

DEFAULT_EMBED_PARAMS = {
    # дефолт выключено (как llm.enabled): включение — meta.embed_params {"enabled": true},
    # иначе тесты/soak в чужом окружении полезли бы в сеть за эмбеддингами
    "enabled": False,
    "base_url": "http://127.0.0.1:11434",
    "model": "qwen3-embedding:4b",
    "timeout_s": 30.0,
    "keep_alive": None,      # None -> дефолт Ollama (5m); "5m" тоже ок
}


def load_params(conn=None) -> dict:
    p = dict(DEFAULT_EMBED_PARAMS)
    if conn is None:
        return p
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='embed_params'").fetchone()
        if row:
            p.update(json.loads(row["value"]) or {})
    except Exception:
        pass
    return p


def pack(vec: list[float]) -> bytes:
    """float64 -> BLOB (float32): 4096 dim * 4 = 16 КБ на вектор."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob) -> list[float]:
    if not blob:
        return []
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob[:n * 4]))


def cosine(a, b) -> float:
    """Косинус двух векторов (0.0 при пустом/нулевом)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def _log_call(conn, kind: str, ok: bool, latency_ms: int,
              dim: int | None = None, error: str | None = None) -> None:
    if conn is None:
        return
    try:
        conn.execute(
            "INSERT INTO embed_calls(ts, kind, ok, latency_ms, dim, error) "
            "VALUES(?,?,?,?,?,?)",
            (time.time(), kind, 1 if ok else 0, int(latency_ms), dim,
             (error or "")[:300] or None))
        conn.commit()
    except Exception:
        pass


def embed(conn, texts: list[str], *, kind: str = "dream") -> list[list[float]] | None:
    """POST {base_url}/api/embed -> список векторов | None (никогда не бросает)."""
    p = load_params(conn)
    if not p.get("enabled"):
        return None
    texts = [str(t or "")[:4000] for t in texts]
    if not texts:
        return None
    t0 = time.time()
    try:
        url = str(p.get("base_url", "")).rstrip("/") + "/api/embed"
        body = {"model": p.get("model"), "input": texts}
        if p.get("keep_alive") is not None:
            ka = p["keep_alive"]
            if isinstance(ka, str) and ka.strip().lstrip("+-").isdigit():
                ka = int(ka.strip())
            body["keep_alive"] = ka
        req = urllib.request.Request(
            url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=float(p.get("timeout_s", 30.0))) as resp:
            j = json.loads(resp.read())
        embs = j.get("embeddings")
        if not embs:
            _log_call(conn, kind, False, int((time.time() - t0) * 1000),
                      error="no_embeddings")
            return None
        _log_call(conn, kind, True, int((time.time() - t0) * 1000), dim=len(embs[0]))
        return embs
    except Exception as e:                                  # noqa: BLE001
        _log_call(conn, kind, False, int((time.time() - t0) * 1000),
                  error=f"{type(e).__name__}: {e}")
        return None
