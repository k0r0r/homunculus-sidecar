"""tests package — bootstrap пути импорта (v0.5.4, ревизия z, 28.12.2026).

unittest загружает пакет tests ДО тест-модулей, поэтому достаточно один раз
поставить core/ в sys.path здесь — вместо копии вставки в каждом файле
(раньше путь добавлял только test_core.py, и README-команда
`python3 -m unittest discover -s core/tests` из корня репозитория падала
с ModuleNotFoundError: No module named 'homunculus').
Запуск из core/ продолжает работать: путь уже в sys.path, insert(0, ...) безвреден.
"""
import sys as _sys
from pathlib import Path as _Path

_CORE = str(_Path(__file__).resolve().parents[1])
if _CORE not in _sys.path:
    _sys.path.insert(0, _CORE)
