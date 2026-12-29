"""providers.py — read-only пробы тела и среды (G0 Sense), p95 < 50 мс.

ТЗ 29.12.2026 (часть Алины). Ограничения жёсткие и соблюдены:
  * без root, без сети, без subprocess (только stdlib + чтение /proc, /sys,
    файлов БД и системных вызовов времени);
  * одна сборка снапшота = несколько fopen + 5–6 быстрых SQL по индексным/
    однострочным запросам; vram-проба — best-effort с бюджетом ≤ 2 мс,
    иначе None (вес π=0 в математике Дональда);
  * сырые идентификаторы хоста (machine-id, hostname, cpu_model) наружу
    не уходят — только необратимый place_hash.

Публичный API:
  SystemClock                 — часы по умолчанию (Clock-протокол)
  load_params(conn, params)   — meta['grounding_params'] поверх дефолтов
  probe_place/soma/viscera/time(ctx) — секции слепка (Probe-форма)
  collect_snapshot(conn, ...) — ProprioceptiveSnapshot целиком
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from homunculus.grounding.contracts import ProbeContext, ProprioceptiveSnapshot

DEFAULT_GROUNDING_PARAMS = {
    "soul_path": "",          # файл личности (SOUL/beliefs); "" -> soul_hash=""
    "soul_hash": "",          # если пути нет, можно задать готовый хеш
    "anchor_file": None,      # явный путь к anchor.json (по умолчанию <stem>.anchor.json)
    "vram_budget_ms": 2.0,    # бюджет vram-пробы; превышен -> None
    "llm_tps_window": 20,     # сколько последних llm_calls брать для llm_tps_ema
}

# ---------------------------------------------------------------------------
# кэши: cpu_model/place_hash/vram-пути не меняются в течение жизни процесса
# ---------------------------------------------------------------------------
_CPU_MODEL_CACHE: str | None = None
_PLACE_CACHE: dict[tuple, str] = {}
_VRAM_PATHS: tuple[Path, Path] | None | bool = None   # None = ещё не искали
_SOUL_CACHE: dict[str, tuple[int, int, str]] = {}


def load_params(conn=None, params: dict | None = None) -> dict:
    p = dict(DEFAULT_GROUNDING_PARAMS)
    if conn is not None:
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key='grounding_params'").fetchone()
            if row and row[0]:
                p.update(json.loads(row[0]) or {})
        except Exception:
            pass
    if params:
        p.update(params)
    return p


# ---------------------------------------------------------------------------
# время
# ---------------------------------------------------------------------------
class SystemClock:
    """Linux: time_ns / monotonic_ns / CLOCK_BOOTTIME. Windows: GetTickCount64 /
    QueryUnbiasedInterruptTime (через ctypes, без subprocess)."""

    def wall_ns(self) -> int:
        return time.time_ns()

    def mono_ns(self) -> int:
        return time.monotonic_ns()

    def boot_ns(self) -> int:
        fn = getattr(time, "clock_gettime_ns", None)
        if fn is not None and hasattr(time, "CLOCK_BOOTTIME"):
            try:
                return int(fn(time.CLOCK_BOOTTIME))
            except (OSError, ValueError):
                pass
        if sys.platform == "win32":
            try:
                return int(ctypes.windll.kernel32.GetTickCount64()) * 1_000_000
            except Exception:
                pass
        return time.monotonic_ns()

    def unbiased_ns(self) -> int | None:
        if sys.platform == "win32":
            try:
                v = ctypes.c_ulonglong(0)
                if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(v)):
                    return int(v.value) * 100          # 100-нс тики -> нс
            except Exception:
                pass
        return None


# ---------------------------------------------------------------------------
# мелкие безопасные читалки
# ---------------------------------------------------------------------------
def _read_text(path: str, limit: int = 65536) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read(limit)
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    t = _read_text(path, 64)
    if t is None:
        return None
    try:
        return int(t.strip())
    except ValueError:
        return None


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


# ---------------------------------------------------------------------------
# L0 Место
# ---------------------------------------------------------------------------
def _machine_id() -> str:
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        t = _read_text(p, 128)
        if t and t.strip():
            return t.strip()
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"SOFTWARE\Microsoft\Cryptography") as k:
                v, _ = winreg.QueryValueEx(k, "MachineGuid")
                return str(v)
        except Exception:
            pass
    return ""


def _cpu_model() -> str:
    global _CPU_MODEL_CACHE
    if _CPU_MODEL_CACHE is not None:
        return _CPU_MODEL_CACHE
    out = ""
    t = _read_text("/proc/cpuinfo", 65536)
    if t:
        for line in t.splitlines():
            k, _, v = line.partition(":")
            k = k.strip().lower()
            if k in ("model name", "hardware", "processor"):
                if k == "processor" and not v.strip().isdigit():
                    out = v.strip()
                    break
                if k != "processor":
                    out = v.strip()
                    break
        if not out:
            for line in t.splitlines():
                k, _, v = line.partition(":")
                if k.strip().lower() in ("cpu part", "cpu implementer"):
                    out += " " + v.strip()
            out = out.strip() or platform.machine()
    if not out and sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                out, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                out = str(out)
        except Exception:
            out = ""
    _CPU_MODEL_CACHE = out or platform.processor() or platform.machine() or "unknown"
    return _CPU_MODEL_CACHE


def place_hash(salt: str = "") -> str:
    """sha256(salt + machine_id + hostname + cpu_model + ram_total + os_family).

    Результат кэшируется по составному ключу: одинаковые входы -> одинаковый
    хеш до конца жизни процесса. Сырые части хеша наружу не отдаются.
    """
    key = (salt,)
    cached = _PLACE_CACHE.get(key)
    if cached is not None:
        return cached
    hostname = platform.node() or ""
    cpu = _cpu_model()
    ram = _ram_total()
    os_family = platform.system() or sys.platform
    raw = "|".join((salt, _machine_id(), hostname, cpu, str(ram), os_family))
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    _PLACE_CACHE[key] = h
    return h


# ---------------------------------------------------------------------------
# L1 Сома
# ---------------------------------------------------------------------------
def _meminfo() -> tuple[int, int]:
    """(MemTotal, MemAvailable) в байтах; fallback sysconf. (0, 0) если никак."""
    t = _read_text("/proc/meminfo", 8192)
    if t:
        total = avail = 0
        for line in t.splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
            if total and avail:
                break
        if total:
            return total, avail
    if sys.platform == "win32":
        try:
            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.ullTotalPhys), int(m.ullAvailPhys)
        except Exception:
            pass
    try:
        ps = os.sysconf("SC_PAGE_SIZE")
        pp = os.sysconf("SC_PHYS_PAGES")
        return int(ps * pp), 0
    except (ValueError, OSError, AttributeError):
        return 0, 0


def _ram_total() -> int:
    return _meminfo()[0]


def _cores_eff() -> int:
    """Эффективные ядра: affinity ∩ cgroup-квота (v2 cpu.max, v1 cfs_quota_us)."""
    n = os.cpu_count() or 1
    try:
        n = max(1, min(n, len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        pass
    t = _read_text("/sys/fs/cgroup/cpu.max", 64)            # v2: "<quota|max> <period>"
    if t:
        parts = t.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    n = max(1, min(n, -(-q // p)))
            except ValueError:
                pass
    else:
        q = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")    # v1
        p = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q is not None and p and q > 0:
            n = max(1, min(n, -(-q // p)))
    return max(1, n)


def _load_norm(cores: int) -> float:
    try:
        v = os.getloadavg()[0]
    except (OSError, AttributeError):
        return 0.0
    return round(float(v) / max(1, cores), 4)


def _disk_free_frac(path: str | None) -> float:
    p = path or "."
    try:
        st = os.statvfs(p)
        if st.f_blocks > 0:
            return round(st.f_bavail / st.f_blocks, 4)
    except (OSError, AttributeError):
        pass
    try:
        import shutil
        u = shutil.disk_usage(p)
        if u.total:
            return round(u.free / u.total, 4)
    except Exception:
        pass
    return 0.0


def _vram_paths() -> tuple[Path, Path] | None:
    global _VRAM_PATHS
    if _VRAM_PATHS is not None:
        return _VRAM_PATHS if _VRAM_PATHS is not False else None
    found: tuple[Path, Path] | None = None
    try:
        base = Path("/sys/class/drm")
        for card in sorted(base.glob("card*")):
            tot = card / "device" / "mem_info_vram_total"
            used = card / "device" / "mem_info_vram_used"
            if tot.exists() and used.exists():
                found = (tot, used)
                break
    except OSError:
        found = None
    _VRAM_PATHS = found if found is not None else False
    return found


def _vram_free_frac(budget_ms: float = 2.0) -> float | None:
    """Best-effort: amdgpu /sys mem_info_vram_*. Бюджет ≤ budget_ms, иначе None."""
    paths = _vram_paths()
    if not paths:
        return None
    t0 = time.perf_counter()
    tot = _read_int(str(paths[0]))
    used = _read_int(str(paths[1]))
    if time.perf_counter() - t0 > (float(budget_ms) / 1000.0):
        return None
    if not tot or tot <= 0 or used is None:
        return None
    return round(max(0.0, min(1.0, (tot - used) / tot)), 4)


# ---------------------------------------------------------------------------
# L2 Висцера
# ---------------------------------------------------------------------------
def _quick_header_ok(db_path: Path | None) -> bool:
    if db_path is None:
        return False
    try:
        with open(db_path, "rb") as f:
            return f.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _soul_hash(params: dict) -> str:
    sp = params.get("soul_path") or ""
    if not sp:
        return str(params.get("soul_hash") or "")
    try:
        st = os.stat(sp)
        c = _SOUL_CACHE.get(sp)
        if c is not None and c[0] == st.st_mtime_ns and c[1] == st.st_size:
            return c[2]
        h = hashlib.sha256(Path(sp).read_bytes()).hexdigest()
        _SOUL_CACHE[sp] = (st.st_mtime_ns, st.st_size, h)
        return h
    except OSError:
        return ""


def _llm_tps_ema(conn, window: int = 20) -> float:
    """EMA скорости LLM (tok/s) по телеметрии llm_calls; 0.0 если данных нет."""
    if conn is None:
        return 0.0
    try:
        rows = conn.execute(
            "SELECT response_tokens, latency_ms FROM llm_calls "
            "WHERE ok=1 AND response_tokens>0 AND latency_ms>50 "
            "ORDER BY id DESC LIMIT ?", (int(window),)).fetchall()
    except Exception:
        return 0.0
    if not rows:
        return 0.0
    ema = None
    for r in reversed(rows):                     # от старых к новым
        rt, ms = float(r[0]), float(r[1])
        tps = rt / (ms / 1000.0)
        if tps > 5000.0:                         # кэш-выброс, не показатель
            continue
        ema = tps if ema is None else (0.3 * tps + 0.7 * ema)
    return round(float(ema or 0.0), 2)


def _tick_seq(conn) -> int:
    if conn is None:
        return 0
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='tick_seq'").fetchone()
        if row and str(row[0]).isdigit():
            return int(row[0])
    except Exception:
        pass
    try:
        row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM tick_log").fetchone()
        return int(row[0] or 0)
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# секции слепка (Probe)
# ---------------------------------------------------------------------------
def probe_place(ctx: ProbeContext) -> dict:
    return {"place_hash": place_hash(ctx.salt or "")}


def probe_soma(ctx: ProbeContext) -> dict:
    p = ctx.params or {}
    total, avail = _meminfo()
    cores = _cores_eff()
    return {
        "os_family": platform.system() or sys.platform,
        "arch": platform.machine() or "unknown",
        "cores_eff": cores,
        "ram_total": int(total),
        "ram_avail_frac": round((avail / total) if total else 0.0, 4),
        "load_norm": _load_norm(cores),
        "disk_free_frac": _disk_free_frac(str(ctx.db_path.parent) if ctx.db_path else None),
        "vram_free_frac": _vram_free_frac(float(p.get("vram_budget_ms", 2.0))),
    }


def probe_viscera(ctx: ProbeContext) -> dict:
    conn = ctx.conn
    a = ctx.anchor or {}
    p = ctx.params or {}
    dbp = Path(ctx.db_path) if ctx.db_path else None
    ident = None
    db_size = wal_size = 0
    if dbp is not None:
        try:
            st = os.stat(dbp)
            ident = (int(st.st_dev), int(st.st_ino))
            db_size = int(st.st_size)
        except OSError:
            pass
        try:
            wal_size = int(os.stat(str(dbp) + "-wal").st_size)
        except OSError:
            wal_size = 0
    user_version = 0
    backlog = 0
    reserve = bank = 0.0
    if conn is not None:
        try:
            user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        except Exception:
            pass
        try:
            backlog = int(conn.execute(
                "SELECT count(*) FROM events WHERE processed=0").fetchone()[0])
        except Exception:
            pass
        try:
            row = conn.execute(
                "SELECT reserve, bank FROM energy ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                reserve, bank = float(row[0] or 0.0), float(row[1] or 0.0)
        except Exception:
            pass
    return {
        "body_uuid": str(a.get("body_uuid") or ""),
        "lineage_id": str(a.get("lineage_id") or ""),
        "instance_epoch": int(a.get("instance_epoch") or 0),
        "db_ident": ident,
        "db_size": db_size,
        "wal_size": wal_size,
        "user_version": user_version,
        "quick_header_ok": _quick_header_ok(dbp),
        "soul_hash": _soul_hash(p),
        "energy_reserve": reserve,
        "energy_bank": bank,
        "backlog_events": backlog,
        "llm_tps_ema": _llm_tps_ema(conn, int(p.get("llm_tps_window", 20))),
        "tick_seq": _tick_seq(conn),
    }


def probe_time(ctx: ProbeContext) -> dict:
    clk = ctx.clock or SystemClock()
    unb = clk.unbiased_ns()
    return {
        "wall_ns": int(ctx.now_ns if ctx.now_ns is not None else clk.wall_ns()),
        "mono_ns": int(clk.mono_ns()),
        "boot_ns": int(clk.boot_ns()),
        "unbiased_ns": (int(unb) if unb is not None else None),
        "tick_seq": _tick_seq(ctx.conn),
    }


# ---------------------------------------------------------------------------
# сборка слепка
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "place_hash": "", "os_family": "", "arch": "", "cores_eff": 1,
    "ram_total": 0, "ram_avail_frac": 0.0, "load_norm": 0.0,
    "disk_free_frac": 0.0, "vram_free_frac": None,
    "body_uuid": "", "lineage_id": "", "instance_epoch": 0, "db_ident": None,
    "db_size": 0, "wal_size": 0, "user_version": 0, "quick_header_ok": False,
    "soul_hash": "", "energy_reserve": 0.0, "energy_bank": 0.0,
    "backlog_events": 0, "llm_tps_ema": 0.0,
    "wall_ns": 0, "mono_ns": 0, "boot_ns": 0, "unbiased_ns": None, "tick_seq": 0,
}


def collect_snapshot(conn, *, clock=None, db_path=None, params: dict | None = None,
                     salt: str | None = None) -> ProprioceptiveSnapshot:
    """Один read-only слепок (G0 Sense). p95 < 50 мс на .123 (бенч в runtime).

    clock — подмена часов (тесты); db_path — путь к файлу БД (если conn без
    файла); params — поверх meta['grounding_params']; salt — иначе из якоря.
    """
    from homunculus.grounding import persist

    t0 = time.perf_counter()
    clk = clock or SystemClock()
    p = load_params(conn, params)
    dbp = Path(db_path) if db_path else persist.db_path_of(conn)
    try:
        anchor = persist.load_anchor(conn, db_path=dbp, params=p)
    except Exception:
        anchor = {"_source": "none"}
    if salt is None:
        salt = str(anchor.get("salt") or persist.DEFAULT_SALT)
    now_ns = int(clk.wall_ns())
    ctx = ProbeContext(conn=conn, db_path=dbp, anchor=anchor, salt=salt,
                       params=p, clock=clk, now_ns=now_ns)
    values = dict(_DEFAULTS)
    values["wall_ns"] = now_ns
    errors: list[str] = []
    for probe in (probe_place, probe_soma, probe_viscera, probe_time):
        try:
            values.update(probe(ctx))
        except Exception as e:                    # одна секция не роняет слепок
            nm = getattr(probe, "__name__", None) or getattr(probe, "name", "probe")
            errors.append(f"{nm}:{type(e).__name__}")
    values["probe_errors"] = tuple(errors)
    values["collected_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return ProprioceptiveSnapshot(**values)
