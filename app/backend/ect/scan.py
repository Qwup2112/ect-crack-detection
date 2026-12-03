"""Reading TDMS raster scans and finding them by name.

TDMS layout of this dataset (verified on all 101 readable files):
    group "Freq_Sampling_SizeX_SizeY" -> 1 channel, [freq_Hz, sampling, sizeX, sizeY]
    group "Waveform"                  -> 1 channel, sizeX*sizeY values, serpentine raster
                                         (X fast, Y slow, odd lines recorded right-to-left)
Filenames carry the measurement parameters in five naming variants (see NAME_RE).

Scans are data/ files (id = path under data/ without .tdms) or files the user opened from
anywhere with the file button (id = "opened/<file name>"). Opened files are used where they
are, never copied; app/state/opened_scans.json remembers which path each id stands for.
"""
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
from nptdms import TdmsFile

from .paths import DATA_DIR, OPENED_FILE

META_GROUP, WAVE_GROUP = "Freq_Sampling_SizeX_SizeY", "Waveform"
OPENED_PREFIX = "opened/"
MAX_OPENED = 100                     # the oldest opened files are forgotten beyond this

# 4lop_R_amp_1.3V_fre_200k_lf_1mm_145x95mm | 4lop_R_amp_4V_fre_10k_lf_1mm |
# R_amp_3V_freq_20K_liffoff_1mm | R_amp_4V_fre_100k_lf_1mm_tron | R_default (templates)
NAME_RE = re.compile(
    r"(?P<sensor>[A-Za-z]+)_amp_(?P<amp>[\d.]+)V"
    r"_(?:fre|freq)_(?P<freq>[\d.]+)[kK]"
    r"_(?:lf|lif+off)_(?P<lf>[\d.]+)mm"
    r"(?:_(?P<w>\d+)x(?P<h>\d+)mm)?"
    r"(?P<variant>_tron)?"
)


def parse_name(path):
    m = NAME_RE.search(Path(path).stem)
    return {k: v for k, v in m.groupdict().items() if v} if m else {}


def _same_file(a, b):
    return os.path.normcase(str(a)) == os.path.normcase(str(b))


def opened_files():
    """The files opened with the file button: [{"id", "path"}], oldest first."""
    try:
        items = json.loads(OPENED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in items if isinstance(e, dict) and str(e.get("id", "")).startswith(OPENED_PREFIX) and e.get("path")]


def scan_id(path):
    """Stable short id: path under data/ without the extension, forward slashes; an opened
    file's own id."""
    p = Path(path).resolve()
    try:
        return p.relative_to(DATA_DIR.resolve()).with_suffix("").as_posix()
    except ValueError:
        pass
    for e in opened_files():
        if _same_file(e["path"], p):
            return e["id"]
    return p.with_suffix("").name


def scan_path(sid):
    if sid.startswith(OPENED_PREFIX):
        for e in opened_files():
            if e["id"] == sid:
                p = Path(e["path"])
                if not p.is_file():
                    raise FileNotFoundError(f"the opened file {p} is no longer there (moved or deleted); "
                                            "open it again with the file button")
                return p
        raise ValueError(f"'{sid}' is not an opened file any more; open it again with the file button")
    p = (DATA_DIR / f"{sid}.tdms").resolve()
    if not p.is_relative_to(DATA_DIR.resolve()):
        raise ValueError(f"'{sid}' is outside the data folder")
    return p


# ---------------------------------------------------------------- reading

def sawtooth(img, trim=12):
    """Row-to-row zig-zag: mean |2nd difference down Y|, the scan turn-arounds left out."""
    f = img[:, trim:-trim] if img.shape[1] > 3 * trim else img
    return float(np.mean(np.abs(f[2:] - 2 * f[1:-1] + f[:-2])))


MAX_LAG_PX = 8         # +-5 px was too short: 19 early_session scans need +6 (none reaches 8)


def fix_scan_direction(grid, max_shift=MAX_LAG_PX):
    """Align the right-to-left lines with the left-to-right ones. The probe lags when it
    reverses (cam_4lop_1: 2 px on 25/28 files) and return lines carry a level offset; the
    shift minimising the row-to-row zig-zag is kept and levels are matched by medians."""
    candidates = []
    for k in range(-max_shift, max_shift + 1):
        out = grid.copy()
        odd = np.roll(grid[1::2], k, axis=1)
        if k > 0:
            odd[:, :k] = odd[:, [k]]
        elif k < 0:
            odd[:, k:] = odd[:, [k - 1]]
        offset = float(np.median(odd) - np.median(grid[0::2]))
        out[1::2] = odd - offset
        candidates.append((sawtooth(out), out, k, offset))
    _, out, k, offset = min(candidates, key=lambda c: c[0])   # first of the lowest sawtooth
    return out, k, offset


def _per_point(n, size_x, size_y):
    """Why a recording with more values than its grid is not a raster scan."""
    k = n / (size_x * size_y)
    what = f"{k:g} values per scan point" + (" (a time trace at every point, as pulsed ECT records)"
                                              if k == int(k) else "")
    return f"{n:,} values for a {size_x} x {size_y} grid - {what}; this app reads one value per point"


def _read(path):
    """The recording as stored: (values in recording order, freq_hz, size_x, size_y, truncated
    rows, warnings). Truncated recordings keep their complete rows only (never padded)."""
    tdms = TdmsFile.read(path)
    groups = {g.name for g in tdms.groups()}
    if META_GROUP not in groups or WAVE_GROUP not in groups:
        raise ValueError(f"{path.name}: no '{WAVE_GROUP}' data - an empty or template file")
    meta = np.asarray(tdms[META_GROUP].channels()[0][:], dtype=float)
    if meta.size < 4:
        raise ValueError(f"{path.name}: metadata channel has {meta.size} values, need 4")
    freq_hz, _, size_x, size_y = meta[:4]
    size_x, size_y = int(round(size_x)), int(round(size_y))
    raw = np.asarray(tdms[WAVE_GROUP].channels()[0][:], dtype=float)
    warnings, truncated = [], 0
    if raw.size > size_x * size_y:
        raise ValueError(f"{path.name}: not a raster scan: {_per_point(raw.size, size_x, size_y)}")
    if raw.size != size_x * size_y:
        full = int(raw.size // size_x)
        truncated = size_y - full
        if full < 3:
            raise ValueError(f"{path.name}: only {full} complete scan rows")
        warnings.append(f"file truncated: {truncated} scan row(s) missing, using {full}/{size_y}")
        raw, size_y = raw[:full * size_x], full
    return raw, float(freq_hz), size_x, size_y, truncated, warnings


def raster_steps(path):
    """How the recording becomes the grid, step by step (for explaining and benchmarking):
    sequence   - the values as recorded, one long list;
    recorded   - cut into scan lines, every 2nd line still right-to-left;
    unmirrored - every 2nd line reversed (the lab's reshape_raster);
    aligned    - return-line lag and level fixed: the grid load_scan returns."""
    raw, _, size_x, size_y, _, _ = _read(Path(path))
    recorded = raw.reshape(size_y, size_x)
    unmirrored = recorded.copy()
    unmirrored[1::2] = recorded[1::2, ::-1]
    aligned, shift, _ = fix_scan_direction(unmirrored)
    return {"sequence": raw, "recorded": recorded, "unmirrored": unmirrored, "aligned": aligned,
            "shift_px": shift}


def load_scan(path):
    """TDMS file -> (grid[Y, X] float, meta). Truncated recordings keep their complete rows
    only (never padded); meta['warnings'] says what was dropped."""
    path = Path(path)
    raw, freq_hz, size_x, size_y, truncated, warnings = _read(path)
    grid = raw.reshape(size_y, size_x)
    grid[1::2] = grid[1::2, ::-1]                      # serpentine: un-mirror odd lines
    grid, shift, _ = fix_scan_direction(grid)

    info = parse_name(path)
    pitch = 1.0
    if info.get("w") and info.get("h"):
        pitch = (float(info["w"]) / size_x + float(info["h"]) / size_y) / 2
    else:
        warnings.append("plate size not in the filename: assuming 1 mm per scan point")
    return grid, {
        "id": scan_id(path), "path": str(path), "session": path.parent.name,
        "freq_hz": float(freq_hz), "size_x": size_x, "size_y": size_y,
        "pitch_mm": float(pitch), "truncated_rows": truncated,
        "row_shift_px": int(shift), "warnings": warnings, **info,
    }


# ---------------------------------------------------------------- catalogue

_catalog_lock = threading.Lock()
_catalog = {"key": None, "items": []}
_opened_meta = {}                    # (id, path, mtime) -> catalogue entry of an opened file
_opened_lock = threading.Lock()


def _quick_meta(path):
    """Grid size and status without reading the waveform values."""
    entry = {"id": scan_id(path), "session": path.parent.name, **parse_name(path)}
    try:
        with TdmsFile.open(path) as f:
            names = {g.name for g in f.groups()}
            if WAVE_GROUP not in names or META_GROUP not in names:
                entry["status"] = "empty"
                return entry
            m = f[META_GROUP].channels()[0][:]
            sx, sy = int(round(m[2])), int(round(m[3]))
            n = len(f[WAVE_GROUP].channels()[0])
        entry.update(size_x=sx, size_y=sy, freq_hz=float(m[0]))
        if n > sx * sy > 0:                                # e.g. a pulsed-ECT time trace at every point
            entry["status"] = f"not a raster scan: {_per_point(n, sx, sy)}"
        else:
            entry["status"] = "ok" if n == sx * sy else f"truncated ({sy - n // sx} rows missing)"
    except Exception as e:                                 # unreadable file: say so, keep going
        entry["status"] = f"unreadable: {e}"
    return entry


def catalog(opened=True):
    """Every .tdms under data/, then the opened files still on disk (opened=False: data/ only,
    for the benchmark and the model checks). Parameters and status, cached until a file changes."""
    files = sorted(DATA_DIR.rglob("*.tdms"))
    key = tuple((str(p), p.stat().st_mtime) for p in files)
    with _catalog_lock:
        if _catalog["key"] != key:
            _catalog.update(key=key, items=[_quick_meta(p) for p in files])
        items = list(_catalog["items"])
        for e in opened_files() if opened else []:
            p = Path(e["path"])
            try:
                k = (e["id"], str(p), p.stat().st_mtime)
            except OSError:                                # moved or deleted: left out
                continue
            if k not in _opened_meta:
                _opened_meta[k] = {**_quick_meta(p), "id": e["id"], "opened": True, "path": str(p)}
            items.append(_opened_meta[k])
        return items


def open_file(path):
    """Make a TDMS file the user picked usable by every tool. A file under data/ keeps its own
    id; any other gets "opened/<file name>" (with _2, _3 ... when another file has that name).
    Returns its catalogue entry (with "path"); ValueError when it is not a scan this app reads."""
    p = Path(str(path).strip().strip('"'))
    if p.suffix.lower() != ".tdms":
        raise ValueError(f"{p.name}: only .tdms scan files can be opened")
    if not p.is_file():
        raise ValueError(f"{p}: file not found")
    p = p.resolve()
    entry = _quick_meta(p)
    if entry["status"].startswith(("empty", "unreadable")):
        raise ValueError(f"{p.name}: {entry['status']} - not an ECT raster scan this app can read "
                         f"(it needs the '{META_GROUP}' and '{WAVE_GROUP}' groups)")
    if entry["status"].startswith("not a raster"):
        raise ValueError(f"{p.name}: {entry['status']}")
    if p.is_relative_to(DATA_DIR.resolve()):
        return {**entry, "path": str(p)}
    with _opened_lock:
        items = opened_files()
        old = next((e for e in items if _same_file(e["path"], p)), None)
        if old is not None:                                # opened before: same id, now the most recent
            sid = old["id"]
            items.remove(old)
        else:
            taken = {e["id"].lower() for e in items}
            sid, n = OPENED_PREFIX + p.stem, 2
            while sid.lower() in taken:
                sid, n = f"{OPENED_PREFIX}{p.stem}_{n}", n + 1
        items = (items + [{"id": sid, "path": str(p)}])[-MAX_OPENED:]
        OPENED_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = OPENED_FILE.with_suffix(".tmp")              # readers (run_python's child) never see half a file
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(OPENED_FILE)
    return {**entry, "id": sid, "opened": True, "path": str(p)}


def _tokens(entry):
    t = {entry["id"].lower(), entry["session"].lower(), Path(entry["id"]).name.lower()}
    if entry.get("sensor"):
        t.add(entry["sensor"].lower())
    if entry.get("amp"):
        t |= {entry["amp"], f"{entry['amp']}v"}
    if entry.get("freq"):
        t |= {entry["freq"], f"{entry['freq']}k", f"{entry['freq']}khz"}
    if entry.get("w"):
        t.add(f"{entry['w']}x{entry['h']}")
    if entry.get("variant"):
        t.add("tron")
    return t


def _norm_query(q):
    q = q.lower().replace(".tdms", "").replace("\\", "/")
    q = re.sub(r"(\d)\s*k\s*hz\b", r"\1k", q)
    q = re.sub(r"(\d)\s*v\b", r"\1v", q)
    return [t for t in re.split(r"[\s,;]+", q) if t]


def find_scans(query, readable_only=True):
    """All catalogue entries matching every word of `query` (an id, a filename, or words
    like 'R 1.7V 300k cambien'). Words of 3+ letters also match inside the filename."""
    items = [e for e in catalog() if not readable_only or not e["status"].startswith(("empty", "unreadable"))]
    words = _norm_query(query)
    exact = [e for e in items if e["id"].lower() in (query.lower().strip(), "/".join(words))]
    if exact:
        return exact
    # A number with or without a unit ("40k", "4v", "1.7", "155x100") must equal a parameter:
    # as a substring "40k" would also pick 140k and "4v" would pick 1.4v.
    numeric = re.compile(r"[\d.]+(k|khz|v|mm)?|\d+x\d+")
    out = []
    for e in items:
        toks, stem = _tokens(e), e["id"].lower()
        if all(w in toks or (not numeric.fullmatch(w) and len(w) >= 3 and w in stem) for w in words):
            out.append(e)
    return out


def resolve(query):
    """One scan id for `query`, or ValueError naming the candidates."""
    q = query.strip()
    if q.lower().startswith(OPENED_PREFIX):        # an opened file's id: that file exactly, never a look-alike
        for e in opened_files():
            if e["id"].lower() == q.lower():
                if not Path(e["path"]).is_file():
                    raise ValueError(f"the opened file {e['path']} is no longer there (moved or deleted); "
                                     "open it again with the file button")
                return e["id"]
        raise ValueError(f"'{q}' is not an opened file any more; open it again with the file button")
    hits = find_scans(query)
    if len(hits) > 1 and "tron" not in query.lower():
        plain = [h for h in hits if not h.get("variant")]   # '_tron' only when asked for
        hits = plain if len(plain) == 1 else hits
    if len(hits) == 1:
        return hits[0]["id"]
    if not hits:
        raise ValueError(f"no readable scan matches '{query}'. Use list_scans to see the names.")
    names = ", ".join(h["id"] for h in hits[:12])
    raise ValueError(f"'{query}' matches {len(hits)} scans - be more specific: {names}"
                     + (" ..." if len(hits) > 12 else ""))
