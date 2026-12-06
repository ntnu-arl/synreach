"""Compress / decompress a contact dataset (e.g. contact_data_final2).

Each ``*_contacts.pkl`` is a list of dicts, one per contact.  Compression turns a
file into one array per field ("columns") plus a small header, and zlib-compresses
the result:

  * ``USD_path``  -> ``obj_id``: the object id from objects/obj_lookup_table.jsonl.
                     The machine-specific prefix in front of the table's relative
                     usd_path is stored once per file as ``usd_root``.
  * Fields with the same value in every entry (obj_id, robot_USD_path, gather_mode,
    data_dir, ...) are stored once in the header instead of per entry.
  * ``sensor_name`` and ``secondary_contacts`` -> indices into the ``body_part`` table;
    every other string field -> indices into a table named after the field.
  * Every float (Python float, list of floats, float64 array) -> float32.  The
    simulator logs float32, so this is exact; values float32 cannot hold exactly
    are rounded, counted in ``n_float_values_rounded`` and warned about.
  * Per-entry arrays are stacked, e.g. ``robot_joint_pos_history`` -> (N, 10, 19).
  * ``physx_error_ms_delta`` is dropped (see DROP_FIELDS).  Everything else
    round-trips exactly: decompress rebuilds the original list of dicts.

The string tables are shared across the whole dataset (append-only, saved to
``<dst>/string_tables.json``), so e.g. a body-part index means the same thing in
every file.  Each compressed file also embeds the tables, so it decodes on its own.
Decoding obj_id needs the object lookup table.  Compressed files are written as
``*_contacts.cpkl``; other files (metadata.csv) are copied unchanged.

Usage:
    python decompress_dataset.py compress   <src_dataset> <dst_dir> [--verify] [--workers N --mem-gb GB]
    python decompress_dataset.py decompress <src_dir> <dst_dataset>

With --workers N, files are compressed in parallel processes, smallest first.  A file
is only started while the estimated memory of all running files (--mem-factor x file
size) stays under --mem-gb, so large files end up running alone.  Updates to the shared
string tables are serialized with a file lock, so indices stay consistent.

From Python:
    load_contacts(path)  -> original list of dicts (reads .pkl or .cpkl)
    load_columns(path)   -> {"header": ..., "columns": {field: array}} of a .cpkl,
                            e.g. columns["robot_joint_pos_history"] is (N, 10, 19).
"""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import traceback
import zlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from tqdm import tqdm

FORMAT_NAME = "synreach_contacts_compressed"
FORMAT_VERSION = 3
MAGIC = b"SYNREACH_CPKL\x00"
RAW_SUFFIX = ".pkl"
COMPRESSED_SUFFIX = ".cpkl"
TABLES_FILE = "string_tables.json"

DEFAULT_LOOKUP = Path(__file__).resolve().parents[1] / "objects" / "obj_lookup_table.jsonl"

USD_KEY = "USD_path"
OBJ_ID_KEY = "obj_id"
# Fields removed on compression; they do not come back on decompress.
DROP_FIELDS = {"physx_error_ms_delta"}
# Fields that share one table, so the same body part gets the same index in both.
SHARED_TABLES = {"sensor_name": "body_part", "secondary_contacts": "body_part"}
# Suffixes of helper columns next to a field's own column.
MASK_SUFFIX = "/__present__"
LEN_SUFFIX = "/__len__"


# ── object lookup table ─────────────────────────────────────────────────────────

class ObjectLookup:
    """Maps absolute USD paths to object ids and back via obj_lookup_table.jsonl."""

    def __init__(self, path=DEFAULT_LOOKUP):
        self.path = Path(path)
        rows = [json.loads(l) for l in open(self.path) if l.strip()]
        self.rel_to_id = {r["usd_path"]: r["id"] for r in rows}
        self.id_to_rels = defaultdict(list)
        for r in rows:
            self.id_to_rels[r["id"]].append(r["usd_path"])
        self._cache = {}

    def encode(self, abs_path):
        """Return (obj_id, usd_root) such that usd_root + usd_path(obj_id) == abs_path."""
        if abs_path in self._cache:
            return self._cache[abs_path]
        matches = [rel for rel in self.rel_to_id
                   if abs_path == rel or abs_path.endswith("/" + rel)]
        if not matches:
            raise KeyError(f"USD path not in {self.path}: {abs_path}")
        rel = max(matches, key=len)
        obj_id = self.rel_to_id[rel]
        if len(self.id_to_rels[obj_id]) > 1:
            raise ValueError(
                f"Object id '{obj_id}' is not unique in {self.path} "
                f"(used by {self.id_to_rels[obj_id]}); cannot encode {abs_path} losslessly.")
        result = (obj_id, abs_path[: len(abs_path) - len(rel)])
        self._cache[abs_path] = result
        return result

    def decode(self, obj_id, usd_root):
        rels = self.id_to_rels.get(obj_id)
        if not rels:
            raise KeyError(f"Object id '{obj_id}' not in {self.path}")
        if len(rels) > 1:
            raise ValueError(f"Object id '{obj_id}' is ambiguous in {self.path}: {rels}")
        return usd_root + rels[0]


# ── string tables ───────────────────────────────────────────────────────────────

class StringTables:
    """Append-only string tables; indices stay stable as new strings are added."""

    def __init__(self, tables=None):
        self.tables = {name: list(values) for name, values in (tables or {}).items()}
        self._index = {name: {s: i for i, s in enumerate(values)}
                       for name, values in self.tables.items()}

    def index(self, table, s):
        idx = self._index.setdefault(table, {})
        if s not in idx:
            idx[s] = len(idx)
            self.tables.setdefault(table, []).append(s)
        return idx[s]

    def to_dict(self):
        return {name: list(values) for name, values in self.tables.items()}

    @classmethod
    def load(cls, path):
        if Path(path).exists():
            with open(path) as f:
                return cls(json.load(f))
        return cls()

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)


# ── column encoding ─────────────────────────────────────────────────────────────

def _all_floats(v):
    """True if v is a non-empty (nested) list whose leaves are all Python floats."""
    if not isinstance(v, list) or not v:
        return False
    return all(_all_floats(x) if isinstance(x, list) else type(x) is float for x in v)


def _float_kind(v):
    """How a float value is stored originally: 'scalar', 'list', 'f64', 'f32' or None."""
    if type(v) is float:
        return "scalar"
    if isinstance(v, np.ndarray):
        return {np.dtype(np.float64): "f64", np.dtype(np.float32): "f32"}.get(v.dtype)
    if _all_floats(v):
        return "list"
    return None


def _is_const(values):
    """True if every value is the same plain scalar (str/int/float/bool/None)."""
    v0 = values[0]
    if not (v0 is None or type(v0) in (str, int, float, bool)):
        return False
    return all(type(v) is type(v0) and v == v0 for v in values)


def _stack_floats(vals, kind):
    """Stack per-entry float values into one float32 array; None if ragged."""
    try:
        if kind == "f32":
            if len({v.shape for v in vals}) != 1:
                return None, 0
            return np.stack(vals), 0
        a64 = np.stack(vals).astype(np.float64) if kind == "f64" else np.asarray(vals, dtype=np.float64)
    except ValueError:  # ragged nested lists
        return None, 0
    a32 = a64.astype(np.float32)
    rounded = int(np.count_nonzero((a32 != a64) & ~(np.isnan(a32) & np.isnan(a64))))
    return a32, rounded


def _encode_column(name, values, tables, cols, stats, use_tables=True):
    """Store one field's per-entry values in `cols`; return its spec for the header."""
    if not values or _is_const(values):
        return {"kind": "const", "value": values[0] if values else None}

    present = np.array([v is not None for v in values])
    vals = [v for v in values if v is not None] if not present.all() else values
    spec = None

    if all(isinstance(v, dict) for v in vals) and len({tuple(v) for v in vals}) == 1:
        keys = list(vals[0])
        spec = {"kind": "dict", "keys": keys, "children": {
            k: _encode_column(f"{name}/{k}", [v[k] for v in vals], tables, cols, stats, use_tables)
            for k in keys}}
    else:
        kinds = {_float_kind(v) for v in vals}
        if len(kinds) == 1 and None not in kinds:
            kind = kinds.pop()
            arr, rounded = _stack_floats(vals, kind)
            if arr is not None:
                cols[name] = arr
                stats["n_float_values_rounded"] += rounded
                spec = {"kind": "float", "float_kind": kind}
        if spec is None and all(type(v) is int for v in vals):
            try:
                cols[name] = np.array(vals, dtype=np.int64)
                spec = {"kind": "int"}
            except OverflowError:
                pass
        if spec is None and use_tables:
            table = SHARED_TABLES.get(name, name)
            if all(type(v) is str for v in vals):
                cols[name] = np.array([tables.index(table, v) for v in vals], dtype=np.uint32)
                spec = {"kind": "str", "table": table}
            elif all(type(v) is list and all(type(s) is str for s in v) for v in vals):
                cols[name] = np.array([tables.index(table, s) for v in vals for s in v], dtype=np.uint32)
                cols[name + LEN_SUFFIX] = np.array([len(v) for v in vals], dtype=np.int32)
                spec = {"kind": "str_list", "table": table}
        if spec is None:  # anything else is kept as-is
            cols[name] = list(vals)
            spec = {"kind": "object"}

    if not present.all():
        cols[name + MASK_SUFFIX] = present
        spec["has_none"] = True
    return spec


def _decode_column(name, spec, cols, tables, n):
    """Inverse of _encode_column: return the field's n per-entry values."""
    if spec["kind"] == "const":
        return [spec["value"]] * n
    present = cols[name + MASK_SUFFIX] if spec.get("has_none") else None
    m = int(present.sum()) if present is not None else n
    kind = spec["kind"]

    if kind == "dict":
        children = {k: _decode_column(f"{name}/{k}", s, cols, tables, m)
                    for k, s in spec["children"].items()}
        vals = [{k: children[k][i] for k in spec["keys"]} for i in range(m)]
    elif kind == "float":
        arr, fk = cols[name], spec["float_kind"]
        if fk in ("list", "scalar"):
            vals = arr.tolist()
        else:
            if fk == "f64":
                arr = arr.astype(np.float64)
            vals = [np.asarray(x) for x in arr]
    elif kind == "int":
        vals = cols[name].tolist()
    elif kind == "str":
        table = tables.get(spec["table"], [])
        vals = [table[i] for i in cols[name].tolist()]
    elif kind == "str_list":
        table = tables.get(spec["table"], [])
        flat = [table[i] for i in cols[name].tolist()]
        ends = np.cumsum(cols[name + LEN_SUFFIX]).tolist()
        vals = [flat[s:e] for s, e in zip([0] + ends[:-1], ends)]
    elif kind == "object":
        vals = list(cols[name])
    else:
        raise ValueError(f"Unknown column kind '{kind}' for '{name}'")

    if present is None:
        return vals
    it = iter(vals)
    return [next(it) if p else None for p in present.tolist()]


# ── per-file encode / decode ────────────────────────────────────────────────────

def compress_entries(entries, lookup, tables):
    """Turn a list of contact dicts into the compressed payload (header + columns)."""
    key_order = list(entries[0]) if entries else []
    for i, e in enumerate(entries):
        if list(e) != key_order:
            raise ValueError(f"Entry {i} has keys {list(e)}, expected {key_order}")
    key_order = [k for k in key_order if k not in DROP_FIELDS]
    if OBJ_ID_KEY in key_order:
        raise ValueError(f"Entries already have a '{OBJ_ID_KEY}' field")

    usd_root = None
    cols, fields = {}, []
    stats = {"n_float_values_rounded": 0}
    for key in key_order:
        values = [e[key] for e in entries]
        if key == USD_KEY:
            encoded = [lookup.encode(v) for v in values]
            roots = {root for _, root in encoded}
            if len(roots) > 1:
                raise ValueError(f"Mixed USD roots in one file: {sorted(roots)}")
            usd_root = roots.pop()
            spec = _encode_column(OBJ_ID_KEY, [obj_id for obj_id, _ in encoded],
                                  tables, cols, stats, use_tables=False)
            fields.append([key, OBJ_ID_KEY, spec])
        else:
            fields.append([key, key, _encode_column(key, values, tables, cols, stats)])

    header = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "n_entries": len(entries),
        "usd_root": usd_root,
        "fields": fields,  # [original key, column name, spec], in original key order
        "dropped_fields": sorted(DROP_FIELDS),
        "tables": tables.to_dict(),
        **stats,
    }
    return {"header": header, "columns": cols}


def decompress_payload(payload, lookup):
    """Inverse of compress_entries: returns the original list of contact dicts."""
    header, cols = payload["header"], payload["columns"]
    if header.get("format") != FORMAT_NAME:
        raise ValueError("Not a compressed contacts payload")
    if header["version"] != FORMAT_VERSION:
        raise ValueError(f"Unsupported format version {header['version']}")
    n = header["n_entries"]
    decoded = {}
    for key, col, spec in header["fields"]:
        vals = _decode_column(col, spec, cols, header["tables"], n)
        if key == USD_KEY:
            paths = {obj_id: lookup.decode(obj_id, header["usd_root"]) for obj_id in set(vals)}
            vals = [paths[v] for v in vals]
        decoded[key] = vals
    keys = list(decoded)
    return [{k: decoded[k][i] for k in keys} for i in range(n)]


def save_compressed(payload, path, level=6):
    data = MAGIC + zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load_columns(path):
    """Load a .cpkl file as {"header": ..., "columns": {field: array}}."""
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(MAGIC):
        raise ValueError(f"{path} is not a compressed contacts file")
    return pickle.loads(zlib.decompress(data[len(MAGIC):]))


def load_contacts(path, lookup=None):
    """Load a contacts file (.pkl or .cpkl) and return the list of contact dicts."""
    with open(path, "rb") as f:
        is_compressed = f.read(len(MAGIC)) == MAGIC
    if is_compressed:
        return decompress_payload(load_columns(path), lookup or ObjectLookup())
    with open(path, "rb") as f:
        return pickle.load(f)


def _deep_equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a.keys()) == list(b.keys()) and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and a != a:
        return b != b
    return a == b


def _without_dropped(entries):
    return [{k: v for k, v in e.items() if k not in DROP_FIELDS} for e in entries]


# ── dataset walking ─────────────────────────────────────────────────────────────

def _write_pickle(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _mirror(src, dst, in_suffix, out_suffix):
    """Return (src_file, dst_file) for data files; copy all other files across."""
    jobs = []
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        for name in sorted(files):
            s = Path(root) / name
            if rel == Path(".") and name == TABLES_FILE:
                continue
            d = Path(dst) / rel / name
            d.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(in_suffix):
                jobs.append((s, d.with_name(name[: -len(in_suffix)] + out_suffix)))
            elif not name.endswith(".tmp"):
                shutil.copy2(s, d)
    return sorted(jobs)


def compress_dataset(src, dst, lookup, verify=False, overwrite=False, level=6):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    tables_path = dst / TABLES_FILE
    tables = StringTables.load(tables_path)
    jobs = _mirror(src, dst, RAW_SUFFIX, COMPRESSED_SUFFIX)
    raw_bytes = out_bytes = 0
    for s, d in tqdm(jobs, desc="compress", unit="file"):
        if d.exists() and not overwrite:
            continue
        with open(s, "rb") as f:
            entries = pickle.load(f)
        payload = compress_entries(entries, lookup, tables)
        rounded = payload["header"]["n_float_values_rounded"]
        if rounded:
            tqdm.write(f"[WARN] {s}: {rounded} float values lost precision in the float32 conversion")
        save_compressed(payload, d, level)
        if verify:  # read the written file back, so the on-disk bytes are what gets checked
            del payload
            if not _deep_equal(_without_dropped(entries), load_contacts(d, lookup)):
                d.unlink()
                raise RuntimeError(f"Round-trip mismatch for {s}" + (" (float32 rounding)" if rounded else ""))
        del entries
        tables.save(tables_path)
        raw_bytes += s.stat().st_size
        out_bytes += d.stat().st_size
    if raw_bytes:
        print(f"Compressed {raw_bytes / 1e9:.2f} GB -> {out_bytes / 1e9:.2f} GB "
              f"({100 * out_bytes / raw_bytes:.1f}%)")
    print(f"String tables: {tables_path}")


def _compress_job(s, d, lookup, tables_path, verify, level, results):
    """Compress one file in a worker process; report (src, raw, out, rounded, error)."""
    try:
        with open(s, "rb") as f:
            entries = pickle.load(f)
        # The string tables are shared by all workers: reload, extend and save them while
        # holding the lock.  flock is released by the kernel even if the worker is killed.
        with open(str(tables_path) + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            tables = StringTables.load(tables_path)
            payload = compress_entries(entries, lookup, tables)
            tables.save(tables_path)
        rounded = payload["header"]["n_float_values_rounded"]
        save_compressed(payload, d, level)
        if verify:
            del payload
            if not _deep_equal(_without_dropped(entries), load_contacts(d, lookup)):
                d.unlink()
                raise RuntimeError(f"Round-trip mismatch for {s}" + (" (float32 rounding)" if rounded else ""))
        results.put((str(s), s.stat().st_size, d.stat().st_size, rounded, None))
    except BaseException:
        results.put((str(s), 0, 0, 0, traceback.format_exc()))


def compress_dataset_parallel(src, dst, lookup, workers, mem_gb, mem_factor,
                              verify=False, overwrite=False, level=6):
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    tables_path = dst / TABLES_FILE
    jobs = [(s, d) for s, d in _mirror(src, dst, RAW_SUFFIX, COMPRESSED_SUFFIX)
            if overwrite or not d.exists()]
    pending = deque(sorted(jobs, key=lambda j: j[0].stat().st_size))
    budget = mem_gb * 1e9
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    running = {}  # src path -> (process, estimated bytes)
    failed = []
    raw_bytes = out_bytes = 0
    bar = tqdm(total=len(pending), desc="compress", unit="file")
    while pending or running:
        while pending and len(running) < workers:
            s, d = pending[0]
            est = mem_factor * s.stat().st_size
            if running and sum(e for _, e in running.values()) + est > budget:
                break
            pending.popleft()
            p = ctx.Process(target=_compress_job,
                            args=(s, d, lookup, tables_path, verify, level, results))
            p.start()
            running[str(s)] = (p, est)
        try:
            key, raw, out, rounded, err = results.get(timeout=5)
        except queue.Empty:
            for key, (p, _) in list(running.items()):
                if not p.is_alive() and p.exitcode != 0:  # killed (e.g. out of memory) before reporting
                    running.pop(key)
                    failed.append(key)
                    tqdm.write(f"[ERROR] {key}: worker died with exit code {p.exitcode}")
                    bar.update()
            continue
        running.pop(key)[0].join()
        bar.update()
        if err:
            failed.append(key)
            tqdm.write(f"[ERROR] {key}:\n{err}")
            continue
        if rounded:
            tqdm.write(f"[WARN] {key}: {rounded} float values lost precision in the float32 conversion")
        raw_bytes += raw
        out_bytes += out
    bar.close()
    Path(str(tables_path) + ".lock").unlink(missing_ok=True)
    if raw_bytes:
        print(f"Compressed {raw_bytes / 1e9:.2f} GB -> {out_bytes / 1e9:.2f} GB "
              f"({100 * out_bytes / raw_bytes:.1f}%)")
    print(f"String tables: {tables_path}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed; rerun to retry them:\n" + "\n".join(failed))


def decompress_dataset(src, dst, lookup, overwrite=False):
    jobs = _mirror(src, dst, COMPRESSED_SUFFIX, RAW_SUFFIX)
    for s, d in tqdm(jobs, desc="decompress", unit="file"):
        if d.exists() and not overwrite:
            continue
        _write_pickle(load_contacts(s, lookup), d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["compress", "decompress"])
    p.add_argument("src", type=Path, help="Dataset root to read from")
    p.add_argument("dst", type=Path, help="Dataset root to write to (mirrors src layout)")
    p.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP, help="obj_lookup_table.jsonl")
    p.add_argument("--verify", action="store_true",
                   help="compress: decode each file again and check it matches the original "
                        "(minus the dropped fields)")
    p.add_argument("--level", type=int, default=6, help="compress: zlib level 1-9")
    p.add_argument("--overwrite", action="store_true", help="Re-process files that already exist in dst")
    p.add_argument("--workers", type=int, default=1, help="compress: number of parallel processes")
    p.add_argument("--mem-gb", type=float, default=10.0,
                   help="compress with --workers > 1: memory budget shared by running workers")
    p.add_argument("--mem-factor", type=float, default=9.0,
                   help="compress with --workers > 1: estimated peak memory per file, in multiples of its size")
    args = p.parse_args()

    if args.src.resolve() == args.dst.resolve():
        p.error("src and dst must differ")
    lookup = ObjectLookup(args.lookup)
    if args.mode == "compress" and args.workers > 1:
        compress_dataset_parallel(args.src, args.dst, lookup, args.workers, args.mem_gb, args.mem_factor,
                                  verify=args.verify, overwrite=args.overwrite, level=args.level)
    elif args.mode == "compress":
        compress_dataset(args.src, args.dst, lookup, verify=args.verify,
                         overwrite=args.overwrite, level=args.level)
    else:
        decompress_dataset(args.src, args.dst, lookup, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
