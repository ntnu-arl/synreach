"""Compress / decompress a SynREACH contact dataset or affordance dataset.

Recognizes two file types automatically while mirroring ``<src>`` to ``<dst>``:

1. Contact files (``*_contacts.pkl`` <-> ``*_contacts.cpkl``):
   Each ``.pkl`` is a list of dicts, one per contact.  Compression turns it into
   one array per field ("columns") plus a small header, and zlib-compresses it:
     * ``USD_path`` -> ``obj_id`` from ``objects/obj_lookup_table.jsonl`` (with the
       machine-specific prefix stored once per file as ``usd_root``).
     * Constant per-file fields (``obj_id``, ``robot_USD_path``, ``gather_mode``, ...)
       are stored once in the header.
     * ``sensor_name`` and ``secondary_contacts`` -> indices into the shared
       ``body_part`` string table; other string fields -> per-field string tables.
     * Every float (Python float, list of floats, float64 array) -> float32.
     * Per-entry arrays are stacked, e.g. ``robot_joint_pos_history`` -> (N, 10, 19).
     * ``physx_error_ms_delta`` is dropped (see ``DROP_FIELDS``).

2. Affordance dataset files (``*.pt`` <-> ``*.cpt``, from ``pipeline/generate_dataset.py``):
   Each ``.pt`` is a dict ``{"points", "normals", "touch_data", "metadata"}``.
   Compression packs ``points`` and ``normals`` as (N, 3) float32 arrays, flattens
   the ragged ``touch_data`` list-of-lists into a per-point length array plus
   columnar bucket arrays (sharing the ``body_part`` string table for ``sensor_name``
   and storing shared tensors once), encodes ``metadata["original_usd_path"]`` via
   ``obj_id`` + ``usd_root``, and zlib-compresses the result.  Everything round-trips
   back to the original dict (including ``torch.Tensor`` and NumPy scalar dtypes).

Symlinks inside ``<src>`` (such as ``{train,val,test}/pt_files/*.pt`` created by
``pipeline/make_split.py``) are recreated as relative symlinks to the corresponding
``.cpt`` / ``.pt`` files in ``<dst>`` rather than duplicated.  Other files
(``metadata.csv``, ``.npz`` caches) are copied unchanged.

The string tables are shared across the whole dataset (append-only, saved to
``<dst>/string_tables.json``) and also embedded in every compressed file so each
file decodes on its own.  Decoding ``obj_id`` needs the object lookup table.

Usage:
    python decompress_dataset.py compress   <src_dataset> <dst_dir> [--verify] [--workers N --mem-gb GB]
    python decompress_dataset.py decompress <src_dir> <dst_dataset> [--workers N --mem-gb GB]

From Python:
    load_contacts(path)  -> original list of contact dicts (reads .pkl or .cpkl)
    load_pt(path)        -> original dataset dict (reads .pt or .cpt)
    load_columns(path)   -> {"header": ..., "columns": {field: array}} of a .cpkl or .cpt
"""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import sys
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

PT_FORMAT_NAME = "synreach_dataset_compressed"
PT_FORMAT_VERSION = 1
PT_MAGIC = b"SYNREACH_CPT\x00"
PT_RAW_SUFFIX = ".pt"
PT_COMPRESSED_SUFFIX = ".cpt"
PT_USD_KEY = "original_usd_path"
PT_REQUIRED_KEYS = {"points", "normals", "touch_data", "metadata"}

COMPRESS_SUFFIXES = {RAW_SUFFIX: COMPRESSED_SUFFIX, PT_RAW_SUFFIX: PT_COMPRESSED_SUFFIX}
DECOMPRESS_SUFFIXES = {COMPRESSED_SUFFIX: RAW_SUFFIX, PT_COMPRESSED_SUFFIX: PT_RAW_SUFFIX}

TABLES_FILE = "string_tables.json"

DEFAULT_LOOKUP = Path(__file__).resolve().parents[1] / "objects" / "obj_lookup_table.jsonl"

USD_KEY = "USD_path"
OBJ_ID_KEY = "obj_id"
# Fields removed on contact compression; they do not come back on decompress.
DROP_FIELDS = {"physx_error_ms_delta"}
# Fields that share one table, so the same body part gets the same index across files.
SHARED_TABLES = {"sensor_name": "body_part", "secondary_contacts": "body_part"}
# Suffixes of helper columns next to a field's own column.
MASK_SUFFIX = "/__present__"
LEN_SUFFIX = "/__len__"


# ── optional torch helpers (lazy-imported only for .pt / .cpt files) ───────────

def _require_torch():
    try:
        import torch
    except ImportError as e:
        raise RuntimeError(
            "PyTorch is required to read or write .pt/.cpt dataset files; "
            "run with a Python environment that has torch installed."
        ) from e
    return torch


def _is_tensor(v):
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(v, torch.Tensor)


def _torch_load_cpu(path):
    torch = _require_torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _write_pt(obj, path):
    torch = _require_torch()
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


# ── object lookup table ─────────────────────────────────────────────────────────

class ObjectLookup:
    """Maps absolute or relative USD paths to object ids and back via obj_lookup_table.jsonl."""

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


# ── array / tensor & column encoding ───────────────────────────────────────────

def _to_f32_if_f64(arr, stats):
    """Downcast float64 arrays to float32 while counting any precision-rounded values."""
    if arr.dtype == np.float64:
        a32 = arr.astype(np.float32)
        rounded = int(np.count_nonzero((a32 != arr) & ~(np.isnan(a32) & np.isnan(arr))))
        stats["n_float_values_rounded"] += rounded
        return a32
    return arr.copy()


def _tensor_to_numpy(t, stats):
    """Convert a torch.Tensor to a compact NumPy array and return (array, dtype_tag)."""
    torch = _require_torch()
    t_cpu = t.detach().cpu()
    if t_cpu.dtype == torch.bfloat16:
        return t_cpu.float().numpy().copy(), "bfloat16"
    arr = t_cpu.numpy()
    dtype_tag = str(arr.dtype)
    return _to_f32_if_f64(arr, stats), dtype_tag


def _numpy_to_tensor(arr, dtype_tag):
    """Inverse of _tensor_to_numpy: rebuild a CPU torch.Tensor with the original dtype."""
    torch = _require_torch()
    if dtype_tag == "bfloat16":
        return torch.from_numpy(np.asarray(arr, dtype=np.float32).copy()).to(torch.bfloat16)
    return torch.from_numpy(np.asarray(arr, dtype=np.dtype(dtype_tag)).copy())


def _encode_array_or_tensor(name, val, cols, stats):
    """Store a top-level Tensor or ndarray in `cols[name]` and return its spec."""
    if _is_tensor(val):
        arr, dtype_tag = _tensor_to_numpy(val, stats)
        cols[name] = arr
        return {"container": "tensor", "dtype": dtype_tag}
    if isinstance(val, np.ndarray):
        dtype_tag = str(val.dtype)
        cols[name] = _to_f32_if_f64(val, stats)
        return {"container": "ndarray", "dtype": dtype_tag}
    raise ValueError(f"Expected Tensor or ndarray for '{name}', got {type(val).__name__}")


def _decode_array_or_tensor(arr, spec):
    """Inverse of _encode_array_or_tensor."""
    if spec["container"] == "tensor":
        return _numpy_to_tensor(arr, spec["dtype"])
    if spec["container"] == "ndarray":
        return np.asarray(arr, dtype=np.dtype(spec["dtype"])).copy()
    raise ValueError(f"Unknown array container '{spec['container']}'")


def _all_floats(v):
    """True if v is a non-empty (nested) list whose leaves are all Python floats."""
    if not isinstance(v, list) or not v:
        return False
    return all(_all_floats(x) if isinstance(x, list) else type(x) is float for x in v)


def _float_kind(v):
    """How a float value is stored originally: 'scalar', 'list', 'f64', 'f32', 'np_f64', 'np_f32' or None."""
    if type(v) is float:
        return "scalar"
    if isinstance(v, np.floating):
        return {np.dtype(np.float64): "np_f64", np.dtype(np.float32): "np_f32"}.get(v.dtype)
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
        if kind == "np_f32":
            return np.asarray(vals, dtype=np.float32), 0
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
    elif all(type(v) is tuple for v in vals) and len({len(v) for v in vals}) == 1:
        arity = len(vals[0])
        spec = {"kind": "tuple", "children": [
            _encode_column(f"{name}/{idx}", [v[idx] for v in vals], tables, cols, stats, use_tables)
            for idx in range(arity)]}
    elif _is_tensor(vals[0]) and all(v is vals[0] for v in vals):
        # Single shared Tensor referenced by every entry (e.g. magnitudes_before_normalize).
        arr, dtype_tag = _tensor_to_numpy(vals[0], stats)
        cols[name] = arr
        spec = {"kind": "shared_tensor", "dtype": dtype_tag}
    elif all(_is_tensor(v) for v in vals) and len({(v.dtype, tuple(v.shape)) for v in vals}) == 1:
        per_entry = [_tensor_to_numpy(v, stats) for v in vals]
        cols[name] = np.stack([a for a, _ in per_entry])
        spec = {"kind": "tensor", "dtype": per_entry[0][1]}
    elif len(vals) > 1 and isinstance(vals[0], np.ndarray) and all(v is vals[0] for v in vals):
        cols[name] = _to_f32_if_f64(vals[0], stats)
        spec = {"kind": "shared_ndarray", "dtype": str(vals[0].dtype)}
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
        if spec is None and all(isinstance(v, np.integer) for v in vals) and len({type(v) for v in vals}) == 1:
            dt = vals[0].dtype
            cols[name] = np.asarray(vals, dtype=dt)
            spec = {"kind": "np_int", "dtype": str(dt)}
        if spec is None and use_tables:
            leaf = name.rsplit("/", 1)[-1]
            table = SHARED_TABLES.get(name) or SHARED_TABLES.get(leaf, name)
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
    elif kind == "tuple":
        children = [_decode_column(f"{name}/{idx}", s, cols, tables, m)
                    for idx, s in enumerate(spec["children"])]
        vals = [tuple(ch[i] for ch in children) for i in range(m)]
    elif kind == "shared_tensor":
        vals = [_numpy_to_tensor(cols[name], spec["dtype"])] * m
    elif kind == "tensor":
        stacked = _numpy_to_tensor(cols[name], spec["dtype"])
        vals = [stacked[i].clone() for i in range(m)]
    elif kind == "shared_ndarray":
        vals = [np.asarray(cols[name], dtype=np.dtype(spec["dtype"])).copy()] * m
    elif kind == "float":
        arr, fk = cols[name], spec["float_kind"]
        if fk in ("list", "scalar"):
            vals = arr.tolist()
        elif fk == "np_f32":
            vals = list(np.asarray(arr, dtype=np.float32))
        elif fk == "np_f64":
            vals = list(np.asarray(arr, dtype=np.float64))
        else:
            if fk == "f64":
                arr = arr.astype(np.float64)
            vals = [np.asarray(x) for x in arr]
    elif kind == "int":
        vals = cols[name].tolist()
    elif kind == "np_int":
        vals = list(np.asarray(cols[name], dtype=np.dtype(spec["dtype"])))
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


# ── per-file encode / decode: contact files (.pkl <-> .cpkl) ───────────────────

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


# ── per-file encode / decode: affordance dataset files (.pt <-> .cpt) ──────────

def _is_dataset_pt(obj):
    return (isinstance(obj, dict)
            and PT_REQUIRED_KEYS <= set(obj)
            and isinstance(obj["touch_data"], list)
            and isinstance(obj["metadata"], dict))


def compress_pt(sample, lookup, tables):
    """Turn a generate_dataset.py .pt dict into a compressed payload (header + columns)."""
    if not _is_dataset_pt(sample):
        got = list(sample) if isinstance(sample, dict) else type(sample).__name__
        raise ValueError(
            f"Not a SynREACH dataset .pt dict (expected keys {sorted(PT_REQUIRED_KEYS)}, got {got})"
        )

    touch_data = sample["touch_data"]
    for i, row in enumerate(touch_data):
        if not isinstance(row, list) or not all(isinstance(b, dict) for b in row):
            raise ValueError(f"touch_data[{i}] must be a list of dicts")

    cols = {}
    stats = {"n_float_values_rounded": 0}

    points_spec = _encode_array_or_tensor("points", sample["points"], cols, stats)
    normals_spec = _encode_array_or_tensor("normals", sample["normals"], cols, stats)

    lengths = np.array([len(row) for row in touch_data], dtype=np.int32)
    cols["touch_data" + LEN_SUFFIX] = lengths
    flat_buckets = [b for row in touch_data for b in row]
    bucket_keys = list(flat_buckets[0]) if flat_buckets else []
    for idx, b in enumerate(flat_buckets):
        if list(b) != bucket_keys:
            raise ValueError(f"touch_data bucket {idx} has keys {list(b)}, expected {bucket_keys}")

    touch_fields = []
    for key in bucket_keys:
        col_name = f"touch_data/{key}"
        values = [b[key] for b in flat_buckets]
        touch_fields.append([key, col_name, _encode_column(col_name, values, tables, cols, stats)])

    usd_root = None
    meta_items = []
    for k, v in sample["metadata"].items():
        if k == PT_USD_KEY and isinstance(v, str):
            obj_id, usd_root = lookup.encode(v)
            meta_items.append([k, "usd_lookup", obj_id])
        else:
            meta_items.append([k, "literal", v])

    top_keys = list(sample.keys())
    extra_specs = {}
    for k in top_keys:
        if k in PT_REQUIRED_KEYS:
            continue
        val = sample[k]
        if _is_tensor(val) or isinstance(val, np.ndarray):
            extra_specs[k] = _encode_array_or_tensor(f"extra/{k}", val, cols, stats)
        else:
            extra_specs[k] = {"container": "literal", "value": val}

    header = {
        "format": PT_FORMAT_NAME,
        "version": PT_FORMAT_VERSION,
        "top_keys": top_keys,
        "n_points": len(touch_data),
        "n_buckets": len(flat_buckets),
        "points_spec": points_spec,
        "normals_spec": normals_spec,
        "touch_fields": touch_fields,
        "metadata": meta_items,
        "usd_root": usd_root,
        "extra_specs": extra_specs,
        "tables": tables.to_dict(),
        **stats,
    }
    return {"header": header, "columns": cols}


def decompress_pt_payload(payload, lookup):
    """Inverse of compress_pt: returns the original dataset .pt dict."""
    header, cols = payload["header"], payload["columns"]
    if header.get("format") != PT_FORMAT_NAME:
        raise ValueError("Not a compressed dataset .pt payload")
    if header["version"] != PT_FORMAT_VERSION:
        raise ValueError(f"Unsupported dataset format version {header['version']}")

    points = _decode_array_or_tensor(cols["points"], header["points_spec"])
    normals = _decode_array_or_tensor(cols["normals"], header["normals_spec"])

    lengths = cols["touch_data" + LEN_SUFFIX]
    n_buckets = header["n_buckets"]
    if n_buckets == 0 or not header["touch_fields"]:
        flat_buckets = [{} for _ in range(n_buckets)]
    else:
        decoded_cols = {}
        for key, col_name, spec in header["touch_fields"]:
            decoded_cols[key] = _decode_column(col_name, spec, cols, header["tables"], n_buckets)
        b_keys = list(decoded_cols)
        flat_buckets = [{k: decoded_cols[k][i] for k in b_keys} for i in range(n_buckets)]

    ends = np.cumsum(lengths).tolist()
    touch_data = [flat_buckets[s:e] for s, e in zip([0] + ends[:-1], ends)]

    meta = {}
    for k, kind, val in header["metadata"]:
        meta[k] = lookup.decode(val, header["usd_root"]) if kind == "usd_lookup" else val

    known = {
        "points": points,
        "normals": normals,
        "touch_data": touch_data,
        "metadata": meta,
    }
    out = {}
    for k in header["top_keys"]:
        if k in known:
            out[k] = known[k]
        else:
            espec = header["extra_specs"][k]
            if espec["container"] == "literal":
                out[k] = espec["value"]
            else:
                out[k] = _decode_array_or_tensor(cols[f"extra/{k}"], espec)
    return out


# ── on-disk read / write & equality check ──────────────────────────────────────

def save_compressed(payload, path, level=6):
    magic = PT_MAGIC if payload["header"].get("format") == PT_FORMAT_NAME else MAGIC
    data = magic + zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load_columns(path):
    """Load a .cpkl or .cpt file as {"header": ..., "columns": {field: array}}."""
    with open(path, "rb") as f:
        data = f.read()
    for magic in (MAGIC, PT_MAGIC):
        if data.startswith(magic):
            return pickle.loads(zlib.decompress(data[len(magic):]))
    raise ValueError(f"{path} is not a compressed SynREACH file (.cpkl or .cpt)")


def load_contacts(path, lookup=None):
    """Load a contacts file (.pkl or .cpkl) and return the list of contact dicts."""
    p = Path(path)
    if not p.exists() and p.suffix == RAW_SUFFIX:
        alt = p.with_suffix(COMPRESSED_SUFFIX)
        if alt.exists():
            p = alt
    with open(p, "rb") as f:
        is_compressed = f.read(len(MAGIC)) == MAGIC
    if is_compressed:
        return decompress_payload(load_columns(p), lookup or ObjectLookup())
    with open(p, "rb") as f:
        return pickle.load(f)


def load_pt(path, lookup=None):
    """Load an affordance dataset file (.pt or .cpt) and return the original dict."""
    p = Path(path)
    if not p.exists() and p.suffix == PT_RAW_SUFFIX:
        alt = p.with_suffix(PT_COMPRESSED_SUFFIX)
        if alt.exists():
            p = alt
    with open(p, "rb") as f:
        is_compressed = f.read(len(PT_MAGIC)) == PT_MAGIC
    if is_compressed:
        return decompress_pt_payload(load_columns(p), lookup or ObjectLookup())
    return _torch_load_cpu(p)


def _deep_equal(a, b, _seen=None):
    if _seen is None:
        _seen = set()
    if _is_tensor(a) or _is_tensor(b):
        if not (_is_tensor(a) and _is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape):
            return False
        pair = (id(a), id(b))
        if pair in _seen:
            return True
        torch = _require_torch()
        a_np = a.detach().cpu().float().numpy() if a.dtype == torch.bfloat16 else a.detach().cpu().numpy()
        b_np = b.detach().cpu().float().numpy() if b.dtype == torch.bfloat16 else b.detach().cpu().numpy()
        eq = np.array_equal(a_np, b_np, equal_nan=a.is_floating_point())
        if eq:
            _seen.add(pair)
        return eq
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.dtype == b.dtype and a.shape == b.shape):
            return False
        pair = (id(a), id(b))
        if pair in _seen:
            return True
        eq = np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
        if eq:
            _seen.add(pair)
        return eq
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a.keys()) == list(b.keys()) and all(_deep_equal(a[k], b[k], _seen) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y, _seen) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) and a != a:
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


def _write_symlink(target, path):
    tmp = Path(str(path) + ".tmp")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp)
    os.replace(tmp, path)


def _map_suffix(path, suffix_map):
    name = path.name
    for in_suf, out_suf in suffix_map.items():
        if name.endswith(in_suf):
            return path.with_name(name[: -len(in_suf)] + out_suf), True
    return path, False


def _mirror(src, dst, suffix_map, overwrite=False):
    """Return (src_file, dst_file) for data files; copy or symlink all other files across."""
    src = Path(src)
    dst = Path(dst)
    if src.is_file():
        mapped_src, matched = _map_suffix(src, suffix_map)
        if not matched:
            raise ValueError(f"Unsupported file type '{src.suffix}' for {src} "
                             f"(expected one of {sorted(suffix_map)})")
        if dst.is_dir() or dst.suffix == "":
            d = dst / mapped_src.name
        else:
            d = dst
        d.parent.mkdir(parents=True, exist_ok=True)
        return [(src, d)]

    src_resolved = src.resolve()
    jobs = []
    for root, _, files in os.walk(src):
        rel = Path(root).relative_to(src)
        for name in sorted(files):
            if rel == Path(".") and name == TABLES_FILE:
                continue
            if name.endswith(".tmp") or name == TABLES_FILE + ".lock":
                continue
            s = Path(root) / name
            d = dst / rel / name
            d.parent.mkdir(parents=True, exist_ok=True)
            if s.is_symlink():
                d_out, _ = _map_suffix(d, suffix_map)
                if (d_out.exists() or d_out.is_symlink()) and not overwrite:
                    continue
                raw_target = os.readlink(s)
                joined = Path(os.path.normpath(os.path.join(s.parent.resolve(), raw_target)))
                t_parent = joined.parent.resolve() if joined.parent.exists() else joined.parent
                abs_target = t_parent / joined.name
                try:
                    rel_target = abs_target.relative_to(src_resolved)
                except ValueError:
                    link_target = raw_target
                else:
                    mapped_rel, _ = _map_suffix(rel_target, suffix_map)
                    link_target = os.path.relpath(dst / mapped_rel, d_out.parent)
                _write_symlink(link_target, d_out)
                continue
            d_out, matched = _map_suffix(d, suffix_map)
            if matched:
                jobs.append((s, d_out))
            elif overwrite or not d.exists():
                shutil.copy2(s, d)
    return sorted(jobs)


def _load_raw_for_compress(path, worker=False):
    if path.suffix == PT_RAW_SUFFIX:
        torch = _require_torch()
        if worker:
            torch.set_num_threads(1)
        return _torch_load_cpu(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def _encode_raw_for_compress(path, raw_obj, lookup, tables):
    if path.suffix == PT_RAW_SUFFIX:
        return compress_pt(raw_obj, lookup, tables)
    return compress_entries(raw_obj, lookup, tables)


def _verify_compressed_file(src_path, raw_obj, dst_path, lookup):
    if src_path.suffix == PT_RAW_SUFFIX:
        return _deep_equal(raw_obj, load_pt(dst_path, lookup))
    return _deep_equal(_without_dropped(raw_obj), load_contacts(dst_path, lookup))


def _decompress_one_file(src_path, dst_path, lookup, worker=False):
    with open(src_path, "rb") as f:
        head = f.read(max(len(MAGIC), len(PT_MAGIC)))
    if head.startswith(PT_MAGIC) or src_path.suffix == PT_COMPRESSED_SUFFIX:
        torch = _require_torch()
        if worker:
            torch.set_num_threads(1)
        _write_pt(load_pt(src_path, lookup), dst_path)
    else:
        _write_pickle(load_contacts(src_path, lookup), dst_path)


def _tables_path_for(src, dst):
    src, dst = Path(src), Path(dst)
    if src.is_file() and not (dst.is_dir() or dst.suffix == ""):
        return dst.parent / TABLES_FILE
    return dst / TABLES_FILE


def compress_dataset(src, dst, lookup, verify=False, overwrite=False, level=6):
    tables_path = _tables_path_for(src, dst)
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables = StringTables.load(tables_path)
    jobs = _mirror(src, dst, COMPRESS_SUFFIXES, overwrite=overwrite)
    raw_bytes = out_bytes = 0
    for s, d in tqdm(jobs, desc="compress", unit="file"):
        if d.exists() and not overwrite:
            continue
        raw_obj = _load_raw_for_compress(s)
        payload = _encode_raw_for_compress(s, raw_obj, lookup, tables)
        rounded = payload["header"]["n_float_values_rounded"]
        if rounded:
            tqdm.write(f"[WARN] {s}: {rounded} float values lost precision in the float32 conversion")
        save_compressed(payload, d, level)
        if verify:  # read the written file back, so the on-disk bytes are what gets checked
            del payload
            if not _verify_compressed_file(s, raw_obj, d, lookup):
                d.unlink()
                raise RuntimeError(f"Round-trip mismatch for {s}" + (" (float32 rounding)" if rounded else ""))
        del raw_obj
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
        raw_obj = _load_raw_for_compress(s, worker=True)
        # The string tables are shared by all workers: reload, extend and save them while
        # holding the lock.  flock is released by the kernel even if the worker is killed.
        with open(str(tables_path) + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            tables = StringTables.load(tables_path)
            payload = _encode_raw_for_compress(s, raw_obj, lookup, tables)
            tables.save(tables_path)
        rounded = payload["header"]["n_float_values_rounded"]
        save_compressed(payload, d, level)
        if verify:
            del payload
            if not _verify_compressed_file(s, raw_obj, d, lookup):
                d.unlink()
                raise RuntimeError(f"Round-trip mismatch for {s}" + (" (float32 rounding)" if rounded else ""))
        results.put((str(s), s.stat().st_size, d.stat().st_size, rounded, None))
    except BaseException:
        results.put((str(s), 0, 0, 0, traceback.format_exc()))


def _run_parallel_jobs(pending, workers, budget, mem_factor, desc, spawn_fn):
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    running = {}  # src path -> (process, estimated bytes)
    failed = []
    in_bytes = out_bytes = 0
    bar = tqdm(total=len(pending), desc=desc, unit="file")
    while pending or running:
        while pending and len(running) < workers:
            s, d = pending[0]
            est = mem_factor * s.stat().st_size
            if running and sum(e for _, e in running.values()) + est > budget:
                break
            pending.popleft()
            p = spawn_fn(ctx, s, d, results)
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
        in_bytes += raw
        out_bytes += out
    bar.close()
    return in_bytes, out_bytes, failed


def compress_dataset_parallel(src, dst, lookup, workers, mem_gb, mem_factor,
                              verify=False, overwrite=False, level=6):
    tables_path = _tables_path_for(src, dst)
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(s, d) for s, d in _mirror(src, dst, COMPRESS_SUFFIXES, overwrite=overwrite)
            if overwrite or not d.exists()]
    pending = deque(sorted(jobs, key=lambda j: j[0].stat().st_size))

    def spawn(ctx, s, d, results):
        return ctx.Process(target=_compress_job,
                           args=(s, d, lookup, tables_path, verify, level, results))

    raw_bytes, out_bytes, failed = _run_parallel_jobs(
        pending, workers, mem_gb * 1e9, mem_factor, "compress", spawn
    )
    Path(str(tables_path) + ".lock").unlink(missing_ok=True)
    if raw_bytes:
        print(f"Compressed {raw_bytes / 1e9:.2f} GB -> {out_bytes / 1e9:.2f} GB "
              f"({100 * out_bytes / raw_bytes:.1f}%)")
    print(f"String tables: {tables_path}")
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed; rerun to retry them:\n" + "\n".join(failed))


def decompress_dataset(src, dst, lookup, overwrite=False):
    jobs = _mirror(src, dst, DECOMPRESS_SUFFIXES, overwrite=overwrite)
    for s, d in tqdm(jobs, desc="decompress", unit="file"):
        if d.exists() and not overwrite:
            continue
        _decompress_one_file(s, d, lookup)


def _decompress_job(s, d, lookup, results):
    try:
        _decompress_one_file(s, d, lookup, worker=True)
        results.put((str(s), s.stat().st_size, d.stat().st_size, 0, None))
    except BaseException:
        results.put((str(s), 0, 0, 0, traceback.format_exc()))


def decompress_dataset_parallel(src, dst, lookup, workers, mem_gb, mem_factor, overwrite=False):
    jobs = [(s, d) for s, d in _mirror(src, dst, DECOMPRESS_SUFFIXES, overwrite=overwrite)
            if overwrite or not d.exists()]
    pending = deque(sorted(jobs, key=lambda j: j[0].stat().st_size))

    def spawn(ctx, s, d, results):
        return ctx.Process(target=_decompress_job, args=(s, d, lookup, results))

    _, _, failed = _run_parallel_jobs(
        pending, workers, mem_gb * 1e9, mem_factor, "decompress", spawn
    )
    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed; rerun to retry them:\n" + "\n".join(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["compress", "decompress"])
    p.add_argument("src", type=Path, help="Dataset root (or single file) to read from")
    p.add_argument("dst", type=Path, help="Dataset root (or single file) to write to (mirrors src layout)")
    p.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP, help="obj_lookup_table.jsonl")
    p.add_argument("--verify", action="store_true",
                   help="compress: decode each file again and check it matches the original "
                        "(minus the dropped fields)")
    p.add_argument("--level", type=int, default=6, help="compress: zlib level 1-9")
    p.add_argument("--overwrite", action="store_true", help="Re-process files that already exist in dst")
    p.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes")
    p.add_argument("--mem-gb", type=float, default=10.0,
                   help="with --workers > 1: memory budget shared by running workers")
    p.add_argument("--mem-factor", type=float, default=9.0,
                   help="with --workers > 1: estimated peak memory per file, in multiples of its size")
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
    elif args.workers > 1:
        decompress_dataset_parallel(args.src, args.dst, lookup, args.workers, args.mem_gb, args.mem_factor,
                                    overwrite=args.overwrite)
    else:
        decompress_dataset(args.src, args.dst, lookup, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
