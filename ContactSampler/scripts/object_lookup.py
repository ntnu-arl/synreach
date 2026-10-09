# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""--object NAME -> --usd_path for the play_* scripts, via objects/obj_lookup_table.jsonl.

Pure Python (no Isaac Sim imports), so it runs before AppLauncher and a typo fails in a second
instead of after the simulator boots.

Usage from a play script:

    object_lookup.add_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    object_lookup.apply(args_cli)          # sets args_cli.usd_path if --object was given
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import difflib
import json
import os
import sys

REPO_ROOT = str(cfg["project_root"])


def add_args(parser):
    parser.add_argument("--object", type=str, default=None,
                        help="Object NAME from objects/obj_lookup_table.jsonl (e.g. Rave, Bevo; "
                             "case-insensitive), resolved to its --usd_path. Overrides --usd_path.")
    return parser


def resolve_object_usd(name: str) -> str:
    """Object name -> absolute USD path via objects/obj_lookup_table.jsonl."""
    rows = {}
    with open(os.path.join(REPO_ROOT, "objects", "obj_lookup_table.jsonl")) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["name"].lower()] = row
    row = rows.get(name.lower())
    if row is None:
        close = difflib.get_close_matches(name.lower(), list(rows), n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(rows[c]['name'] for c in close)}?" if close else ""
        sys.exit(f"[ERROR] --object {name!r} not in objects/obj_lookup_table.jsonl.{hint}")
    if row.get("Ignore", False):
        print(f"[WARN] --object {row['name']} is marked Ignore in the lookup table; using it anyway.")
    path = row["usd_path"]
    path = path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] --object {row['name']} resolves to {path}, which does not exist.")
    return path


def apply(args_cli):
    """Resolve --object (if given) into args_cli.usd_path."""
    if args_cli.object is not None:
        args_cli.usd_path = resolve_object_usd(args_cli.object)
        print(f"[INFO] --object {args_cli.object} -> {args_cli.usd_path}")
