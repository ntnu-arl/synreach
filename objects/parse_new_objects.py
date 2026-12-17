"""Register new USD assets from a directory into objects/obj_lookup_table.jsonl.

Scans a target folder (which must live inside the project root, typically under ``objects/``)
for USD assets:
  * Direct ``*.usd`` files in the folder are registered individually.
  * Each subdirectory is searched recursively for ``*.usd`` files; if multiple USDs are found in
    one object subdirectory, an interactive prompt asks which one to use.

Usage:
    python objects/parse_new_objects.py objects/my_dataset/chair
    python objects/parse_new_objects.py objects/my_dataset/chair --category chair --source MyDataset
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg

import argparse
import json
import os
import uuid
from pathlib import Path

from objects.obj_database import ObjectDatabase


def generate_short_id() -> str:
    """Generate an 8-character random hex ID."""
    return uuid.uuid4().hex[:8]


def _prompt_usd_choice(object_folder_name: str, usd_choices: list[str]) -> str | None:
    try:
        import questionary
    except ImportError:
        print("Error: The 'questionary' module is required when a folder contains multiple USD files.")
        print("Install it in your Isaac Lab environment with: pip install questionary")
        sys.exit(1)

    print(f"\n📂 [{object_folder_name}] Multiple USDs found.")
    return questionary.select(
        "Choose which USD file to use:",
        choices=usd_choices,
        pointer="👉",
    ).ask()


def main():
    parser = argparse.ArgumentParser(
        description="Scan a folder of new USD assets and append entries to objects/obj_lookup_table.jsonl."
    )
    parser.add_argument(
        "source_dir",
        type=str,
        help="Folder containing new USD files (or one subfolder per object). Must be inside the project root (e.g. objects/my_assets/chair).",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Object category stored in obj_lookup_table.jsonl (default: name of source_dir).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="Custom",
        help="Dataset/source tag stored in obj_lookup_table.jsonl (default: 'Custom').",
    )
    args = parser.parse_args()

    project_root = Path(cfg["project_root"]).resolve()
    jsonl_path = Path(cfg["obj_db_path"]).resolve()
    source_dir = Path(args.source_dir).resolve()

    if not source_dir.exists() or not source_dir.is_dir():
        sys.exit(f"Error: The directory '{args.source_dir}' does not exist.")

    try:
        source_dir.relative_to(project_root)
    except ValueError:
        sys.exit(
            f"Error: '{source_dir}' must live inside the project root ('{project_root}'), "
            f"e.g. under '{cfg['objects_root']}', so relative usd_path entries resolve portably."
        )

    object_category = args.category or source_dir.name

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if not jsonl_path.exists():
        jsonl_path.touch()

    print(f"Loading existing database from {jsonl_path}...")
    db = ObjectDatabase(str(jsonl_path))
    print(f"Loaded {len(db.by_name)} existing objects.")

    def _is_candidate_usd(p: Path) -> bool:
        return p.is_file() and p.suffix == ".usd" and not p.name.startswith("backup_")

    added = 0
    with open(jsonl_path, "a", encoding="utf-8") as jsonl_file:
        # 1. Direct .usd files in source_dir
        for usd in sorted(p for p in source_dir.iterdir() if _is_candidate_usd(p)):
            chosen_usd = usd.resolve().relative_to(project_root).as_posix()
            object_name = usd.stem
            if object_name in db.by_name:
                print(f"⏭️  Skipping '{object_name}': Already exists in database.")
                continue
            entry = {
                "id": generate_short_id(),
                "name": object_name,
                "usd_path": chosen_usd,
                "category": object_category,
                "source": args.source,
                "Ignore": False,
                "preprocessed": False,
            }
            jsonl_file.write(json.dumps(entry) + "\n")
            db.by_name[object_name] = entry
            added += 1
            print(f"✅ Added '{object_name}' ({chosen_usd})")

        # 2. Subdirectories (one folder per object)
        for item in sorted(p for p in source_dir.iterdir() if p.is_dir()):
            object_folder_name = item.name
            usd_files = sorted(p for p in item.rglob("*.usd") if _is_candidate_usd(p))

            if not usd_files:
                print(f"⚠️  Skipping '{object_folder_name}': No .usd files found.")
                continue

            choices_map = {}
            for usd in usd_files:
                full_usd_path = usd.resolve()
                display_path = full_usd_path.relative_to(item.resolve()).as_posix()
                json_path = full_usd_path.relative_to(project_root).as_posix()
                choices_map[display_path] = json_path

            usd_choices = list(choices_map.keys())
            if len(usd_choices) == 1:
                chosen_display = usd_choices[0]
                chosen_usd = choices_map[chosen_display]
                print(f"\n📂 [{object_folder_name}] Only one USD found. Auto-selecting:")
                print(f"   -> {chosen_display}")
            else:
                chosen_display = _prompt_usd_choice(object_folder_name, usd_choices)
                if not chosen_display:
                    print("Process cancelled by user.")
                    break
                chosen_usd = choices_map[chosen_display]

            object_name = Path(chosen_usd).stem
            if object_name in db.by_name:
                print(f"⏭️  Skipping '{object_name}': Already exists in database.")
                continue

            entry = {
                "id": generate_short_id(),
                "name": object_name,
                "usd_path": chosen_usd,
                "category": object_category,
                "source": args.source,
                "Ignore": False,
                "preprocessed": False,
            }
            jsonl_file.write(json.dumps(entry) + "\n")
            db.by_name[object_name] = entry
            added += 1
            print(f"✅ Added '{object_name}' ({chosen_usd})")

    print(f"\nProcessing complete! Added {added} new object(s) to {jsonl_path}.")


if __name__ == "__main__":
    import sys
    main()
