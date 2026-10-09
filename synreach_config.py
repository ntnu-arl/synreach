"""Project paths for SynREACH.

Every path in ``project_config.json`` is relative to the project root. The root is the directory
holding ``project_config.json`` (``"project_root": "."``); set ``SYNREACH_ROOT`` to point at a
different checkout, or give an absolute ``project_root``. ``kit_log_dir`` (where Isaac Sim writes
its Kit logs, read by the play scripts and ``contact_loop.py``) may be absolute or ``~``-prefixed;
set it to match your Isaac Sim install.

Importing this module puts the project root on ``sys.path`` so ``objects.*`` is importable.
Scripts anywhere in the repo bootstrap it with::

    import sys, pathlib
    sys.path.insert(0, str(next(p for p in pathlib.Path(__file__).resolve().parents
                                if (p / "project_config.json").exists())))
    from synreach_config import cfg
"""

import json
import os
import sys
from pathlib import Path

CONFIG_NAME = "project_config.json"


def _find_config():
    env_root = os.environ.get("SYNREACH_ROOT")
    if env_root:
        path = Path(env_root).expanduser().resolve() / CONFIG_NAME
        if not path.exists():
            raise FileNotFoundError(f"SYNREACH_ROOT={env_root} has no {CONFIG_NAME}")
        return path
    for parent in Path(__file__).resolve().parents:
        if (parent / CONFIG_NAME).exists():
            return parent / CONFIG_NAME
    raise FileNotFoundError(f"Could not find {CONFIG_NAME} above {__file__}")


def get_config():
    """Load project_config.json and return a dict of absolute Path objects."""
    config_path = _find_config()
    with open(config_path) as f:
        data = json.load(f)

    root = (config_path.parent / data.get("project_root", ".")).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    def rel(key):
        return root / data[key]

    kit_log_dir = Path(data["kit_log_dir"]).expanduser()
    if not kit_log_dir.is_absolute():
        kit_log_dir = root / kit_log_dir

    contact_sampler = rel("contact_sampler_subdir")
    robots = rel("robots_subdir")
    curobo_content = rel("curobo_content_subdir")
    return {
        "project_root": root,
        "objects_root": rel("objects_subdir"),
        "obj_db_path": rel("obj_lookup_file"),
        "contact_data_root": rel("contact_data_subdir"),
        "dataset_dir": rel("dataset_dir"),
        "dataset_dir_merged": rel("dataset_dir_merged"),
        "render_output_dir": rel("render_output_subdir"),
        "robots_root": robots,
        "contact_sampler_root": contact_sampler,
        "play_scripts_root": contact_sampler / "scripts",
        "parse_log_script": contact_sampler / "source/ContactSampler/ContactSampler/tasks/manager_based/contactsampler/mdp/parse_log.py",
        "curobo_content_root": curobo_content,
        "anymal_c_checkpoint": root / data["policies"]["anymal_c"],
        "h1_policy": root / data["policies"]["h1"],
        "kit_log_dir": kit_log_dir,
    }


cfg = get_config()
