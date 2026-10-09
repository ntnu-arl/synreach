"""Install SynREACH's custom cuRobo robot configs (H1 limb IK solvers) into the active cuRobo.

The play scripts load `unitree_h1_{la,ra,lh,rh}.yml` through cuRobo's `get_robot_configs_path()`,
and those files point at an H1 URDF. This copies both into the installed cuRobo package and fills
in the `${CUROBO_CONTENT}` placeholder with that package's content directory.

    python scripts/install_curobo_content.py
"""
import shutil
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synreach_config import cfg

from curobo.util_file import get_assets_path, get_robot_configs_path

src = cfg["curobo_content_root"]
configs_dst = Path(get_robot_configs_path())
content_dst = Path(get_assets_path()).parent  # .../curobo/content

for yml in sorted((src / "configs/robot").glob("*.yml")):
    text = yml.read_text().replace("${CUROBO_CONTENT}", str(content_dst))
    (configs_dst / yml.name).write_text(text)
    print(f"[config] {configs_dst / yml.name}")

shutil.copytree(src / "assets/robot/h1_description", content_dst / "assets/robot/h1_description", dirs_exist_ok=True)
print(f"[assets] {content_dst / 'assets/robot/h1_description'}")
