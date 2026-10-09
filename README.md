# SynREACH

Code to generate the SynREACH dataset: simulated robot–object contacts, and the affordance dataset built from them.

```
Isaac Sim rollouts ──► raw contacts ──► dataset (.pt + metadata.csv)
 pipeline/contact_loop.py   contact_data/       pipeline/generate_dataset.py
 (runs ContactSampler/scripts/*/play_*.py)
```

Contacts, objects and generated datasets are **not** in this repo. Everything needed to produce them is.

## Layout

| Path | What |
|---|---|
| `project_config.json`, `synreach_config.py` | All paths, relative to the project root (see below) |
| `pipeline/contact_loop.py` | Batch driver: for every (object, robot) pair, launches a play script, parses the Kit log into contacts, tracks per-pair targets, optionally runs several GPU workers |
| `pipeline/generate_dataset.py` | Contacts → per-(object, robot) `.pt` files + `metadata.csv` (density filter, point-cloud assignment, normal sharing, denoising, bilateral smoothing) |
| `pipeline/make_split.py` | Train/val/test split |
| `pipeline/usd_mesh.py` | USD → Open3D mesh helper used by the loop |
| `ContactSampler/` | Isaac Lab extension: env configs, contact sensor/logging, log parser (`source/`), and the `play_*.py` scripts (`scripts/`) |
| `objects/` | `obj_database.py`, `obj_lookup_table.jsonl` (object name → USD path/category), USD prep helpers (`prep_usd.py`, `collision_proxy.py`) |
| `assets/robots/` | ANYmal C, Unitree H1, Jackal, Ridgeback+Franka USD/URDF |
| `assets/policies/` | Pretrained locomotion policies (ANYmal C RSL-RL checkpoint, H1 exported policy) |
| `curobo_content/` + `scripts/install_curobo_content.py` | Custom cuRobo H1 limb IK configs and URDF |

Play-script variants, selected by `contact_loop.py` flags: `scripts/rl_games/` (IK/pursuit-driven, default for H1/RF/Jackal), `scripts/random_joint_vel/` (`--random_joints`), `scripts/locomotion/` (`--locomotion`, ANYmal C and H1), `scripts/rsl_rl/` (ANYmal C navigation policy).

## Project config

`project_config.json` holds every path as a **relative** path; `"project_root": "."` is resolved against the file's own location, so the repo can live anywhere. Override with `SYNREACH_ROOT=/path/to/SynREACH`. `kit_log_dir` is the machine-specific folder where Isaac Sim writes its Kit logs (default `~/.nvidia-omniverse/logs/Kit/Isaac-Sim/4.5`); the play scripts, the log parser and `contact_loop.py` all read it from the config, so set it to match your install.

Scripts read it with `from synreach_config import cfg` (a few lines at the top of each script put the project root on `sys.path`). `cfg` is a dict of absolute `Path`s: `project_root`, `objects_root`, `contact_data_root`, `dataset_dir`, `robots_root`, ….

## Setup

1. Install [Isaac Sim 4.5](https://docs.isaacsim.omniverse.nvidia.com) and [Isaac Lab 2.2.1](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/setup/installation/index.html), plus `pip install -r requirements.txt`.
2. Install the extension: `python -m pip install -e ContactSampler/source/ContactSampler`
3. Install [cuRobo](https://github.com/NVlabs/curobo) from source, then `python scripts/install_curobo_content.py`.
4. Provide the objects. They are not redistributed: put your USD assets under `objects/` (e.g. `objects/Assets/...`) and make `objects/obj_lookup_table.jsonl` point at them (`usd_path` is relative to the project root).

## Running

Use Isaac Lab's Python (`isaaclab.sh -p`) for anything that starts the simulator.

```bash
# 1. gather contacts -> contact_data/
python pipeline/contact_loop.py --headless --robot_name h1 --object_class chair --contacts_to_generate 100000
python pipeline/contact_loop.py --headless --robot_name Anymal_C --random_joints --num_workers 2 --gpus 0,1

# 2. build the dataset -> dataset/
python pipeline/generate_dataset.py --robot h1 --skip_existing --num_workers 4
python pipeline/make_split.py --split 70 15 15
```

A single play script can also be run directly, e.g.
`python ContactSampler/scripts/random_joint_vel/play_Anymal.py --object Rave --headless` (`--object` resolves a name through the lookup table).

`contact_loop.py --help` and `generate_dataset.py --help` list all options.

## Notes

- `generate_dataset.py` optionally reads `affordance_model/config.json` (under the project root) for a per-robot locomotion body-part filter; without that file, no such filtering is applied.
- Robot assets originate from third-party sources (ANYbotics, Unitree, Clearpath, Franka Emika via Isaac Lab / cuRobo); check their licenses before redistributing.
