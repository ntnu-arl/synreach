# SynREACH

**SynREACH: A Synthetic Dataset and Benchmark for Embodiment-Conditioned Motion-Inducing Contactability**

[**Project Website**](https://ntnu-arl.github.io/synreach/) | [**Paper (arXiv)**](https://arxiv.org/abs/2612.24500v1) | [**Dataset (Hugging Face)**](https://huggingface.co/datasets/ntnu-arl/synreach/tree/main)

Code to generate the **SynREACH** dataset: simulated robot–object contacts in Isaac Sim, and the multi-embodiment affordance dataset built from them.

```text
Isaac Sim rollouts ──► raw contacts ──► affordance dataset (.pt + metadata.csv)
 pipeline/contact_loop.py   contact_data/     pipeline/generate_dataset.py
 (launches ContactSampler/scripts/*/play_*.py)     └─► dataset_merged/ or dataset_unmerged/
```

Contacts, object USDs, and generated datasets are **not** stored in this repository. Released data and a full breakdown of all contact and affordance data fields are available on [Hugging Face](https://huggingface.co/datasets/ntnu-arl/synreach/tree/main).

---

## Layout

| Path | Description |
|---|---|
| `project_config.json`, `synreach_config.py` | Central relative path configuration resolved against the project root |
| `pipeline/contact_loop.py` | Batch simulation driver: launches `play_*.py` per `(object, robot)` pair, parses Kit logs into `contact_data/`, tracks contact targets, and coordinates multi-GPU workers |
| `pipeline/generate_dataset.py` | Raw contacts → per-`(object, robot)` `.pt` files + `metadata.csv` (sensor merging, small-displacement & kNN density filtering, HPR point-cloud sampling, normal-aware contact sharing, bilateral smoothing) |
| `pipeline/make_split.py` | Stratified object-level train/val/test split (`{train,val,test}/pt_files/` symlinks + `metadata.csv`) |
| `pipeline/usd_mesh.py` | USD → Open3D triangle mesh helper used by `contact_loop.py` |
| `scripts/decompress_dataset.py` | Compress / decompress contact files (`.pkl` ↔ `.cpkl`) and affordance files (`.pt` ↔ `.cpt`), plus Python loader helpers (`load_contacts`, `load_pt`) |
| `ContactSampler/` | Isaac Lab extension: environment configs, contact sensors/logging, Kit log parser (`source/`), and `play_*.py` rollout scripts (`scripts/random_joint_vel/`, `scripts/locomotion/`) |
| `objects/` | `obj_database.py`, `obj_lookup_table.jsonl`, new-asset registration (`parse_new_objects.py`), and USD physics/collision preparation (`prep_usd.py`, `collision_proxy.py`, `_blender_shrinkwrap.py`) |
| `assets/robots/` | ANYmal C (`anymal_c`), Unitree H1 (`h1`), Clearpath Jackal (`jackal_basic`), and Ridgeback+Franka (`ridgeback_franka`) USD/URDF assets |
| `assets/policies/` | Pretrained locomotion policies (ANYmal C RSL-RL checkpoint, H1 exported JIT policy) |
| `curobo_content/` + `scripts/install_curobo_content.py` | Custom cuRobo robot IK configs and H1 URDF assets |

---

## Project Config

`project_config.json` stores all directories relative to `"project_root": "."` (resolved from `project_config.json`'s own directory, or overridden via `SYNREACH_ROOT=/path/to/synreach`):

- `contact_data/` — raw per-`(object, robot)` contact pickles and `metadata.csv`
- `dataset_merged/` — default output of `generate_dataset.py` (`--merge merge_all`)
- `dataset_unmerged/` — output of `generate_dataset.py` when `--merge urdf` or `--merge none` is used
- `kit_log_dir` — machine-specific directory where Isaac Sim writes Kit logs (default `~/.nvidia-omniverse/logs/Kit/Isaac-Sim/4.5`); update this if your Isaac Sim installation logs elsewhere.

---

## Setup

**All scripts in this repository (both simulator rollouts and offline dataset/object scripts) should be run from the Python environment associated with your Isaac Lab installation**, since offline steps also rely on `torch` and `pxr` (USD) provided by that environment.

1. Install [Isaac Sim 4.5](https://docs.isaacsim.omniverse.nvidia.com) and [Isaac Lab 2.2.1](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/setup/installation/index.html), then activate your Isaac Lab Python/conda environment.
2. Install the extra Python requirements for the pipeline and object tools into that same Isaac Lab environment:
   ```bash
   pip install -r requirements.txt
   ```
3. Install the `ContactSampler` extension in editable mode:
   ```bash
   python -m pip install -e ContactSampler/source/ContactSampler
   ```
4. Install [cuRobo](https://github.com/NVlabs/curobo) from source into the same environment, then install SynREACH's custom robot content:
   ```bash
   python scripts/install_curobo_content.py
   ```
5. *(For preparing new USD objects only)* Install [Blender](https://www.blender.org/) and ensure `blender` is on your `PATH` (or pass `--blender-bin /path/to/blender` to `objects/prep_usd.py`).

---

## Adding & Preparing Objects

Object USDs are not redistributed in this repo. Place your USD assets under `objects/`:

1. **Using existing lookup entries:** Place matching USD assets at the paths listed in `objects/obj_lookup_table.jsonl` (paths are relative to the project root, e.g. `objects/Assets/...`).
2. **Adding new USD assets:** Put a folder of new USDs inside `objects/` (either direct `*.usd` files or one subfolder per object) and run `objects/parse_new_objects.py` with that folder:
   ```bash
   # Category defaults to the folder name ('chair' here), or override with --category / --source
   python objects/parse_new_objects.py objects/my_assets/chair
   python objects/parse_new_objects.py objects/my_assets/chair --category chair --source Custom
   ```
   If an object subfolder contains multiple `.usd` files, an interactive prompt asks which one to register.
3. **Preparing USDs for physics simulation:** Raw assets often lack rigid-body/mass properties, have open multi-part meshes, or include embedded scene/articulation prims. Run `objects/prep_usd.py` to back up the original (`backup_<name>.usd`), strip conflicting prims, add `RigidBodyAPI` + mass, and build a watertight convex-decomposition collision proxy via Blender:
   ```bash
   # Prepare a category, a single USD path, or 'all' tuned categories
   python objects/prep_usd.py --objs chair --collision --skip-existing

   # Add RigidBodyAPI + mass without building a Blender collision proxy
   python objects/prep_usd.py --objs chair --rigid-body
   ```

---

## Running the Pipeline

Valid robot identifiers are **lowercase and case-sensitive**: `anymal_c`, `h1`, `ridgeback_franka`, `jackal_basic`. Both `contact_loop.py` (`--robot_name`) and `generate_dataset.py` (`--robot`) accept `'all'` (default), a single robot (e.g. `h1`), or a comma-separated subset (e.g. `anymal_c,h1`).

> **Note on `play_*.py` scripts:** The scripts under `ContactSampler/scripts/` do **not** work as standalone data-gathering scripts. On exit, a play script only stages its raw Kit log into `pending_contact_logs/`; `pipeline/contact_loop.py` is required to capture that handoff and run `parse_log.py` to write contact pickles into `contact_data/`.

### 1. Gather contacts (`pipeline/contact_loop.py` → `contact_data/`)

**Target flags (`--contacts_to_generate` vs `--up_to_contacts` vs `--match_gather_mode`):**
- `--contacts_to_generate N` *(default: `100000`)* — gathers **N additional** contacts for every selected `(object, robot)` pair on top of any contacts already in `contact_data/`.
- `--up_to_contacts N` — tops each `(object, robot)` pair up to **N total** contacts (`max(0, N - existing)`), skipping pairs that have already reached `N`. Prefer this for resumable campaigns.
- `--match_gather_mode MODE` — sets each pair's target equal to how many contacts that pair already has in `MODE` (rounded down to `--match_round`, default `1000`), skipping pairs with zero contacts in `MODE`. Commonly paired with `--locomotion` and `--match_gather_mode random_joint_vel` to collect a matching locomotion pool.

**Previewing remaining runs:** Pass `--check_loader` to print the per-pair status table and an overview of how many simulation runs and contacts remain, without launching Isaac Sim.

```bash
# Preview how many simulation runs will execute across all robots (no simulator launched)
python pipeline/contact_loop.py --up_to_contacts 100000 --check_loader

# Run a single robot or a subset of robots on one object category
python pipeline/contact_loop.py --headless --robot_name h1 --object_class chair --up_to_contacts 100000
python pipeline/contact_loop.py --headless --robot_name anymal_c,h1 --up_to_contacts 100000 --num_envs 64

# Run all four robots in parallel across multiple GPUs
python pipeline/contact_loop.py --headless --robot_name all --up_to_contacts 100000 --num_workers 2 --gpus 0,1

# Gather locomotion-policy contacts (supported for anymal_c and h1) matching existing random_joint_vel counts
python pipeline/contact_loop.py --headless --locomotion --robot_name anymal_c,h1 --match_gather_mode random_joint_vel
```

### 2. Build the affordance dataset (`pipeline/generate_dataset.py`)

**50k contact threshold gate:** To avoid incomplete coverage, `generate_dataset.py` requires at least **50,000 contacts** (`THRESHOLD = 50000`) per required robot on an object before generating `.pt` files for that object:
- With `--robot all` *(default)*, **all four robots** must have `>= 50,000` contacts on an object for it to be processed.
- When `--robot` specifies a single robot or subset (e.g. `--robot h1` or `--robot anymal_c,h1`), **only the selected robot(s)** are checked against the 50,000-contact gate.

**Sensor merge modes (`--merge`):**
- `merge_all` *(default, writes to `dataset_merged/`)* — collapses raw per-link contact sensors into coarse semantic body-part groups prior to contact assignment (e.g. all feet → `foot_merged`, all shanks → `shank_merged`, left/right limbs merged). Produces denser affordance regions at the cost of left/right and per-leg identity.
- `urdf` *(writes to `dataset_unmerged/`)* — merges only sensors whose links are rigidly folded together in a pruned URDF (affects `ridgeback_franka` only; `anymal_c`, `h1`, and `jackal_basic` keep one sensor per link).
- `none` *(writes to `dataset_unmerged/`)* — keeps every raw link sensor separate.

Pass `--output_dir <path>` to override the output directory for any merge mode.

```bash
# Preview eligible (object, robot) tasks without generating files
python pipeline/generate_dataset.py --robot all --dry_run

# Generate the merged dataset (dataset_merged/) for all 4 robots using 4 parallel workers
python pipeline/generate_dataset.py --robot all --merge merge_all --skip_existing --num_workers 4

# Generate for a single robot or subset (gates the 50k threshold only on the specified robot(s))
python pipeline/generate_dataset.py --robot h1 --skip_existing --num_workers 4
python pipeline/generate_dataset.py --robot anymal_c,h1 --object_category chair --skip_existing

# Generate the unmerged / URDF-merged dataset (dataset_unmerged/)
python pipeline/generate_dataset.py --robot all --merge urdf --skip_existing --num_workers 4
```

### 3. Create train / val / test splits (`pipeline/make_split.py`)

Splits at the **object level** (stratified by `object_class`) so all robots for a given object stay in the same partition, creating `train/`, `val/`, and `test/` subdirectories with `metadata.csv` and symlinked `pt_files/`:

```bash
# Split dataset_merged/ (default output of --merge merge_all)
python pipeline/make_split.py --split 70 15 15 --dataset_dir dataset_merged

# Split dataset_unmerged/ (default --dataset_dir in project_config.json)
python pipeline/make_split.py --split 70 15 15
```

Run `python pipeline/contact_loop.py --help` and `python pipeline/generate_dataset.py --help` for all additional tuning and ablation flags.

---

## Dataset Compression (`scripts/decompress_dataset.py`)

`scripts/decompress_dataset.py` converts both raw contact directories (`*_contacts.pkl` ↔ `*_contacts.cpkl`) and generated affordance datasets (`*.pt` ↔ `*.cpt`) while preserving directory structure, `metadata.csv`, and split symlinks:

- **Decompressed (`.pkl`, `.pt`)** — standard Python pickle lists and PyTorch tensor dicts; directly readable and easy to inspect interactively with `pickle.load()` / `torch.load()`.
- **Compressed (`.cpkl`, `.cpt`)** — columnar `float32` arrays with shared string/object-ID lookup tables and `zlib` compression; much more storage-efficient for archiving and distribution.
- **Direct compatibility:** `pipeline/generate_dataset.py` reads **both** decompressed `.pkl` and compressed `.cpkl` contact files directly from `contact_data/`, so you do not need to decompress contacts before generating an affordance dataset.

```bash
# Decompress a downloaded compressed contact or affordance dataset
python scripts/decompress_dataset.py decompress /path/to/compressed_dir contact_data --workers 4

# Compress contact_data/ or a generated dataset directory (optionally --verify round-trip)
python scripts/decompress_dataset.py compress contact_data contact_data_compressed --verify --workers 4
python scripts/decompress_dataset.py compress dataset_merged dataset_merged_compressed --workers 4
```

From Python, `load_contacts(path)` and `load_pt(path)` in `scripts/decompress_dataset.py` transparently load either the compressed or decompressed format and return the standard list/dict structure. For full documentation of all fields in the contact and affordance datasets, see the [SynREACH Hugging Face dataset repository](https://huggingface.co/datasets/ntnu-arl/synreach/tree/main).

---

## Notes

- `generate_dataset.py` optionally reads `affordance_model/config.json` (under the project root) for a per-robot `locomotion_bodyparts` filter applied only to `gather_mode == "locomotion"` contacts; if absent, all locomotion contacts are kept.
- Robot assets originate from third-party sources (ANYbotics, Unitree, Clearpath, Franka Emika via Isaac Lab / cuRobo); check their respective licenses before redistributing.

---

## Citation

```bibtex
@misc{dedood2026synreachsyntheticdatasetbenchmark,
      title={SynREACH: A Synthetic Dataset and Benchmark for Embodiment-Conditioned Motion-Inducing Contactability}, 
      author={Chiel de Dood and Albert Gassol Puigjaner and Kostas Alexis},
      year={2026},
      eprint={2612.24500},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.24500}, 
}
```
