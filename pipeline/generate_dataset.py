#!/usr/bin/env python3
"""
pipeline/generate_dataset.py  –  Dataset generation with affordance-aware contact assignment.

Pipeline per (object, robot):
  1. Load raw contacts from contact_data_base_dir
  2. Density filter: kNN k=15, keep 98th-percentile densest contacts (per sensor)
  3. Build mesh point cloud: load USD → sample 200k → HPR visibility filter → downsample to 5k
  4. Assign each contact to its nearest mesh point (within 2.5 cm)
  5. Normal sharing: mesh point X receives contact C if:
       - C's owner normal is within 30° of X's normal
       - X is within 2.5 cm of C
  6. Morphological denoising: erode then dilate hit mask at 2× mean NN dist
  7. Average displacement per (mesh point, sensor) bucket → calc_dpose_torch
     (dpos and rot_axis are unit-normalized per contact BEFORE averaging, so
     every contact contributes its direction equally — not magnitude/angle weighted)
  8. Save .pt file + update metadata.csv
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import gc
import os
import time
import glob
import re
import sys
import json
import pickle
import argparse
import traceback
from pathlib import Path
from collections import deque
from itertools import zip_longest

# ── CPU thread limiting (must run BEFORE numpy/torch/faiss import) ────────────
# Each worker process otherwise spins up full-core thread pools for BLAS/OMP/
# FAISS/torch; with N workers on a many-core box that oversubscribes the CPU and
# *saturates* it on thread thrashing rather than useful work.  GEN_CPU_THREADS
# caps each process; the parent sets it per worker (cores // num_workers), and a
# user can set it directly for a single-process run.
_cpu_threads = os.environ.get("GEN_CPU_THREADS")
if _cpu_threads:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, _cpu_threads)

import faiss
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pxr import Usd, UsdGeom
import open3d as o3d

# apply the same cap to the runtime thread pools that ignore the env vars
if _cpu_threads:
    _nt = max(1, int(_cpu_threads))
    torch.set_num_threads(_nt)
    try:
        faiss.omp_set_num_threads(_nt)
    except Exception:
        pass
    try:
        o3d.utility.set_global_thread_count(_nt)
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from objects.obj_database import ObjectDatabase

# Contact files may be raw pickles (*_contacts.pkl) or compressed (*_contacts.cpkl,
# see scripts/decompress_dataset.py); load_contacts reads both and returns the
# same list of dicts.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from decompress_dataset import load_contacts, ObjectLookup  # noqa: E402

CONTACT_FILE_RE = re.compile(r"_(\d+)_contacts\.c?pkl$")

# ── config ─────────────────────────────────────────────────────────────────────
database = ObjectDatabase(cfg["obj_db_path"])
_contact_lookup = None


def _load_contact_file(fpath: str) -> list:
    """Contacts of one *_contacts.pkl / *_contacts.cpkl file, as a list of dicts."""
    global _contact_lookup
    if fpath.endswith(".cpkl") and _contact_lookup is None:
        _contact_lookup = ObjectLookup(cfg["obj_db_path"])
    return load_contacts(fpath, _contact_lookup)
contact_data_base_dir = cfg["contact_data_root"]

# Where the sampled mesh point clouds are cached.  The cache is content-addressed
# (usd name + sampling settings) and independent of the pipeline parameters, so it
# stays pinned to the *configured* dataset dir and is NOT moved by --output_dir —
# alternate output dirs reuse the same clouds instead of resampling every USD.
pointcloud_cache_dir = os.path.join(cfg["dataset_dir"], "pointcloud_cache")

# Max attempts for a pair that hits CUDA OOM before it's recorded as a hard error.
OOM_MAX_ATTEMPTS = 3


def _is_cuda_oom(exc: BaseException) -> bool:
    """True if exc is a CUDA out-of-memory error.

    Covers torch.cuda.OutOfMemoryError (newer torch) and the older
    RuntimeError whose message contains 'out of memory'.
    """
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
    if oom_cls and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

DENSITY_K        = 15       # kNN neighbours for density filter
DENSITY_KEEP_PCT = 99.0     # keep densest 98 %
ASSIGN_RADIUS    = 0.025   # 2.0 cm — max distance for contact→mesh assignment
NORMAL_MAX_DEG   = 30.0     # max angle between owner normal and sharing mesh pt normal
MORPH_RADIUS_M    = 0.03    # 3 cm — absolute cluster link radius (density-independent)
MIN_CLUSTER       = 12       # drop connected hit-clusters smaller than this many mesh pts

MESH_PTS_PER_M2  = 3000     # target surface density for Poisson-disk sampling
MESH_PTS_MIN     = 2048     # FINAL point count per cloud (exact, AFTER HPR culling)
MESH_PTS_MAX     = 15000    # maximum mesh points regardless of object size
# Oversample factor for the Poisson-disk sampling BEFORE HPR culling.  HPR drops
# the occluded fraction (variable per object), so we sample this many ×target and
# then farthest-point downsample the VISIBLE cloud to exactly MESH_PTS_MIN — that
# way every saved cloud has >= MESH_PTS_MIN points even after occlusion removal.
MESH_PTS_OVERSAMPLE = 3.0

PRECOMPUTE_RADIUS = 0.10    # 10 cm — generous cutoff for sparse precompute pairs

# ── bilateral smoothing of averaged dpos/rot_axis (optional, --bilateral_pass) ──
# Edge-preserving smoothing of the per-(mesh-pt, sensor) direction field.  The
# closeness term is a Gaussian on mesh distance; the range/similarity term is a
# Gaussian on the mesh-surface-normal angle, so directions do not bleed across
# creases/corners (cf. Fleishman et al., Bilateral Mesh Denoising).
BILATERAL_SIGMA_C = 0.03    # m — spatial (closeness) Gaussian sigma
BILATERAL_SIGMA_N = 0.30    # normal (range) Gaussian sigma, measured on (1 − cosθ)
# Spatial cutoff for the neighbour search, set at 3× the spatial sigma (the
# weight at 3σ is exp(-4.5) ≈ 1.1% of peak).  Derived from σc so it tracks σc.
BILATERAL_RADIUS = 3.0 * BILATERAL_SIGMA_C


# ── optional raw-contact sensor merge (--merge) ────────────────────────────────
# Collapse sensors into one group BEFORE assignment, so the merged group's
# contacts fill in each other's gaps (more complete regions).  Two modes:
#
#   merge_all : the coarse semantic taxonomy below — every foot into one group,
#               every shank into another, and so on.  Mirrors the training-time
#               SENSOR_MERGE_MAPPING in affordance_model datasets.py and adds the
#               h1 link names so the merge is consistent across all robots.
#               Deliberately lossy: it throws away left/right and per-leg
#               identity to get denser regions per group.
#   urdf      : merge exactly the sensors whose LINKS were folded together when
#               the URDF was pruned (see Morphology-Informed-HGNN/urdf_files/
#               <Robot>/merge_map.json).  Those bodies are rigidly connected, so
#               a contact on one is a contact on the whole — this loses no body
#               part that the pruned kinematics can still tell apart.
#
# Only ridgeback_franka has any rigid-body merges; anymal_c, h1 and jackal_basic
# come out of `urdf` mode untouched, one sensor per link.
SENSOR_MERGE_MAPPING = {
    # Anymal (per-leg → one group)
    **{f"objsensor_{s}_FOOT":  "foot_merged"  for s in ("LF", "RF", "LH", "RH")},
    **{f"objsensor_{s}_SHANK": "shank_merged" for s in ("LF", "RF", "LH", "RH")},
    **{f"objsensor_{s}_THIGH": "thigh_merged" for s in ("LF", "RF", "LH", "RH")},
    # panda arm
    "objsensor_panda_leftfinger":  "hand_merged",
    "objsensor_panda_rightfinger": "hand_merged",
    "objsensor_panda_hand":        "hand_merged",
    "objsensor_panda_link5":       "wrist_merged",
    "objsensor_panda_link6":       "wrist_merged",
    "objsensor_panda_link3":       "elbow_merged",
    "objsensor_panda_link4":       "elbow_merged",
    "objsensor_panda_link1":       "shoulder_merged",
    "objsensor_panda_link2":       "shoulder_merged",
    "objsensor_panda_link0":       "objsensor_base",
    "objsensor_panda_link7":       "hand_merged",
    "objsensor_base_link":         "objsensor_base",
    # h1 (left/right → one group)
    "objsensor_left_ankle_link":          "foot_merged",
    "objsensor_right_ankle_link":         "foot_merged",
    "objsensor_left_knee_link":           "shank_merged",
    "objsensor_right_knee_link":          "shank_merged",
    "objsensor_left_hip_pitch_link":      "thigh_merged",
    "objsensor_left_hip_yaw_link":        "thigh_merged",
    "objsensor_right_hip_pitch_link":     "thigh_merged",
    "objsensor_right_hip_yaw_link":       "thigh_merged",
    "objsensor_left_shoulder_pitch_link": "shoulder_merged",
    "objsensor_left_shoulder_roll_link":  "shoulder_merged",
    "objsensor_left_shoulder_yaw_link":   "shoulder_merged",
    "objsensor_right_shoulder_pitch_link":"shoulder_merged",
    "objsensor_right_shoulder_roll_link": "shoulder_merged",
    "objsensor_right_shoulder_yaw_link":  "shoulder_merged",
    "objsensor_left_elbow_link":          "elbow_merged",
    "objsensor_right_elbow_link":         "elbow_merged",
    "objsensor_torso_link":               "objsensor_base",
    "objsensor_left_hip_roll_link":       "objsensor_pelvis",
    "objsensor_right_hip_roll_link":      "objsensor_pelvis",
    # jackal (4 wheels -> two groups, front and rear).  They are their OWN
    # classes, not folded into objsensor_base: a wheel contact is the rolling
    # drive surface pushing the object, which is a different affordance from the
    # chassis shoving it.  Front and rear are kept apart rather than merged into
    # one "wheel_merged" because they sit on opposite ends of the chassis and an
    # object the front wheels can push is not generally one the rear wheels can:
    # collapsing them would teach the net one averaged region spanning the whole
    # wheelbase.  Left/right ARE merged, being mirror images at the same station.
    **{f"objsensor_{s}_wheel_link": "wheel_front_merged"
       for s in ("front_left", "front_right")},
    **{f"objsensor_{s}_wheel_link": "wheel_rear_merged"
       for s in ("rear_left", "rear_right")},
}

SENSOR_MERGE_GROUPS_URDF = {
    "ridgeback_franka": {
        "base_link":   ["base_link", "arm_mount_link", "panda_link0"],
        "panda_link7": ["panda_link7", "panda_hand"],
    },
}

MERGE_MODES = ("none", "urdf", "merge_all")


def resolve_merge_mode(value) -> str:
    """Normalise a merge setting to one of MERGE_MODES.

    Accepts the mode strings directly, and the legacy booleans that
    `--merge_sensors` / `compute_pair(merge_sensors=...)` used to take, so
    callers outside this file (e.g. thesis_visualization) keep
    working unchanged.
    """
    if value is None or value is False:
        return "none"
    if value is True:
        return "merge_all"
    if value in MERGE_MODES:
        return value
    raise ValueError("merge mode must be one of %s or a bool, got %r"
                     % (", ".join(MERGE_MODES), value))


def merge_mapping_for(robot: str, mode) -> dict | None:
    """The sensor-name remapping for `robot` under `mode`, or None for no merge.

    `merge_all` is robot-agnostic (one table keyed by sensor name); `urdf` is
    per-robot, and returns None for a robot whose pruning merged nothing.
    """
    mode = resolve_merge_mode(mode)
    if mode == "none":
        return None
    if mode == "merge_all":
        return SENSOR_MERGE_MAPPING
    groups = SENSOR_MERGE_GROUPS_URDF.get(robot)
    if not groups:
        return None                      # nothing was folded for this robot
    return {f"objsensor_{src}": f"objsensor_{target}"
            for target, sources in groups.items() for src in sources}


# Set AFFORDANCE_ALLOW_UNMAPPED_SENSORS=1 to downgrade the unmapped-sensor
# error below (and its twin in affordance_model/data_loader/datasets.py) to a
# one-time warning — an escape hatch for poking at an old dataset whose robot
# predates the taxonomy, never for a training run.
ALLOW_UNMAPPED_SENSORS = os.environ.get("AFFORDANCE_ALLOW_UNMAPPED_SENSORS") == "1"
_UNMAPPED_WARNED: set = set()


def check_sensors_mapped(names, mapping: dict, context: str):
    """Fail fast on contact sensors that `mapping` has no entry for.

    An unmapped sensor does NOT vanish harmlessly: it passes through with its
    raw link name, and every consumer downstream then treats it as a class it
    has never heard of.  In the merged model that silently relabels the mesh
    points it touched as 'untouchable' — i.e. teaches the net that a region the
    robot demonstrably contacted is unreachable.  That is how jackal_basic's
    four wheel sensors quietly poisoned ~35% of its touched points before
    'wheel_merged' existed, so this refuses to be silent about the next robot.

    Names that are themselves merge TARGETS are fine — some robots' raw sensor
    already carries the group name (anymal's is literally 'objsensor_base'), so
    it never appears as a mapping KEY.
    """
    if not mapping:
        return
    known   = set(mapping) | set(mapping.values())
    unknown = sorted({n for n in names if n not in known})
    if not unknown:
        return
    msg = (f"{context}: {len(unknown)} contact sensor(s) missing from the merge "
           f"mapping: {', '.join(unknown)}.\n"
           f"    Add them to SENSOR_MERGE_MAPPING (pipeline/generate_dataset.py) and to "
           f"BOTH 'sensor_merge_mapping' and 'class_mapping' in the model config, "
           f"or they end up mislabelled as 'untouchable'.\n"
           f"    Set AFFORDANCE_ALLOW_UNMAPPED_SENSORS=1 to downgrade this to a warning.")
    if not ALLOW_UNMAPPED_SENSORS:
        raise ValueError(msg)
    key = (context, tuple(unknown))
    if key not in _UNMAPPED_WARNED:
        _UNMAPPED_WARNED.add(key)
        print(f"[WARNING] {msg}")


def merge_contact_sensors(robot_contacts: list,
                          mapping: dict = SENSOR_MERGE_MAPPING,
                          strict: bool = False,
                          context: str = "merge_contact_sensors") -> list:
    """Return a copy of robot_contacts with each contact's sensor_name remapped
    via `mapping` (unmapped names pass through).  Contacts are shallow-copied so
    the cached/shared source dicts are never mutated; only sensor_name changes.

    `strict` runs check_sensors_mapped first — used for `merge_all`, whose table
    is meant to cover every sensor of every robot.  `urdf` mode leaves most
    sensors unmapped by design, so it stays non-strict."""
    if strict:
        check_sensors_mapped({c["sensor_name"] for c in robot_contacts},
                             mapping, context)
    out = []
    for c in robot_contacts:
        tgt = mapping.get(c["sensor_name"])
        if tgt is None:
            out.append(c)
        else:
            cc = dict(c)
            cc["sensor_name"] = tgt
            out.append(cc)
    return out


# ── locomotion-gather-mode body-part restriction ────────────────────────────────
# Some objects have EXTRA contacts for anymal_c and h1 gathered with the robot
# just walking around/into the object (gather_mode == "locomotion", as opposed
# to "random_joint_vel" runs that deliberately exercise every joint).
# During locomotion an incidental touch from a non-locomotion body part (an arm
# swinging, say) isn't meaningful affordance data, so affordance_model/config.json
# 's data_loader.args.locomotion_bodyparts lets you restrict, PER ROBOT, which
# merged body-part classes a gather_mode=="locomotion" contact is allowed to
# come from. Contacts from any OTHER gather_mode are never touched by this — it
# only trims the locomotion runs. A robot with no entry in the config dict is
# not filtered at all (all its locomotion-mode contacts pass through, same as
# before this existed).
_AFFORDANCE_MODEL_CONFIG = os.path.join(cfg["project_root"], "affordance_model", "config.json")


def _load_locomotion_bodyparts(config_path: str = _AFFORDANCE_MODEL_CONFIG) -> dict:
    """robot_name -> list of merged-class names, from affordance_model/config.json.

    Missing file/key -> {} (no locomotion-mode filtering — current behaviour).
    Every listed class name is validated against that same config's
    class_mapping (minus 'untouchable', which is a fallback label, not a body
    part) so a typo doesn't just silently filter nothing (a robot key that
    never has locomotion contacts) or silently filter EVERYTHING (a class name
    that matches no contact this robot will ever report).
    """
    try:
        with open(config_path) as f:
            mcfg = json.load(f)
        args = mcfg["data_loader"]["args"]
        raw  = args.get("locomotion_bodyparts") or {}
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return {}
    if not raw:
        return {}
    known = set(args.get("class_mapping", {})) - {"untouchable"}
    bad   = {robot: sorted(set(parts) - known)
             for robot, parts in raw.items() if set(parts) - known}
    if bad:
        raise ValueError(
            f"locomotion_bodyparts in {config_path} has class names that aren't "
            f"in class_mapping: {bad}. Known classes: {sorted(known)}.")
    return raw


LOCOMOTION_BODYPARTS = _load_locomotion_bodyparts()


def locomotion_bodypart_mask(robot: str, robot_contacts: list,
                             locomotion_bodyparts: dict = None) -> np.ndarray:
    """Boolean mask (one entry per robot_contacts, True = keep).

    Drops gather_mode=='locomotion' contacts whose (merged) sensor_name isn't
    in `robot`'s configured locomotion_bodyparts list. Everything else — every
    other gather_mode, and any robot absent from the config — keeps True.

    MUST be called AFTER merge_contact_sensors: it compares against merged
    class names (what locomotion_bodyparts is written in), not raw sensor
    names. Apply the returned mask to contact_pts too — they stay index-
    aligned with robot_contacts, the same convention discard_small_contacts
    uses.
    """
    if locomotion_bodyparts is None:
        locomotion_bodyparts = LOCOMOTION_BODYPARTS
    allowed = locomotion_bodyparts.get(robot)
    if not allowed:
        return np.ones(len(robot_contacts), dtype=bool)
    allowed = set(allowed)
    return np.array([c.get("gather_mode") != "locomotion" or c["sensor_name"] in allowed
                     for c in robot_contacts], dtype=bool)


# ── displacement-magnitude limits ───────────────────────────────────────────────
# DPOS_MIN_M is NOT enforced inside assign_contacts_to_mesh /
# calc_dpose_torch — those accept every contact assigned to a mesh point
# regardless of |dpos|. The only place this range is actually applied is
# discard_small_contacts (--discard_small_contacts, on by default), which
# drops too-small contacts EARLY — before the density filter below — so they
# never influence the kNN density estimate the outlier removal is based on,
# and never activate a mesh point or dilute the dpos/dquat average. With the
# flag off, small-|dpos| contacts flow all the way through the pipeline.
DPOS_MIN_M = 0.01   # 1 cm — contacts below this displacement excluded from dpos/dquat avg


# ── helpers ─────────────────────────────────────

def discard_small_contacts(contact_point_np: np.ndarray, robot_contacts: list,
                           min_contact_dpos: float = DPOS_MIN_M):
    """Drop contacts whose |dcontactpoint| < min_contact_dpos, BEFORE the density/outlier filter.

    Returns (kept_pts, kept_contacts, info, keep_mask) mirroring
    filter_contact_density's signature.  Contacts with a missing/zero
    displacement are treated as too-small and dropped.
    """
    n = len(contact_point_np)
    if n == 0:
        return contact_point_np, robot_contacts, "small-dpos 0/0", np.zeros(0, dtype=bool)


    mags = np.array([float(np.linalg.norm(c.get("contact_pos_obj_t1") - c.get("contact_pos_obj_t0")))
                     for c in robot_contacts], dtype=np.float32)
    # mags = np.array(
    #     [float(np.linalg.norm(c.get("displacement_obj_frame0", {}).get("translation", 0.0)))
    #      for c in robot_contacts],
    #     dtype=np.float32,
    # )
    keep_mask = mags >= min_contact_dpos
    kept = int(keep_mask.sum())
    info = f"small-dpos {kept}/{n} (drop <{min_contact_dpos*100:.0f}cm)"
    return (contact_point_np[keep_mask],
            [c for c, k_ in zip(robot_contacts, keep_mask) if k_],
            info,
            keep_mask)


def filter_contact_density(contact_point_np: np.ndarray, robot_contacts: list,
                           k: int = DENSITY_K, keep_pct: float = DENSITY_KEEP_PCT):
    """Keep the densest keep_pct% per sensor using FAISS kNN avg distance."""
    n = len(contact_point_np)
    if n == 0:
        return contact_point_np, robot_contacts

    sensor_names = np.array([c["sensor_name"] for c in robot_contacts])
    keep_mask = np.zeros(n, dtype=bool)

    for sensor in np.unique(sensor_names):
        idxs = np.where(sensor_names == sensor)[0]
        pts = np.ascontiguousarray(contact_point_np[idxs], dtype=np.float32)
        m = len(pts)
        if m <= k:
            keep_mask[idxs] = True
            continue
        index = faiss.IndexFlatL2(3)
        index.add(pts)
        sq_dists, _ = index.search(pts, k + 1)
        avg_dists = np.sqrt(np.maximum(sq_dists[:, 1:], 0.0)).mean(axis=1)
        threshold = np.percentile(avg_dists, keep_pct)
        keep_mask[idxs[avg_dists <= threshold]] = True

    kept = int(keep_mask.sum())
    return (contact_point_np[keep_mask],
            [c for c, k_ in zip(robot_contacts, keep_mask) if k_],
            f"density {kept}/{n} ({kept/n*100:.0f}%)",
            keep_mask)


def filter_invisible_points(pcd, camera_rig_radius=2.0):
    """HPR visibility filter using a 24-camera rig."""
    points = np.asarray(pcd.points)
    visible = set()
    bbox   = pcd.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    max_d  = np.max(bbox.get_extent())
    r      = max_d * camera_rig_radius
    r_diag = r * 0.707
    z_lvls = [0.0, center[2], center[2] + r]
    dirs   = [[r,0],[-r,0],[0,r],[0,-r],
               [r_diag,r_diag],[-r_diag,r_diag],[r_diag,-r_diag],[-r_diag,-r_diag]]
    for z in z_lvls:
        for dx, dy in dirs:
            cam = [center[0]+dx, center[1]+dy, z]
            _, pm = pcd.hidden_point_removal(cam, r * 100)
            visible.update(pm)
    pcd_vis = pcd.select_by_index(list(visible))
    return pcd_vis, len(visible)


def usd_to_open3d(usd_file_path):
    try:
        stage = Usd.Stage.Open(usd_file_path)
    except Exception:
        basename = os.path.splitext(os.path.basename(usd_file_path))[0]
        usd_file_path = database.get_by_name(basename)["usd_path"]
        stage = Usd.Stage.Open(usd_file_path)
    # Stage-level unit scale (e.g. some ArchVis decor/sculpture assets are
    # authored in centimetres, metersPerUnit=0.01) is NOT part of any prim's
    # local-to-world transform, so it has to be applied separately. Without
    # this, a cm-authored asset comes out ~100x too large relative to the
    # metre-scale contact positions recorded by the simulator, so every
    # contact ends up far outside ASSIGN_RADIUS and the object is silently
    # dropped ("no contacts assigned to mesh") -- never added to metadata.csv.
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    combined = o3d.geometry.TriangleMesh()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mg = UsdGeom.Mesh(prim)
        points      = mg.GetPointsAttr().Get()
        face_idxs   = mg.GetFaceVertexIndicesAttr().Get()
        face_counts = mg.GetFaceVertexCountsAttr().Get()
        if not (points and face_idxs and face_counts):
            continue
        verts = np.array(points, dtype=np.float64)
        tris, cur = [], 0
        for cnt in face_counts:
            face = face_idxs[cur: cur + cnt]
            for i in range(1, cnt - 1):
                tris.append([face[0], face[i], face[i + 1]])
            cur += cnt
        tmp = o3d.geometry.TriangleMesh()
        tmp.vertices  = o3d.utility.Vector3dVector(verts)
        tmp.triangles = o3d.utility.Vector3iVector(np.array(tris, dtype=np.int32))
        xf = mg.ComputeLocalToWorldTransform(Usd.TimeCode.EarliestTime())
        tmp.transform(np.array(xf).T)
        combined += tmp
    if abs(meters_per_unit - 1.0) > 1e-6:
        combined.scale(meters_per_unit, center=np.zeros(3))
    return combined


def get_contact_points(usd_name: str) -> dict:
    """Load all *_contacts.pkl / *_contacts.cpkl for usd_name, skip zero-force entries."""
    base    = contact_data_base_dir
    usd_dir = os.path.join(base, usd_name)
    if not os.path.isdir(usd_dir):
        raise RuntimeError(f"USD dir not found: {usd_dir}")
    result = {}
    for embodiment in os.listdir(usd_dir):
        epath = os.path.join(usd_dir, embodiment)
        if not os.path.isdir(epath):
            continue
        pts, skipped = [], 0
        for root, _, files in os.walk(epath):
            if "camera_touchframe" in root:
                continue
            for fname in files:
                if not fname.endswith((".pkl", ".cpkl")):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    data = _load_contact_file(fpath)
                    items = data if isinstance(data, list) else [data]
                    for item in items:
                        nf = item.get("net_forces_w")
                        if nf is not None and np.all(nf == 0.0):
                            skipped += 1
                            continue
                        pts.append(item)
                except Exception as e:
                    tqdm.write(f"[WARN] {fpath}: {e}")
        result[embodiment] = pts
    return result


# ── point-cloud cache ───────────────────────────────────────────────────────────
# Sampling a USD (200k → HPR visibility → adaptive downsample) is slow AND random,
# so the cloud differs run-to-run.  We cache (points, normals) per object on disk,
# keyed by the sampling settings.  Same settings → identical cloud is reused; if
# any setting changes the key changes and a fresh cloud is built automatically.

def _pointcloud_cache_key() -> str:
    """Stable string identifying the current point-cloud sampling settings."""
    return (f"poisson_d{MESH_PTS_PER_M2}"
            f"_min{MESH_PTS_MIN}_max{MESH_PTS_MAX}"
            f"_os{MESH_PTS_OVERSAMPLE:g}")


def build_or_load_pointcloud(usd_name: str, usd_path: str):
    """Return (mesh_pts, mesh_nrms) for an object, using an on-disk cache.

    Cache lives at <dataset_dir>/pointcloud_cache/<usd>__<settings>.npz.  On a
    cache hit the stored cloud is loaded (fast + reproducible); on a miss the
    cloud is sampled from the USD and saved.  Raises ValueError if the resulting
    cloud has < 100 points.
    """
    cache_dir = pointcloud_cache_dir
    safe_usd  = usd_name.replace("/", "_")
    cache_fp  = os.path.join(cache_dir, f"{safe_usd}__{_pointcloud_cache_key()}.npz")

    if os.path.isfile(cache_fp):
        d = np.load(cache_fp)
        tqdm.write(f"Loaded cached point cloud for '{usd_name}' with settings: {_pointcloud_cache_key()}")
        return d["points"].astype(np.float32), d["normals"].astype(np.float32)

    full_path = os.path.join(cfg["project_root"], usd_path)
    mesh = usd_to_open3d(full_path)
    mesh.compute_vertex_normals()
    surface_area_m2 = float(mesh.get_surface_area())

    # Final target count for this object (density-scaled, clamped).
    target_pts = int(surface_area_m2 * MESH_PTS_PER_M2)
    target_pts = max(MESH_PTS_MIN, min(MESH_PTS_MAX, target_pts))

    # Poisson-disk sampling: evenly-spaced (blue-noise) points straight from the
    # mesh.  HPR then drops the OCCLUDED fraction (variable per object), so we
    # OVERSAMPLE first and farthest-point downsample the VISIBLE cloud back to
    # exactly target_pts — guaranteeing >= MESH_PTS_MIN points after occlusion
    # removal (instead of HPR silently leaving us short).
    sample_pts = min(int(target_pts * MESH_PTS_OVERSAMPLE), 200_000)
    pcd = mesh.sample_points_poisson_disk(number_of_points=sample_pts)
    del mesh
    pcd, _ = filter_invisible_points(pcd)
    n_vis = len(pcd.points)
    if n_vis < 100:
        raise ValueError(f"mesh has only {n_vis} visible pts for '{usd_name}'")

    # Downsample the visible cloud to exactly target_pts (even spacing via FPS).
    # If occlusion left fewer than target_pts visible even after oversampling,
    # keep them all (rare: heavily self-occluded / tiny objects).
    if n_vis > target_pts:
        pcd = pcd.farthest_point_down_sample(target_pts)
    elif n_vis < target_pts:
        tqdm.write(f"[warn] '{usd_name}': only {n_vis} visible pts < target "
                   f"{target_pts} after {MESH_PTS_OVERSAMPLE:g}x oversample; keeping all")

    mesh_pts  = np.asarray(pcd.points,  dtype=np.float32)
    mesh_nrms = np.asarray(pcd.normals, dtype=np.float32)
    mesh_nrms /= np.linalg.norm(mesh_nrms, axis=1, keepdims=True) + 1e-8
    del pcd

    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(cache_fp, points=mesh_pts, normals=mesh_nrms)
    return mesh_pts, mesh_nrms


def _object_weight_proxy(usd_name: str) -> float:
    """Cheap proxy for how much CPU/GPU memory generating `usd_name` will need,
    used ONLY to order the parallel-worker claim queue (see remaining_objs in
    generate_dataset) so concurrent workers spread across light/heavy objects
    instead of clustering onto several similarly-heavy ones at once (e.g. 4
    workers all landing on a chair-sized mesh + its full raw-contact set
    simultaneously, instead of a chair + a bottle + ...).

    Uses the object's raw USD file size on disk (bytes) — no mesh parsing, no
    point-cloud build, just an os.stat. Only a loose correlate of the mesh's
    eventual point count (build_or_load_pointcloud scales that from surface
    area), but it is a single metric computed the same way for every object,
    which matters more here than precision: mixing it with e.g. an exact
    point count read back from a *cached* object's .npz would put objects on
    two incomparable scales (points vs. bytes) and misorder the stratification
    below. Returns 0.0 (neutral / unknown) if the USD can't be stat'd.
    """
    usd_obj = database.get_by_name(usd_name)
    if usd_obj is None:
        return 0.0
    usd_path = usd_obj.get("usd_path")
    full_path = os.path.join(cfg["project_root"], usd_path) if usd_path else None
    if full_path:
        try:
            return float(os.path.getsize(full_path))
        except OSError:
            pass
    return 0.0


def bilateral_smooth_buckets(b_pos, b_xyz, b_mpos, b_mnrm, b_sid,
                             sigma_c=BILATERAL_SIGMA_C,
                             sigma_n=BILATERAL_SIGMA_N,
                             radius=BILATERAL_RADIUS,
                             device=None):
    """Edge-preserving (bilateral) smoothing of the PER-BUCKET averaged field —
    smoothing applied to the averaged field.

    Operates on the already-averaged per-(mesh_pt, sensor) direction vectors, as
    the LAST step.  Each bucket i is replaced by a weighted combination of the
    other buckets OF THE SAME SENSOR, weighted by mesh-point distance (closeness)
    and mesh-surface-normal similarity (range), so directions smooth along the
    surface without bleeding across creases or between different sensors:

        v̂_i = Σ_{j : sid_j=sid_i}  Wc(‖m_i − m_j‖) · Wn(1 − n_i·n_j) · v_j

      Wc(d) = exp(−d² / 2σc²)   closeness — distance between the buckets' mesh pts
      Wn(r) = exp(−r² / 2σn²)   range — mesh-point normal similarity, r = 1 − n_i·n_j

    Args (all aligned, length B = number of valid buckets):
      b_pos  : (B, 3)   averaged dpos per bucket
      b_xyz  : (B, 3)   averaged rot_axis per bucket
      b_mpos : (B, 3)   mesh-point position of each bucket
      b_mnrm : (B, 3)   mesh-point normal of each bucket
      b_sid  : (B,) long sensor id of each bucket

    Returns smoothed (b_pos, b_xyz), same shapes/order.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    B = int(b_pos.shape[0])
    if B == 0:
        return b_pos, b_xyz

    b_pos  = b_pos.to(device)
    b_xyz  = b_xyz.to(device)
    b_mpos = b_mpos.to(device)
    b_mnrm = b_mnrm.to(device)
    b_sid  = b_sid.to(device)
    b_mnrm = b_mnrm / b_mnrm.norm(dim=1, keepdim=True).clamp(min=1e-12)

    inv_2sc2 = 1.0 / (2.0 * sigma_c * sigma_c)
    inv_2sn2 = 1.0 / (2.0 * sigma_n * sigma_n)
    r2 = radius * radius

    out_pos = b_pos.clone()
    out_xyz = b_xyz.clone()

    # process one sensor at a time (smoothing never crosses sensors), chunking
    # the rows so the (n_rows, n_sensor_buckets) pairwise stays bounded.
    CHUNK = 2048
    for s in torch.unique(b_sid).tolist():
        sel = torch.where(b_sid == s)[0]
        if sel.numel() <= 1:
            continue                                       # singleton sensor: no-op
        S_mpos = b_mpos[sel]; S_mnrm = b_mnrm[sel]
        S_pos  = b_pos[sel];  S_xyz  = b_xyz[sel]
        ns = sel.shape[0]
        for j in range(0, ns, CHUNK):
            q_mpos = S_mpos[j:j+CHUNK]; q_mnrm = S_mnrm[j:j+CHUNK]
            d2   = torch.cdist(q_mpos, S_mpos).pow(2)          # (nq, ns)
            ndot = (q_mnrm @ S_mnrm.T).clamp(-1.0, 1.0)
            rng  = 1.0 - ndot
            w    = torch.exp(-d2 * inv_2sc2) * torch.exp(-(rng * rng) * inv_2sn2)
            w    = w * (d2 <= r2).float()
            wsum = w.sum(dim=1, keepdim=True).clamp(min=1e-12)
            out_pos[sel[j:j+CHUNK]] = (w @ S_pos) / wsum
            out_xyz[sel[j:j+CHUNK]] = (w @ S_xyz) / wsum

    return out_pos, out_xyz


def calc_dpose_torch(contacts, indices, mask, normalize_before_avg=True, device=None,
                     bilateral=False, sigma_c=BILATERAL_SIGMA_C,
                     sigma_n=BILATERAL_SIGMA_N, radius=BILATERAL_RADIUS,
                     mesh_pts=None, mesh_nrms=None,
                     normalize_after_avg=True):
    """Vectorised GPU dpose averaging.

    bilateral (when True) smooths the already-averaged per-(mesh_pt, sensor) field
    across neighbouring mesh points of the same sensor, as the LAST step
    (bilateral_smooth_buckets).

    normalize_after_avg (when True) — unit-normalize the averaged per-bucket dpos /
    rot_axis right AFTER the per-bucket average and BEFORE the bilateral smoothing.
    So every bucket enters smoothing as a pure direction (magnitude discarded), and
    the smoothing weights blend directions only.
    """
    N, K   = mask.shape
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    all_sensors   = sorted({c["sensor_name"] for c in contacts})
    sensor_to_id  = {s: i for i, s in enumerate(all_sensors)}
    num_sensors   = len(all_sensors)
    
    c_pos  = torch.from_numpy(np.array([c["displacement_obj_frame0"]["translation"]   for c in contacts], dtype=np.float32)).to(device)
    c_quat = torch.from_numpy(np.array([c["displacement_obj_frame0"]["rotation_quat"] for c in contacts], dtype=np.float32)).to(device)
    c_sid  = torch.tensor([sensor_to_id[c["sensor_name"]] for c in contacts], device=device)

    mask_t    = torch.as_tensor(mask,    device=device)
    indices_t = torch.as_tensor(indices, device=device).long()
    point_ids = torch.arange(N, device=device).view(-1, 1).expand(-1, K)
    valid     = mask_t > 0

    hit_pts  = point_ids[valid]
    hit_cidx = indices_t[valid]
    hit_sids = c_sid[hit_cidx]

    num_buckets = N * num_sensors

    # All assigned contacts participate — displacement/dpos filtering is handled
    # upstream by discard_small_contacts, not here.
    # num_contact_points counts every assigned contact in a bucket.
    combined_id = hit_pts * num_sensors + hit_sids
    counts_all = torch.zeros(num_buckets, device=device)
    counts_all.scatter_add_(0, combined_id, torch.ones_like(combined_id, dtype=torch.float32))
    n_assigned  = int(hit_cidx.shape[0])
    _dpose_info = f"assigned {n_assigned}"
    dp_pts  = hit_pts
    dp_cidx = hit_cidx
    dp_pos  = c_pos[dp_cidx]              # RAW dpos (un-normalized)
    dp_xyz  = c_quat[dp_cidx][:, 1:]      # RAW rot_axis xyz = sin(θ/2)*axis
    dp_sids = hit_sids
    dp_cid  = dp_pts * num_sensors + dp_sids

    sum_pos  = torch.zeros((num_buckets, 3),    device=device)
    counts   = torch.zeros(num_buckets,          device=device)
    sum_pos.scatter_add_(0, dp_cid.unsqueeze(1).expand(-1, 3), dp_pos)
    counts.scatter_add_(0, dp_cid, torch.ones_like(dp_cid, dtype=torch.float32))

    sum_xyz  = torch.zeros((num_buckets, 3), device=device)
    sum_xyz.scatter_add_(0, dp_cid.unsqueeze(1).expand(-1, 3), dp_xyz)

    # a bucket is valid if it has at least one assigned contact
    valid_b  = counts > 0
    avg_pos  = sum_pos[valid_b] / counts[valid_b].view(-1, 1)
    avg_xyz  = sum_xyz[valid_b] / counts[valid_b].view(-1, 1)  # mean unit axis (normalize_before_avg)
    avg_rot_axis = avg_xyz  # mean of per-contact unit axes — magnitude < 1 if axes disagree

    val_idxs = torch.where(valid_b)[0]

    # ── normalize AFTER averaging, BEFORE smoothing ─────────────────────────────
    # Unit-normalize each bucket's averaged dpos / rot_axis so the bilateral
    # smoothing blends pure directions (magnitude discarded here).
    # Default to None so the un-normalized path (normalize_after_avg=False) can
    # still report "magnitudes_before_normalize" below without crashing.
    dpos_mag = rot_axis_mag = None
    if normalize_after_avg:
        dpos_mag     = avg_pos.norm(dim=1, keepdim=True).clamp(min=1e-12)
        avg_pos      = avg_pos      / dpos_mag
        rot_axis_mag = avg_rot_axis.norm(dim=1, keepdim=True).clamp(min=1e-12)
        rot_axis = avg_rot_axis / rot_axis_mag
    # ── bilateral: smooth the averaged per-(mesh_pt, sensor) field as
    # the LAST step, across neighbouring mesh points of the same sensor (weighted
    # by mesh distance × mesh-normal similarity).
    if bilateral:
        if mesh_pts is None or mesh_nrms is None:
            raise ValueError("bilateral=True requires mesh_pts and mesh_nrms")
        b_mesh_idx = (val_idxs // num_sensors)
        b_sid_v    = (val_idxs %  num_sensors)
        t_mesh = torch.as_tensor(mesh_pts, dtype=torch.float32, device=device)
        t_mnrm = torch.as_tensor(mesh_nrms, dtype=torch.float32, device=device)
        avg_pos, avg_rot_axis = bilateral_smooth_buckets(
            avg_pos, avg_rot_axis,
            t_mesh[b_mesh_idx], t_mnrm[b_mesh_idx], b_sid_v,
            sigma_c=sigma_c, sigma_n=sigma_n, radius=radius, device=device)

    results  = [[] for _ in range(N)]

    r_pts    = (val_idxs // num_sensors).cpu().numpy()
    r_sens   = (val_idxs  % num_sensors).cpu().numpy()
    cpu_pos      = avg_pos.cpu().numpy()
    cpu_rot_axis = avg_rot_axis.cpu().numpy()
    cpu_cnt      = counts_all[valid_b].cpu().numpy().astype(int)

    for i in range(len(cpu_pos)):
        results[r_pts[i]].append({
            "sensor_name":   all_sensors[r_sens[i]],
            "dpos":          cpu_pos[i],
            "rot_axis":      cpu_rot_axis[i],
            "no_nearby_pts": cpu_cnt[i],
            "magnitudes_before_normalize":(dpos_mag, rot_axis_mag)
        })
    return results, _dpose_info


# ── new assignment logic ───────────────────────────────────────────────────────

def assign_contacts_to_mesh(contact_pts: np.ndarray,
                             robot_contacts: list,
                             mesh_pts: np.ndarray,
                             mesh_nrms: np.ndarray,
                             assign_radius: float = ASSIGN_RADIUS,
                             normal_max_deg: float = NORMAL_MAX_DEG,
                             link_radius: float = MORPH_RADIUS_M,
                             min_cluster: int = MIN_CLUSTER,
                             n_activating: int = None,
                             return_premorph: bool = False,
                             share_contacts: bool = True,
                             device=None,
                             chunk: int = 4096):
    """
    Returns (indices, mask, info) with shape (N_mesh, K) where:
      - indices[i, j] is the j-th contributing contact index for mesh point i
      - mask[i, j]    is True if that contact is valid
    K = max contributing contacts per mesh point (ragged → padded).

    If return_premorph is True, returns (indices, mask, info, pre_morph_hit)
    where pre_morph_hit is a (N_mesh,) bool array of mesh points that had ≥1
    valid contact BEFORE morphological opening (for visualization).

    n_activating: if given, only the first n_activating contacts
    (contact_pts[:n_activating]) participate in ACTIVATING mesh points
    (Steps 1-3).  The remaining contacts (e.g. density-discarded 2% sparse
    points) are REINSTATED after the cluster filter: each is attached to any
    ALREADY-ACTIVE mesh point within assign_radius (+ normal check), so it is
    counted (full contribution) without being able to activate/rescue a point on
    its own.  None (default) = all contacts activate (legacy behaviour).

    share_contacts: if True (default), a contact may be shared to NON-owner mesh
    points (the radius + normal rule below), filling gaps so a mesh point can be
    supported by nearby compatible contacts.  If False, each contact contributes
    ONLY to its owner (nearest) mesh point — no sharing — so a point aggregates
    just the contacts it owns ("no_contact_sharing" ablation).

    Assignment rules:
      1. Each contact is owned by its single nearest mesh point.
      2. Mesh point X receives contact C if:
           dist(X, C) <= assign_radius
           AND angle(nrm[owner(C)], nrm[X]) <= normal_max_deg
         When share_contacts is False, additionally require owner(C) == X, so a
         contact only ever lands on the single mesh point nearest to it.
      3. Connected-component size filter: hit mesh points are grouped into
         clusters (linked when within link_radius metres of each other);
         any cluster with < min_cluster points is removed.  Unlike a
         morphological opening this never erodes the BORDER of a large patch —
         a point is dropped only if its whole connected blob is too small, so
         small islands die while points connected to the green mass are spared.
    """
    N_mesh     = len(mesh_pts)
    N_con      = len(contact_pts)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    cos_thresh = float(np.cos(np.deg2rad(normal_max_deg)))

    # Upload everything to the device once
    t_mesh  = torch.as_tensor(mesh_pts,   dtype=torch.float32, device=device)  # (N_mesh, 3)
    t_con   = torch.as_tensor(contact_pts, dtype=torch.float32, device=device) # (N_con,  3)
    t_mnrm  = torch.as_tensor(mesh_nrms,  dtype=torch.float32, device=device)  # (N_mesh, 3)

    # Step 1: nearest mesh point per contact → owner normals (chunked over contacts)
    owner_idxs = torch.empty(N_con, dtype=torch.long, device=device)
    for i in range(0, N_con, chunk):
        owner_idxs[i:i+chunk] = torch.cdist(t_con[i:i+chunk], t_mesh).argmin(dim=1)
    t_owner_n  = t_mnrm[owner_idxs]                          # (N_con, 3)

    # Step 2: radius + normal filter (chunked over mesh rows → (N_mesh, N_con) bool)
    valid_pairs = torch.zeros((N_mesh, N_con), dtype=torch.bool, device=device)
    for j in range(0, N_mesh, chunk):
        d_block   = torch.cdist(t_mesh[j:j+chunk], t_con)    # (chunk, N_con)
        within_r  = d_block <= assign_radius
        norm_dots = t_mnrm[j:j+chunk] @ t_owner_n.T          # (chunk, N_con)
        valid_pairs[j:j+chunk] = within_r & (norm_dots >= cos_thresh)

    # No sharing: restrict each contact to its owner (nearest) mesh point only, so
    # a mesh point aggregates exactly the contacts it owns (no radius/normal fan-out
    # to neighbours).  A contact C is kept only at row owner_idxs[C]; every other
    # row for that column must be cleared.  Rather than materialise a second dense
    # (N_mesh, N_con) owner_mask (≈1GB for large N_con), zero each column outside
    # its owner row in place: build a per-column "keep this row" test chunked over
    # mesh rows so peak extra memory is O(chunk × N_con), not O(N_mesh × N_con).
    if not share_contacts:
        for j in range(0, N_mesh, chunk):
            rows = torch.arange(j, min(j + chunk, N_mesh), device=device)
            # keep[r, C] = (owner_idxs[C] == r) for r in this row block
            keep = owner_idxs.unsqueeze(0) == rows.unsqueeze(1)   # (chunk, N_con) bool
            valid_pairs[j:j+chunk] &= keep

    # Activation set: if n_activating is given, only the first n_activating
    # contacts may ACTIVATE mesh points (Steps 3/hit).  The rest (e.g. density-
    # discarded sparse contacts) are reinstated later, only at already-active pts.
    # Instead of cloning the full (N_mesh, N_con) valid_pairs just to zero the
    # tail columns (~1GB for large N_con), carry a 1-D column mask and AND it in
    # only where act_pairs is consumed (the per-sensor hit test below).
    # Only the first n_activating (density-kept) contacts may ACTIVATE a mesh
    # point / seed a cluster; the discarded tail is reinstated afterwards via
    # `valid_pairs &= survive[...]`, i.e. only at points already kept alive by an
    # activating contact.  act_col is a (1, N_con) row mask broadcast against
    # valid_pairs (N_mesh, N_con); it is ANDed in only at the two activation
    # consumption sites (pre-morph hit + per-sensor cluster seeding) so we never
    # materialise a second full (N_mesh, N_con) tensor.  (Previously act_col was
    # computed but never applied — a no-op — so discarded contacts could activate
    # points on their own, defeating the whole point of reinstate_discarded.)
    if n_activating is not None and n_activating < N_con:
        act_col = (torch.arange(N_con, device=device) < n_activating).unsqueeze(0)
    else:
        act_col = None
    act_pairs = valid_pairs   # activation restriction applied via act_col below

    # Step 3: connected-component size filter — absolute link radius (metres)
    link_r = link_radius

    # per-contact sensor id → cluster each sensor independently
    sensors      = sorted({c["sensor_name"] for c in robot_contacts})
    sensor_to_id = {s: i for i, s in enumerate(sensors)}
    c_sid = torch.tensor([sensor_to_id[c["sensor_name"]] for c in robot_contacts],
                         device=device)
    S = len(sensors)

    # pre-morph mask is the union over all sensors (for visualization only).
    # Restrict to activating columns so reinstated/discarded contacts don't count
    # as activators here.
    if return_premorph:
        _act = act_pairs & act_col if act_col is not None else act_pairs
        pre_morph_hit_np = _act.any(dim=1).cpu().numpy().copy()
    else:
        pre_morph_hit_np = None

    # Step 3: connected-component size filter, PER SENSOR.  A small isolated blob
    # of one sensor is dropped on its own merits — a *different* sensor's dense
    # contacts in the same region can no longer rescue it.
    survive = torch.zeros((N_mesh, S), dtype=torch.bool, device=device)
    tot_clusters = tot_small = 0
    for s in range(S):
        cols_s = (c_sid == s).unsqueeze(0)                   # (1, N_con)
        if act_col is not None:
            cols_s = cols_s & act_col                        # activating cols only
        hit_s  = (act_pairs & cols_s).any(dim=1)             # (N_mesh,) this sensor only
        surv_s, nc, ns = _connected_component_survivors(
            hit_s, t_mesh, link_r, min_cluster, chunk, device)
        survive[:, s] = surv_s
        tot_clusters += nc; tot_small += ns
    _cluster_info = (f"per-sensor clusters {tot_clusters} (dropped {tot_small} "
                     f"<{min_cluster}pts)" if link_r > 0 and min_cluster > 1
                     else "no cluster filter")

    # keep a (mesh_pt, contact) pair iff the mesh point survived clustering FOR
    # THAT CONTACT'S sensor.  survive[:, c_sid] broadcasts per-sensor survival
    # back to every contact column; this also reinstates density-discarded
    # contacts only where their own sensor survived.
    valid_pairs &= survive[:, c_sid]                         # (N_mesh, N_con)

    hit   = valid_pairs.any(dim=1)
    n_hit = int(hit.sum().item())
    _reinstate_info = ""
    if n_activating is not None and n_activating < N_con:
        reinstated = int(valid_pairs[:, n_activating:].any(dim=0).sum())
        _reinstate_info = f" | reinstated {reinstated}/{N_con - n_activating} discarded"
    _assign_info = (f"link r={link_r*100:.1f}cm | {_cluster_info} | "
                    f"hits {n_hit}/{N_mesh}{_reinstate_info}")

    valid_pairs_cpu = valid_pairs.cpu()                      # already per-sensor masked
    hit_cpu         = hit.cpu().numpy()

    
    # convert sparse bool matrix → ragged contact lists per mesh pt
    pt_contact_lists: dict[int, list[int]] = {}
    for pt_idx in np.where(hit_cpu)[0]:
        contacts_for_pt = valid_pairs_cpu[pt_idx].nonzero(as_tuple=False).view(-1).numpy()
        pt_contact_lists[int(pt_idx)] = contacts_for_pt.tolist()

    max_k   = max((len(v) for v in pt_contact_lists.values()), default=1)
    indices = np.zeros((N_mesh, max_k), dtype=np.int64)
    mask    = np.zeros((N_mesh, max_k), dtype=bool)

    for pt_idx, c_list in pt_contact_lists.items():
        k = len(c_list)
        indices[pt_idx, :k] = c_list
        mask[pt_idx, :k]    = True

    if return_premorph:
        return indices, mask, _assign_info, pre_morph_hit_np
    return indices, mask, _assign_info


# ── precompute helpers ─────────────────────────────────────────────────────────

def build_sparse_pairs(contact_pts: np.ndarray,
                       robot_contacts: list,
                       mesh_pts: np.ndarray,
                       mesh_nrms: np.ndarray,
                       radius: float = PRECOMPUTE_RADIUS):
    """
    Build sparse (mesh_pt_idx, contact_idx, dist, dot) pairs for all pairs
    within `radius`. Returned arrays are all 1-D with the same length.

    Also returns owner_normal_idxs: for each contact, the index of its nearest
    mesh point (i.e. its 'owner').

    Uses a FAISS flat index + range_search instead of a dense torch.cdist:
    a full (N_con, N_mesh) distance matrix (e.g. 100k contacts x 15k mesh
    points = 6GB, built twice per robot for filtered + raw contacts) was the
    dominant per-object cost in --precompute. range_search only materializes
    the pairs actually within `radius`, and IndexFlatL2 is exact (same L2
    distances torch.cdist would give), so results are unchanged.
    """
    mesh_pts    = np.ascontiguousarray(mesh_pts,    dtype=np.float32)
    contact_pts = np.ascontiguousarray(contact_pts, dtype=np.float32).reshape(-1, 3)
    mesh_nrms   = np.ascontiguousarray(mesh_nrms,   dtype=np.float32)
    N_con = len(contact_pts)

    if N_con == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f, empty_i

    index = faiss.IndexFlatL2(3)
    index.add(mesh_pts)

    # owner: nearest mesh point per contact
    _, owner_idxs = index.search(contact_pts, 1)
    owner_idxs = owner_idxs[:, 0].astype(np.int32)
    owner_n    = mesh_nrms[owner_idxs]

    # sparse pairs within radius (FAISS range_search takes squared L2)
    lims, sq_dists, mesh_idx_hits = index.range_search(contact_pts, radius ** 2)
    con_idx  = np.repeat(np.arange(N_con, dtype=np.int32), np.diff(lims).astype(np.int64))
    mesh_idx = mesh_idx_hits.astype(np.int32)
    dists    = np.sqrt(np.maximum(sq_dists, 0.0)).astype(np.float32)
    # dot(mesh_nrm[i], owner_nrm[j])
    dots     = (mesh_nrms[mesh_idx] * owner_n[con_idx]).sum(axis=1).astype(np.float32)

    return mesh_idx, con_idx, dists, dots, owner_idxs


# ── reusable single-pair pipeline (no saving) ──────────────────────────────────

def _connected_component_survivors(hit_mask, t_mesh, link_r, min_cluster, chunk, device):
    """Given a (N_mesh,) bool hit mask, drop hit points whose connected blob
    (linked within link_r) is < min_cluster.  Returns (survivors, n_clusters, n_small)."""
    N_mesh = hit_mask.shape[0]
    if link_r <= 0 or not bool(hit_mask.any()) or min_cluster <= 1:
        return hit_mask.clone(), 0, 0
    hit_idx = torch.where(hit_mask)[0]
    H = int(hit_idx.shape[0])
    hpts = t_mesh[hit_idx]
    src_list, dst_list = [], []
    for j in range(0, H, chunk):
        nb = torch.cdist(hpts[j:j+chunk], hpts) <= link_r
        ii, jj = torch.where(nb)
        src_list.append(ii + j); dst_list.append(jj)
    src = torch.cat(src_list); dst = torch.cat(dst_list)
    labels = torch.arange(H, device=device)
    while True:
        cand = labels.clone()
        cand.scatter_reduce_(0, src, labels[dst], reduce="amin")
        cand = torch.minimum(cand, labels[cand])
        if torch.equal(cand, labels):
            break
        labels = cand
    uniq, inv, counts = torch.unique(labels, return_inverse=True, return_counts=True)
    keep_pt = counts[inv] >= min_cluster
    survivors = torch.zeros(N_mesh, dtype=torch.bool, device=device)
    survivors[hit_idx[keep_pt]] = True
    return survivors, int(uniq.shape[0]), int((counts < min_cluster).sum())
# ── main generation loop ───────────────────────────────────────────────────────

def _pipeline_overview(args) -> str:
    """One-line summary of the ACTIVE pipeline steps + their parameters, e.g.
    'sensor merge --> displacement gating (>=1cm) --> outlier rejection (keep 99%)
    --> mesh assignment (2.5cm, <=30deg) --> reinstate discarded -->
    cluster filter (>=12pts @ 3cm) --> avg dpose --> bilateral'.
    Optional steps are omitted when their flag is off."""
    steps = []
    _merge = resolve_merge_mode(getattr(args, "merge", None))
    if _merge != "none":
        steps.append(f"sensor merge ({_merge})")
    if getattr(args, "discard_small_contacts", True):
        steps.append(f"displacement gating (>={DPOS_MIN_M*100:g}cm)")
    steps.append(f"outlier rejection (keep {DENSITY_KEEP_PCT:g}%)")
    steps.append(f"mesh assignment ({ASSIGN_RADIUS*100:g}cm, <={NORMAL_MAX_DEG:g}deg)")
    if getattr(args, "reinstate_discarded", False):
        steps.append("reinstate discarded")
    steps.append(f"cluster filter (>={MIN_CLUSTER}pts @ {MORPH_RADIUS_M*100:g}cm)")
    steps.append("avg dpose")
    if getattr(args, "normalize_after_avg", True):
        steps.append("normalize after avg")
    if getattr(args, "bilateral_pass", False):
        steps.append("bilateral")
    return " --> ".join(steps)


def generate_dataset(args):
    dataset_dir = cfg["dataset_dir"]
    pt_dir      = os.path.join(dataset_dir, "pt_files")
    # When running as a parallel shard, each worker writes its own CSVs
    # (metadata_shardN.csv) which the parent merges at the
    # end.  csv_suffix is "" for a normal single-process run.
    csv_suffix  = getattr(args, "csv_suffix", "")
    csv_path    = os.path.join(dataset_dir, f"metadata{csv_suffix}.csv")
    os.makedirs(pt_dir, exist_ok=True)

    # Disjoint file_id block per shard so .pt names / file_ids never collide
    # across workers (worker w → ids [w*ID_BLOCK, ...]).  Sharding is by object,
    # so each object's <=3 tasks all land in one worker's block.
    id_base = getattr(args, "id_base", 0)

    # Parallel workers keep stdout quiet (only their fixed-row tqdm bar) so the
    # stacked bars stay legible; the parent prints the scan/summary instead.
    # A single-object probe (--object_name, as contact_loop.py fires after every
    # background parse to try generating that USD incrementally) is quiet too —
    # it runs often and is a no-op until that USD's last robot crosses THRESHOLD,
    # so the full scan/summary printout would just be noise most of the time.
    quiet = getattr(args, "num_shards", 1) > 1 or getattr(args, "object_name", None)
    def log(*a, **kw):
        if not quiet:
            print(*a, **kw)

    log("[PIPELINE] " + _pipeline_overview(args))

    META_COLS = ["file_id", "file_name", "robot_name",
                 "object_name", "object_class", "num_points"]
    df_meta = (pd.read_csv(csv_path) if os.path.exists(csv_path)
               else pd.DataFrame(columns=META_COLS))

    # skip_existing (and file_id allocation, below) must consult the CANONICAL
    # metadata.csv, not just this worker's shard CSV.  _merge_shard_csvs deletes
    # metadata_shardN.csv after merging it, so on every resumed run df_meta is
    # empty again -- deriving ids from it alone restarts each worker at id_base
    # and reissues file names earlier runs already handed to OTHER objects,
    # whose .pt then gets silently clobbered by torch.save (that is how
    # dataset_merged ended up with 624 rows over 344 file names).
    existing_pairs = set()      # (object, robot) already in the merged dataset
    canonical_rows = {}         # (object, robot) -> (file_id, file_name)
    taken_ids      = set()      # every file_id any run has already used

    # Every CSV any run left behind: the canonical one, plus leftover shard CSVs.
    # A killed --num_workers run never reaches _merge_shard_csvs (the PARENT runs
    # it after all workers exit), so metadata.csv may not exist at all while the
    # shard CSVs sit there full of finished pairs.
    for _csv in ([os.path.join(dataset_dir, "metadata.csv")]
                 + sorted(glob.glob(os.path.join(dataset_dir, "metadata_shard*.csv")))):
        if not os.path.exists(_csv) or _csv == csv_path:
            continue                    # csv_path is this run's own df_meta
        try:
            _cm = pd.read_csv(_csv)
        except Exception:
            continue                    # half-written CSV from a killed worker
        existing_pairs |= set(zip(_cm["object_name"], _cm["robot_name"]))
        canonical_rows.update({(r.object_name, r.robot_name):
                               (int(r.file_id), str(r.file_name))
                               for r in _cm.itertuples()})
        taken_ids |= {int(v) for v in _cm["file_id"]}

    def _alloc_file_id() -> int:
        """Lowest file_id in this worker's [id_base, id_base+ID_BLOCK) block that
        no canonical row or row written by this run already owns."""
        used = taken_ids | {int(v) for v in df_meta["file_id"]}
        i = id_base
        while i in used:
            i += 1
        return i

    precompute_dir = os.path.join(dataset_dir, "precompute")
    if args.precompute:
        os.makedirs(precompute_dir, exist_ok=True)

    # --object_name restricts the whole scan to one USD (instead of walking every
    # object's contact directory) so a single-object probe stays cheap enough to
    # fire after every background parse — see the quiet= comment above.
    if getattr(args, "object_name", None):
        available_usds = ([args.object_name]
                          if os.path.isdir(os.path.join(contact_data_base_dir, args.object_name))
                          else [])
    else:
        available_usds = [f for f in os.listdir(contact_data_base_dir)
                          if os.path.isdir(os.path.join(contact_data_base_dir, f))]

    # ── count contacts per (usd, robot) ──────────────────────────────────────
    log("[INFO] Scanning contact directories...")
    overview: dict[str, dict[str, int]] = {}
    for usd in available_usds:
        usd_dir = os.path.join(contact_data_base_dir, usd)
        robots  = [d for d in os.listdir(usd_dir) if os.path.isdir(os.path.join(usd_dir, d))]
        overview[usd] = {}
        for robot in robots:
            total = 0
            for root, _, files in os.walk(os.path.join(usd_dir, robot)):
                if "camera_touchframe" in root:
                    continue
                for fname in files:
                    m = CONTACT_FILE_RE.search(fname)
                    if m:
                        total += int(m.group(1))
            overview[usd][robot] = total

    df_ov = pd.DataFrame.from_dict(overview, orient="index").fillna(0).astype(int)
    df_ov = df_ov.reindex(sorted(df_ov.columns), axis=1).sort_index()
    df_ov["total"] = df_ov.sum(axis=1)
    df_ov.loc["TOTAL"] = df_ov.sum(axis=0)
    log(df_ov.to_string())

    # ── build task list ───────────────────────────────────────────────────────
    THRESHOLD = 50000
    df_chk    = df_ov.drop(index="TOTAL", errors="ignore")
    robots_all = {"anymal_c", "ridgeback_franka", "h1", "jackal_basic"}

    # A full sweep (no --object_name) requires EVERY robot to have >= THRESHOLD
    # contacts before adding ANY of the object's robots, so a bulk run never
    # produces an object with lopsided robot coverage.
    #
    # contact_loop.py's incremental probe (--object_name) loosens this to a
    # per-robot gate: whichever robots have individually crossed THRESHOLD get
    # added right away, instead of waiting on the slowest robot. skip_existing
    # (always passed by the probe) keys off (object, robot) pairs already in
    # metadata.csv, so this never re-adds a robot already generated -- the
    # remaining robots just get picked up by later probes once their own
    # contacts catch up.
    robots_required = sorted(robots_all)
    is_probe = bool(getattr(args, "object_name", None))

    tasks = []
    skipped_unknown = []
    skipped_incomplete = []   # (usd, reason) — missing/insufficient contacts for some robot
    for usd in df_chk.index:
        if database.get_by_name(usd) is None:
            skipped_unknown.append(usd)
            continue
        below = {r: int(df_chk.loc[usd, r]) if r in df_chk.columns else 0
                 for r in robots_required}
        failing = [f"{r}={n}" for r, n in below.items() if n < THRESHOLD]
        if is_probe:
            ready_robots = [r for r in robots_required if r not in {f.split("=")[0] for f in failing}]
            if not ready_robots:
                skipped_incomplete.append((usd, ", ".join(failing)))
                continue
        else:
            if failing:
                skipped_incomplete.append((usd, ", ".join(failing)))
                continue
            ready_robots = robots_required
        for robot in (ready_robots if args.robot == "all" else [args.robot]):
            if robot not in df_chk.columns or robot not in ready_robots:
                continue
            tasks.append((usd, robot))

    if skipped_unknown:
        log(f"[INFO] Skipped {len(skipped_unknown)} USDs not in object database: {skipped_unknown[:5]}{'...' if len(skipped_unknown) > 5 else ''}")
    if skipped_incomplete:
        gate_desc = ("no robot yet" if is_probe else "all robots")
        log(f"[INFO] Skipped {len(skipped_incomplete)} USDs lacking >={THRESHOLD} "
            f"contacts for {gate_desc} {robots_required}:")
        for usd, reason in skipped_incomplete[:20]:
            log(f"         {usd:<30} ({reason})")
        if len(skipped_incomplete) > 20:
            log(f"         ... and {len(skipped_incomplete) - 20} more")

    if args.object_category:
        cats = {usd: database.get_by_name(usd).get("category", "") for usd, _ in tasks}
        tasks = [(u, r) for u, r in tasks if cats[u] == args.object_category]
        log(f"[INFO] Filtered to {len(tasks)} tasks for category '{args.object_category}'")

    # ── object-level claim queue (parallel workers) ────────────────────────────
    # Sharded by OBJECT (not task) so each object's contacts + point-cloud cache
    # are owned by exactly one worker — no double-loading, no cache write races.
    # Objects used to be split by a static `unique_objs[shard::num_shards]`
    # formula decided up front, which let an uneven split (objects vary a lot
    # in task count) leave a worker — and its GPU — idle while siblings still
    # had a fat backlog. Instead, objects are claimed dynamically from a shared
    # pool (one atomically-created claim file per object under --claims_dir): a
    # worker that races through its light objects goes back for more instead of
    # finishing early, so all workers on a run tend to end together.
    num_shards = getattr(args, "num_shards", 1)
    shard      = getattr(args, "shard", 0)
    claims_dir = getattr(args, "claims_dir", None)
    tasks_by_obj: dict[str, list] = {}
    if num_shards > 1:
        for u, r in tasks:
            tasks_by_obj.setdefault(u, []).append((u, r))
        log(f"[INFO] shard {shard}/{num_shards}: {len(tasks_by_obj)} objects in "
            f"the shared pool, {len(tasks)} tasks — claiming dynamically")

    log(f"[INFO] {len(tasks)} tasks queued")
    if args.dry_run:
        return tasks

    # ── per-task loop ─────────────────────────────────────────────────────────
    current_usd    = None
    all_contacts   = {}
    cached_pts     = None
    cached_nrms    = None
    pcd_failed     = False

    # Collect every (object, robot) that was skipped or crashed, with the
    # reason, so a grouped summary can be printed when the run finishes.
    errors = []  # list of dicts: {object, robot, reason, info}
    def record_error(obj, rob, reason, info=""):
        errors.append({"object": obj, "robot": rob, "reason": reason, "info": info})

    # Per-pair OOM attempt counter. A pair that hits CUDA OOM is pushed back to
    # the END of the work queue (after freeing GPU memory) and retried later,
    # up to OOM_MAX_ATTEMPTS times, before being recorded as a hard error.
    attempts: dict[tuple, int] = {}

    def upd(pbar, obj, cat, rob, status, info=""):
        short_obj = obj[:20] + "…" if len(obj) > 20 else obj
        pbar.set_postfix_str(
            f"{short_obj} [{cat}] | {rob} | {status}" + (f" | {info}" if info else ""),
            refresh=True,
        )

    # When running as a parallel shard, each worker owns a fixed terminal row
    # (position=shard) so all workers' bars stack and update independently —
    # you can see what object each worker is on at a glance.  desc labels the row.
    num_shards = getattr(args, "num_shards", 1)
    shard      = getattr(args, "shard", 0)
    pbar_desc  = f"w{shard}" if num_shards > 1 else "dataset"
    pbar_kwargs = dict(desc=pbar_desc)
    if num_shards > 1:
        pbar_kwargs.update(position=shard, leave=True)

    # Work queue is a mutable deque so an OOM'd pair can be requeued to the back.
    # For a claim-queue shard it starts empty and is topped up from the shared
    # object pool as it drains (see _claim_next_object below); total is just an
    # even-split estimate for the bar's sizing, not a promise. total is a lower
    # bound either way (requeues add extra ticks); tqdm's bar can briefly exceed
    # 100% when retries happen, which is fine/informative.
    # Order the shared claim pool so a "round" of num_shards consecutive
    # claims spans light-to-heavy objects instead of clustering same-size
    # objects together — plain alphabetical order (the old `sorted(...)`)
    # gave no such guarantee, and since every worker builds this queue the
    # same way and races the SAME front of it, several workers landing on
    # e.g. 4 chair-sized objects at once (each with a big point cloud + big
    # in-memory robot_contacts list) was a matter of naming luck, not design.
    # Sort heaviest-first (_object_weight_proxy), slice into num_shards
    # contiguous weight strata, then zip the strata back together round-robin
    # so every window of num_shards claims has at most one object per
    # stratum — one heavy object, one light one, etc., never num_shards heavy
    # ones together.
    if num_shards > 1:
        _by_weight = sorted(tasks_by_obj, key=lambda u: -_object_weight_proxy(u))
        _n = len(_by_weight)
        _strata = [_by_weight[i * _n // num_shards:(i + 1) * _n // num_shards]
                   for i in range(num_shards)]
        remaining_objs = deque(
            obj for group in zip_longest(*_strata) for obj in group if obj is not None)
    else:
        remaining_objs = deque()
    # Tasks this worker actually ended up claiming -- `tasks` itself is now the
    # full shared pool (identical in every worker), so it can no longer stand
    # in for "my task count" in the error summary below like it used to when
    # sharding was a static a-priori split.
    n_claimed_tasks = 0

    # Objects this worker has claimed but not yet finished.  The parent watches
    # for a worker dying (the OOM killer takes one on a fat object now and then)
    # and RELEASES its unfinished claims so a restarted worker picks them up --
    # without this the claim file outlives the process that made it and the
    # object is silently dropped from the run.  A finished object gets an
    # <obj>.done marker so the parent releases only what was actually in flight.
    open_claims: list[str] = []

    def _mark_claims_done():
        """Flag every in-flight claim as finished (see open_claims)."""
        while open_claims:
            obj = open_claims.pop()
            try:
                with open(os.path.join(claims_dir, f"{obj}.done"), "w") as fh:
                    fh.write(f"shard={shard} pid={os.getpid()}\n")
            except OSError:
                pass

    def _claim_next_object():
        """Pull the next unclaimed object's tasks onto `work`. Claiming an
        object is a single atomic file creation (O_EXCL is atomic across
        processes on a local filesystem, no locking needed) so two workers
        racing for the same object never both win it. Returns True iff an
        object was claimed."""
        nonlocal n_claimed_tasks
        while remaining_objs:
            obj = remaining_objs.popleft()
            try:
                fd = os.open(os.path.join(claims_dir, f"{obj}.claim"),
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                # who owns it, so the parent can tell whose claims to release
                os.write(fd, f"shard={shard} pid={os.getpid()}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue  # a sibling worker already claimed it
            work.extend(tasks_by_obj[obj])
            n_claimed_tasks += len(tasks_by_obj[obj])
            open_claims.append(obj)
            return True
        return False

    work = deque(tasks) if num_shards <= 1 else deque()
    if num_shards > 1:
        _claim_next_object()
    bar_total = len(tasks) // num_shards if num_shards > 1 else len(tasks)
    with tqdm(total=max(bar_total, 1), **pbar_kwargs) as pbar:
      while True:
        if not work:
            # `work` only ever holds tasks of the currently claimed object(s)
            # (OOM requeues go to the back of this same deque), so an empty
            # queue means they are all finished -- safe to mark them done.
            _mark_claims_done()
            if num_shards <= 1 or not _claim_next_object():
                break
        usd, robot = work.popleft()
        pbar.update(1)
        step = "init"
        # Only set once the skip-existing checks below have passed and we're
        # about to actually touch the GPU (load contacts / build point cloud /
        # etc.). Guards the `finally` cleanup so a trivial "skip (exists)"
        # continue doesn't pay for a torch.cuda.empty_cache() sync — that call
        # is cheap while the allocator is empty but becomes a real, blocking
        # GPU sync (serialized across workers sharing a GPU) once it's holding
        # a real cache, turning every skip into a multi-second stall.
        did_work = False
        try:
            # --precompute_only never touches metadata.csv (it `continue`s before
            # the dataset-generation/save step below), so the metadata-based
            # already_done check further down never fires for it. Check the npz
            # itself instead, before doing any of the expensive contact-loading /
            # point-cloud / filtering work for this (usd, robot).
            if args.precompute_only and args.skip_existing:
                npz_name = f"{usd}__{robot}.npz".replace("/", "_")
                if os.path.isfile(os.path.join(precompute_dir, npz_name)):
                    upd(pbar, usd, "?", robot, "skip (precompute exists)")
                    continue

            existing = df_meta[(df_meta["robot_name"] == robot) & (df_meta["object_name"] == usd)]
            # skip if present in this worker's df OR (for shards) in canonical CSV
            already_done = (not existing.empty) or ((usd, robot) in existing_pairs)
            if already_done and args.skip_existing:
                upd(pbar, usd, "?", robot, "skip (exists)")
                continue
            did_work   = True
            is_new     = existing.empty
            if not is_new:                                  # already in this run's CSV
                current_id = int(existing.iloc[0]["file_id"])
                file_name  = str(existing.iloc[0]["file_name"])
            elif (usd, robot) in canonical_rows:             # regenerated pair:
                # reuse the id/name an earlier run gave it so the .pt is
                # replaced in place instead of duplicated under a fresh name.
                current_id, file_name = canonical_rows[(usd, robot)]
            else:
                current_id = _alloc_file_id()
                file_name  = f"{current_id:05d}.pt"

            # ── load contacts ─────────────────────────────────────────────
            step = "load contacts"
            if current_usd != usd:
                upd(pbar, usd, "?", robot, "loading contacts")
                del all_contacts; gc.collect()
                all_contacts = get_contact_points(usd)
                current_usd  = usd
                cached_pts   = None
                cached_nrms  = None
                pcd_failed   = False

            step = "DB lookup"
            usd_obj    = database.get_by_name(usd)
            usd_path   = usd_obj.get("usd_path")
            obj_class  = usd_obj.get("category", "Unknown")

            step = "extract robot contacts"
            raw = all_contacts.get(robot, [])
            if not raw:
                upd(pbar, usd, obj_class, robot, "WARN: no contacts")
                record_error(usd, robot, "no contacts")
                continue

            robot_contacts, valid_pos = [], []
            for c in raw:
                pos = c.get("contact_pos_obj_t0")
                if pos is not None and np.size(pos) == 3:
                    valid_pos.append(np.ravel(pos))
                    robot_contacts.append(c)
            if not valid_pos:
                upd(pbar, usd, obj_class, robot, "WARN: no valid positions")
                record_error(usd, robot, "no valid positions")
                continue

            contact_pts = np.asarray(valid_pos, dtype=np.float32).reshape(-1, 3)

            # ── optional: merge sensors before any filtering ───────────────
            _merge_map = merge_mapping_for(robot, args.merge)
            if _merge_map:
                robot_contacts = merge_contact_sensors(
                    robot_contacts, _merge_map,
                    strict=_merge_map is SENSOR_MERGE_MAPPING,
                    context=f"generate_dataset/{robot}")

            # ── optional: drop gather_mode=="locomotion" contacts from body
            # parts not in this robot's locomotion_bodyparts (config) ──────
            _loco_mask = locomotion_bodypart_mask(robot, robot_contacts)
            if not _loco_mask.all():
                robot_contacts = [c for c, keep in zip(robot_contacts, _loco_mask) if keep]
                contact_pts    = contact_pts[_loco_mask]

            # ── optional: discard too-small (|dpos| < DPOS_MIN_M) contacts BEFORE
            # the density/outlier filter, so they don't skew the kNN density ──
            if args.discard_small_contacts:
                step = "discard small contacts"
                contact_pts, robot_contacts, small_info, _ = discard_small_contacts(
                    contact_pts, robot_contacts)
                upd(pbar, usd, obj_class, robot, "discard small contacts", small_info)
                if len(contact_pts) == 0:
                    upd(pbar, usd, obj_class, robot, "WARN: all small-filtered", small_info)
                    record_error(usd, robot, "all contacts small-filtered", small_info)
                    continue

            # ── density filter ────────────────────────────────────────────
            step = "density filter"
            upd(pbar, usd, obj_class, robot, "density filter")
            contact_pts_raw   = contact_pts.copy()
            robot_contacts_raw = list(robot_contacts)
            contact_pts, robot_contacts, density_info, kept_mask = filter_contact_density(contact_pts, robot_contacts)
            if len(contact_pts) == 0:
                upd(pbar, usd, obj_class, robot, "WARN: all filtered", density_info)
                record_error(usd, robot, "all contacts density-filtered", density_info)
                continue

            # density-discarded (2% sparse) contacts — optionally reinstated
            disc_pts      = contact_pts_raw[~kept_mask]
            disc_contacts = [c for c, k_ in zip(robot_contacts_raw, kept_mask) if not k_]

            # ── build mesh point cloud (on-disk cache; per-usd in-memory reuse) ─
            if cached_pts is None:
                if pcd_failed:
                    record_error(usd, robot, "point cloud build failed (earlier robot)")
                    continue
                step = "load/build point cloud"
                upd(pbar, usd, obj_class, robot, "load/build point cloud")
                try:
                    cached_pts, cached_nrms = build_or_load_pointcloud(usd, usd_path)
                except ValueError as e:
                    upd(pbar, usd, obj_class, robot, f"WARN: {e}, skip")
                    record_error(usd, robot, "point cloud build failed", str(e))
                    pcd_failed = True; continue

            mesh_pts  = cached_pts
            mesh_nrms = cached_nrms

            # ── precompute sparse geometry web ────────────────────────────
            if args.precompute:
                step = "precompute"
                upd(pbar, usd, obj_class, robot, "precompute sparse pairs")
                all_sensors  = sorted({c["sensor_name"] for c in robot_contacts})
                sensor_to_id = {s: i for i, s in enumerate(all_sensors)}
                sensor_ids   = np.array([sensor_to_id[c["sensor_name"]]
                                         for c in robot_contacts], dtype=np.int32)
                dpos_arr  = np.array([c["displacement_obj_frame0"]["translation"]
                                      for c in robot_contacts], dtype=np.float32)
                dquat_arr = np.array([c["displacement_obj_frame0"]["rotation_quat"]
                                      for c in robot_contacts], dtype=np.float32)

                mi, ci, dists, dots, owner_idxs = build_sparse_pairs(
                    contact_pts, robot_contacts, mesh_pts, mesh_nrms,
                    radius=PRECOMPUTE_RADIUS,
                )
                # also build sparse pairs for raw (unfiltered) contacts
                all_sensors_raw  = sorted({c["sensor_name"] for c in robot_contacts_raw})
                s2id_raw         = {s: i for i, s in enumerate(all_sensors_raw)}
                sensor_ids_raw   = np.array([s2id_raw[c["sensor_name"]]
                                             for c in robot_contacts_raw], dtype=np.int32)
                mi_raw, ci_raw, dists_raw, dots_raw, owner_idxs_raw = build_sparse_pairs(
                    contact_pts_raw, robot_contacts_raw, mesh_pts, mesh_nrms,
                    radius=PRECOMPUTE_RADIUS,
                )

                npz_name = f"{usd}__{robot}.npz".replace("/", "_")
                np.savez_compressed(
                    os.path.join(precompute_dir, npz_name),
                    # mesh geometry
                    mesh_pts=mesh_pts,
                    mesh_nrms=mesh_nrms,
                    # filtered contacts
                    contact_pts=contact_pts,
                    sensor_ids=sensor_ids,
                    sensor_names=np.array(all_sensors),
                    dpos=dpos_arr,
                    dquat=dquat_arr,
                    sparse_mesh_idx=mi,
                    sparse_con_idx=ci,
                    sparse_dist=dists,
                    sparse_dot=dots,
                    sparse_owner_idx=owner_idxs,
                    # raw (pre-density-filter) contacts
                    contact_pts_raw=contact_pts_raw,
                    sensor_ids_raw=sensor_ids_raw,
                    sensor_names_raw=np.array(all_sensors_raw),
                    sparse_mesh_idx_raw=mi_raw,
                    sparse_con_idx_raw=ci_raw,
                    sparse_dist_raw=dists_raw,
                    sparse_dot_raw=dots_raw,
                    sparse_owner_idx_raw=owner_idxs_raw,
                    # metadata
                    precompute_radius=np.float32(PRECOMPUTE_RADIUS),
                )
                upd(pbar, usd, obj_class, robot, "precompute done", npz_name)
                if args.precompute_only:
                    continue

            # ── reinstate density-discarded contacts at already-active pts ─
            n_activating = None
            if args.reinstate_discarded and len(disc_contacts):
                n_activating   = len(robot_contacts)
                robot_contacts = robot_contacts + disc_contacts
                contact_pts    = np.concatenate([contact_pts, disc_pts], axis=0)

            # ── contact → mesh assignment with normal sharing ─────────────
            step = "contact assignment"
            upd(pbar, usd, obj_class, robot, "contact assignment")
            indices, mask, assign_info = assign_contacts_to_mesh(
                contact_pts, robot_contacts, mesh_pts, mesh_nrms,
                assign_radius  = ASSIGN_RADIUS,
                normal_max_deg = NORMAL_MAX_DEG,
                link_radius    = MORPH_RADIUS_M,
                n_activating   = n_activating,
                share_contacts = args.share_contacts,
            )

            if not mask.any():
                upd(pbar, usd, obj_class, robot, "WARN: no contacts assigned", assign_info)
                record_error(usd, robot, "no contacts assigned to mesh", assign_info)
                continue

            # ── average dpose per (mesh pt, sensor) ───────────────────
            # Bilateral in-bucket smoothing is applied by default (the saved
            # touch_data is the smoothed field); --no-bilateral_pass disables.
            step = "calc_dpose_torch"
            _bil = "averaging dpose (bilateral)" if args.bilateral_pass else "averaging dpose"
            upd(pbar, usd, obj_class, robot, _bil, assign_info)
            touch_data, dpose_info = calc_dpose_torch(
                robot_contacts, indices, mask,
                normalize_after_avg=args.normalize_after_avg,
                bilateral=args.bilateral_pass,
                sigma_c=args.bilateral_sigma_c,
                sigma_n=args.bilateral_sigma_n,
                radius=args.bilateral_radius,
                mesh_pts=mesh_pts, mesh_nrms=mesh_nrms)

            # ── save ──────────────────────────────────────────────────
            step = "save"
            upd(pbar, usd, obj_class, robot, "saving", dpose_info)
            save_path = os.path.join(pt_dir, file_name)
            # Last line of defence: a .pt name belongs to exactly one
            # (object, robot).  If the file on disk says otherwise the id
            # allocation went wrong somewhere -- fail this pair loudly
            # rather than overwrite another pair's data.
            if os.path.isfile(save_path):
                try:
                    _prev = torch.load(save_path, weights_only=False).get("metadata", {})
                except Exception:
                    _prev = {}
                if _prev and (_prev.get("object"), _prev.get("robot")) != (usd, robot):
                    raise RuntimeError(
                        f"{file_name} holds {_prev.get('robot')}/{_prev.get('object')}, "
                        f"refusing to overwrite it with {robot}/{usd} "
                        f"(file_id collision)")
            pts_t  = torch.from_numpy(mesh_pts)
            nrms_t = torch.from_numpy(mesh_nrms)
            torch.save({
                "points":     pts_t,
                "normals":    nrms_t,
                "touch_data": touch_data,
                "metadata":   {"robot": robot, "object": usd, "original_usd_path": usd_path},
            }, save_path)

            step = "update CSV"
            entry = {"file_id": current_id, "file_name": file_name,
                     "robot_name": robot, "object_name": usd,
                     "object_class": obj_class, "num_points": len(mesh_pts)}
            if is_new:
                df_meta = pd.concat([df_meta, pd.DataFrame([entry])], ignore_index=True)
            else:
                for k, v in entry.items():
                    df_meta.at[existing.index[0], k] = v
            df_meta.sort_values("file_id").to_csv(csv_path, index=False)

            upd(pbar, usd, obj_class, robot, "done")

        except Exception as e:
            # CUDA OOM is often transient (another object's cache still resident,
            # or a large object briefly spiking). Free GPU memory and requeue the
            # pair to the BACK of the work queue so it retries once other pairs
            # have run — up to OOM_MAX_ATTEMPTS before giving up.
            if _is_cuda_oom(e):
                key = (usd, robot)
                attempts[key] = attempts.get(key, 0) + 1
                # drop this object's in-memory caches so the retry reloads clean
                current_usd = None
                cached_pts = cached_nrms = None
                all_contacts = {}
                torch.cuda.empty_cache(); gc.collect()
                if attempts[key] < OOM_MAX_ATTEMPTS:
                    tqdm.write(
                        f"[OOM] {usd} / {robot} step={step} — requeueing "
                        f"(attempt {attempts[key]}/{OOM_MAX_ATTEMPTS})")
                    work.append((usd, robot))
                    continue
                tqdm.write(
                    f"[OOM] {usd} / {robot} — giving up after "
                    f"{OOM_MAX_ATTEMPTS} attempts")
                record_error(usd, robot, "CUDA OOM (max retries)",
                             f"{type(e).__name__}: {e}")
                continue

            tqdm.write(f"{'='*60}\nCRASH: {usd} / {robot}  step={step}\n{type(e).__name__}: {e}")
            traceback.print_exc()
            tqdm.write("="*60)
            record_error(usd, robot, f"CRASH at step '{step}'", f"{type(e).__name__}: {e}")
        finally:
            if did_work:
                torch.cuda.empty_cache()
                gc.collect()

    # ── error summary ─────────────────────────────────────────────────────────
    # Every (object, robot) that was skipped or crashed, grouped by reason, so
    # failures aren't lost in the scrollback. For parallel runs each worker dumps
    # its errors to a per-shard JSON the parent aggregates; a single-process run
    # prints its summary directly here. n_tasks_mine is this worker's own share
    # (num_shards>1: only what it actually claimed off the shared pool; a
    # single-process run owns the whole list).
    n_tasks_mine = n_claimed_tasks if num_shards > 1 else len(tasks)
    if csv_suffix:                          # parallel shard → hand off to parent
        err_path = os.path.join(dataset_dir, f"errors{csv_suffix}.json")
        with open(err_path, "w") as f:
            json.dump({"n_tasks": n_tasks_mine, "errors": errors}, f)
    else:
        print_error_summary(errors, n_tasks_mine)

    # Human-readable error_log.txt: one line per failed (object, robot) with the
    # reason. Shards write per-shard logs (error_log_shardN.txt) so they don't
    # clobber each other; a single-process run writes error_log.txt.
    log_path = os.path.join(dataset_dir, f"error_log{csv_suffix}.txt")
    with open(log_path, "w") as f:
        f.write(f"# {len(errors)} failed pair(s) of {n_tasks_mine} tasks\n")
        for e in errors:
            info = f"\t{e['info']}" if e.get("info") else ""
            f.write(f"{e['object']}\t{e['robot']}\t{e['reason']}{info}\n")

    return errors


def print_error_summary(errors, n_tasks, label=""):
    """Print a grouped summary of skipped/failed (object, robot) tasks."""
    n_done = n_tasks - len(errors)
    print(f"\n{'='*70}")
    print(f"RUN SUMMARY{label}: {n_done}/{n_tasks} tasks succeeded, "
          f"{len(errors)} skipped/failed")
    if errors:
        by_reason: dict[str, list[dict]] = {}
        for e in errors:
            by_reason.setdefault(e["reason"], []).append(e)
        print("-" * 70)
        for reason in sorted(by_reason):
            items = by_reason[reason]
            print(f"\n[{reason}]  ({len(items)})")
            for e in sorted(items, key=lambda x: (x["object"], x["robot"])):
                info = f"   — {e['info']}" if e["info"] else ""
                print(f"    {e['object']:<30} {e['robot']:<18}{info}")
    print(f"{'='*70}\n")


# ── parallel orchestration ──────────────────────────────────────────────────────

# Disjoint file_id block per worker so .pt filenames / file_ids never collide.
# 1e6 >> max files any single worker can produce (one object → ≤3 .pt files).
ID_BLOCK = 1_000_000


def _merge_shard_csvs(dataset_dir, base_name, num_shards, sort_cols, dedup_cols):
    """Concatenate per-shard CSVs (<base>_shardN.csv) into <base>.csv.

    Merges into any pre-existing <base>.csv (so a resumed run accumulates).
    Canonical rows are read first and shard rows appended after, so on a
    regenerated (object, robot) the freshly-produced shard row wins the
    dedup (keep="last").  Shard files are deleted after a successful write.
    Returns the number of merged rows.
    """
    final_path = os.path.join(dataset_dir, f"{base_name}.csv")
    # Globbed, not range(num_shards): a previous killed run may have used a
    # different --num_workers, and its leftover shard CSVs are just as valid.
    shard_paths = sorted(glob.glob(os.path.join(dataset_dir, f"{base_name}_shard*.csv")))
    frames = []
    if os.path.exists(final_path):
        frames.append(pd.read_csv(final_path))
    for shard_path in shard_paths:
        try:
            frames.append(pd.read_csv(shard_path))
        except Exception:
            print(f"[parallel] WARNING: unreadable {shard_path}, skipped")
    if not frames:
        return 0
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=dedup_cols, keep="last")
    merged = merged.sort_values(sort_cols).reset_index(drop=True)
    merged.to_csv(final_path, index=False)
    # clean up shard files only after the merged write succeeded
    for shard_path in shard_paths:
        if os.path.exists(shard_path):
            os.remove(shard_path)
    return len(merged)


def release_claims(claims_dir, shard, object_deaths, max_object_attempts):
    """Hand back the objects `shard` had claimed but not finished.

    A worker the kernel OOM-kills (which happens on the fattest objects --
    get_contact_points holds every robot's contacts for the whole object)
    leaves its .claim files behind, and since a claim is what stops any other
    worker touching that object, those objects would just vanish from the run.
    Claims carry `shard=<w>`, and a finished one carries an <obj>.done marker,
    so only what was genuinely in flight is released.

    An object released `max_object_attempts` times is left claimed on purpose:
    it is the one that keeps killing workers, and handing it round the pool
    forever would take the whole run down with it.

    Returns (released, abandoned) object-name lists; `object_deaths` is updated
    in place.
    """
    released, abandoned = [], []
    for claim in sorted(glob.glob(os.path.join(claims_dir, "*.claim"))):
        obj = os.path.basename(claim)[:-len(".claim")]
        if os.path.exists(os.path.join(claims_dir, f"{obj}.done")):
            continue                                   # finished, keep it claimed
        try:
            with open(claim) as fh:
                owner = fh.read()
        except OSError:
            continue
        if not owner.startswith(f"shard={shard} "):
            continue                                   # someone else's object
        deaths = object_deaths.get(obj, 0) + 1
        object_deaths[obj] = deaths
        if deaths >= max_object_attempts:
            if deaths == max_object_attempts:          # report it once, not per death
                abandoned.append(obj)
            continue                                   # leave it claimed
        try:
            os.remove(claim)
            released.append(obj)
        except OSError:
            pass
    return released, abandoned


def supervise_workers(spawn, n, claims_dir, max_worker_restarts=3,
                      max_object_attempts=2, restart_delay=20.0, poll=2.0,
                      log=None):
    """Run n workers to completion, restarting any that die.

    `spawn(w)` returns a fresh process object for shard w (anything with
    .poll()).  A worker that exits non-zero (137 / -9 = the OOM killer) has its
    unfinished claims released and is restarted, up to max_worker_restarts
    times.  Its shard CSV survives the death and is re-read on restart, so
    nothing it already wrote is redone or renumbered.

    Returns (codes, restarts, given_up) -- final exit code per shard (None for a
    shard still counted as succeeded), restarts per shard, and the objects no
    worker survived.
    """
    log = log or tqdm.write
    object_deaths: dict[str, int] = {}   # object -> times a worker died on it
    restarts  = [0] * n                  # per-shard restart count
    give_up   = []                       # objects no worker survived
    codes     = [None] * n
    procs     = [spawn(w) for w in range(n)]
    while any(p is not None for p in procs):
        for w, p in enumerate(procs):
            if p is None:
                continue
            code = p.poll()
            if code is None:
                continue
            if code == 0:
                codes[w] = 0
                procs[w] = None
                continue
            released, abandoned = release_claims(claims_dir, w, object_deaths,
                                                 max_object_attempts)
            give_up.extend(abandoned)
            killed = " (OOM-killed)" if code in (-9, 137) else ""
            if restarts[w] < max_worker_restarts:
                restarts[w] += 1
                log(f"[parallel] worker w{w} exited {code}{killed} — released "
                    f"{len(released)} claim(s), restart {restarts[w]}/"
                    f"{max_worker_restarts}"
                    + (f"; giving up on {abandoned}" if abandoned else ""))
                # let the freed memory actually come back before piling on again
                time.sleep(restart_delay)
                procs[w] = spawn(w)
            else:
                codes[w] = code
                procs[w] = None
                log(f"[parallel] worker w{w} exited {code}{killed} — released "
                    f"{len(released)} claim(s), restart limit reached, "
                    f"not restarting")
        if any(p is not None for p in procs):
            time.sleep(poll)
    return codes, restarts, give_up


def run_parallel(args):
    """Parent process: spawn N object-sharded workers (sharing GPU(s)), then
    merge their metadata CSVs into the canonical files."""
    import subprocess

    # workers run quiet, so print the active-step overview once here in the parent
    print("[PIPELINE] " + _pipeline_overview(args))

    n = args.num_workers
    dataset_dir = cfg["dataset_dir"]

    # forward the user-facing args to each worker; add shard/id_base/csv_suffix
    base_args = []
    if args.output_dir:
        base_args += ["--output_dir", str(cfg["dataset_dir"])]
    if args.robot != "all":
        base_args += ["--robot", args.robot]
    if args.object_category:
        base_args += ["--object_category", args.object_category]
    if args.skip_existing:
        base_args += ["--skip_existing"]
    if args.precompute:
        base_args += ["--precompute"]
    if args.precompute_only:
        base_args += ["--precompute_only"]
    # bilateral is on by default; forward --no-bilateral_pass when disabled
    base_args += ["--bilateral_pass" if args.bilateral_pass else "--no-bilateral_pass",
                  "--bilateral_sigma_c", str(args.bilateral_sigma_c),
                  "--bilateral_sigma_n", str(args.bilateral_sigma_n),
                  "--bilateral_radius",  str(args.bilateral_radius)]
    base_args += ["--normalize_after_avg" if args.normalize_after_avg
                  else "--no-normalize_after_avg"]
    # merge / reinstate_discarded / discard_small_contacts / normalize_after_avg
    # are on by default (the full pipeline). Forward the explicit form so
    # workers see the same setting the parent resolved, regardless of default.
    base_args += ["--discard_small_contacts" if args.discard_small_contacts
                  else "--no-discard_small_contacts"]
    base_args += ["--merge", args.merge]
    base_args += ["--reinstate_discarded" if args.reinstate_discarded
                  else "--no-reinstate_discarded"]
    base_args += ["--share_contacts" if args.share_contacts
                  else "--no-share_contacts"]

    # ── dry run: don't spawn workers; show the plan ───────────────────────────
    if args.dry_run:
        print(f"[parallel] DRY RUN — would launch {n} workers (sharded by object, "
              f"claimed dynamically from a shared pool)")
        # one lightweight in-process pass: build the full (unsharded) task list
        # and print the scan/summary. Objects are now claimed live as workers
        # finish theirs, not split by a fixed formula, so there's no fixed
        # per-worker split left to preview here — just the pool size.
        single = argparse.Namespace(**vars(args))
        single.num_shards = 1
        single.shard = 0
        single.csv_suffix = ""
        single.id_base = 0
        tasks = generate_dataset(single)       # dry_run=True → returns task list
        if tasks:
            unique_objs = sorted({u for u, _ in tasks})
            print(f"[parallel]   {len(unique_objs)} objects, {len(tasks)} tasks "
                  f"in the shared pool ({n} workers will claim from it live)")
        return

    # ── GPU assignment ────────────────────────────────────────────────────────
    # Respect the caller's CUDA_VISIBLE_DEVICES: build the list of *visible*
    # physical GPUs, then round-robin workers across them.  Each worker gets its
    # own CUDA_VISIBLE_DEVICES so torch.cuda inside it sees exactly one GPU
    # (cuda:0 → that physical device).  With one visible GPU, all workers share
    # it (intended); with several, workers spread out.
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "":
        gpu_ids = [g.strip() for g in cvd.split(",") if g.strip() != ""]
    else:
        # no restriction set → discover device count, default to all
        try:
            ngpu = torch.cuda.device_count()
        except Exception:
            ngpu = 1
        gpu_ids = [str(i) for i in range(max(1, ngpu))]
    print(f"[parallel] launching {n} workers (claiming objects live from a "
          f"shared pool) across GPU(s) {gpu_ids}")

    # ── CPU thread budget ─────────────────────────────────────────────────────
    # Split the cores across workers so the combined thread pools don't
    # oversubscribe the CPU.  --cpu_threads overrides; default = cores // n
    # (at least 1), leaving the box responsive instead of thrashing.
    n_cores = os.cpu_count() or 1
    if args.cpu_threads > 0:
        threads_per_worker = args.cpu_threads
    else:
        threads_per_worker = max(1, n_cores // (n+1))
    print(f"[parallel] {n_cores} cores → {threads_per_worker} threads/worker "
          f"({n} workers)")

    # ── shared object-claim pool ──────────────────────────────────────────────
    # Workers no longer get a fixed a-priori object split; each claims objects
    # live from this shared directory (one atomically-created file per claimed
    # object) as it runs out of work, so a worker that races through its light
    # objects goes back for more instead of finishing early and idling its GPU.
    import shutil
    claims_dir = os.path.join(dataset_dir, f".gen_claims_{os.getpid()}")
    shutil.rmtree(claims_dir, ignore_errors=True)
    os.makedirs(claims_dir, exist_ok=True)

    # Recover a previous run that was killed before the merge below ever ran:
    # fold its leftover shard CSVs into metadata.csv now, so the workers about to
    # start see those pairs as existing.  Then warm the .pt scan cache once here
    # instead of having all n workers pay the cold scan simultaneously.
    if not args.precompute_only:
        _recovered = _merge_shard_csvs(dataset_dir, "metadata", n, ["file_id"],
                                       dedup_cols=["object_name", "robot_name"])
        if _recovered:
            print(f"[parallel] recovered leftover shard CSVs -> metadata.csv "
                  f"({_recovered} rows) before starting")

    print(f"[parallel] each worker owns one progress row below (w0..w{n-1}); "
          f"the postfix shows its current object/robot/step\n")
    def _spawn(w):
        cmd = [sys.executable, os.path.abspath(__file__), *base_args,
               "--num_shards", str(n),
               "--shard",      str(w),
               "--id_base",    str(w * ID_BLOCK),
               "--csv_suffix", f"_shard{w}",
               "--claims_dir", claims_dir]
        # pin this worker to one visible GPU (round-robin over gpu_ids) and cap
        # its CPU thread pools so N workers don't oversubscribe the cores
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids[w % len(gpu_ids)]
        env["GEN_CPU_THREADS"] = str(threads_per_worker)
        return subprocess.Popen(cmd, env=env)

    codes, restarts, give_up = supervise_workers(
        _spawn, n, claims_dir,
        max_worker_restarts=args.max_worker_restarts,
        max_object_attempts=args.max_object_attempts,
        restart_delay=args.restart_delay)

    shutil.rmtree(claims_dir, ignore_errors=True)
    # move the cursor below the N stacked (leave=True) worker bars before the
    # parent prints its merge summary, so nothing overwrites a bar row
    print("\n" * n)
    failed = [w for w, c in enumerate(codes) if c not in (0, None)]
    if failed:
        print(f"[parallel] WARNING: workers {failed} exited non-zero — "
              f"merging whatever shard CSVs exist anyway")
    if any(restarts):
        print(f"[parallel] worker restarts: "
              + ", ".join(f"w{w}={c}" for w, c in enumerate(restarts) if c))
    if give_up:
        print(f"[parallel] {len(give_up)} object(s) killed a worker "
              f"{args.max_object_attempts}x and were left unprocessed: {sorted(set(give_up))}")

    if not args.precompute_only:
        n_meta  = _merge_shard_csvs(dataset_dir, "metadata", n, ["file_id"],
                                    dedup_cols=["object_name", "robot_name"])
        print(f"[parallel] merged → metadata.csv ({n_meta} rows)")

    # ── aggregate per-shard error summaries into one ──────────────────────────
    all_errors, total_tasks = [], 0
    for w in range(n):
        err_path = os.path.join(dataset_dir, f"errors_shard{w}.json")
        if not os.path.exists(err_path):
            continue
        with open(err_path) as f:
            data = json.load(f)
        all_errors.extend(data.get("errors", []))
        total_tasks += data.get("n_tasks", 0)
        os.remove(err_path)
        # per-shard human-readable log is now redundant; fold into the merged one
        shard_log = os.path.join(dataset_dir, f"error_log_shard{w}.txt")
        if os.path.exists(shard_log):
            os.remove(shard_log)
    print_error_summary(all_errors, total_tasks, label=f" ({n} workers)")

    # merged human-readable error_log.txt across all shards
    log_path = os.path.join(dataset_dir, "error_log.txt")
    with open(log_path, "w") as f:
        f.write(f"# {len(all_errors)} failed pair(s) of {total_tasks} tasks "
                f"({n} workers)\n")
        for e in all_errors:
            info = f"\t{e['info']}" if e.get("info") else ""
            f.write(f"{e['object']}\t{e['robot']}\t{e['reason']}{info}\n")

    print("[parallel] done")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Affordance dataset generator")
    parser.add_argument("--robot",           type=str, default="all",
                        help="Robot name or 'all'")
    parser.add_argument("--object_category", type=str, default=None,
                        help="Filter to one object category")
    parser.add_argument("--object_name", type=str, default=None,
                        help="Restrict the scan/task-list to exactly one USD "
                             "(the contact_data_root subdirectory name, same "
                             "string as database.get_by_name's key). Used by "
                             "contact_loop.py to probe-generate a single object "
                             "incrementally, right after its contacts finish "
                             "parsing, instead of waiting for a full separate "
                             "sweep over every object at the end. Unlike a full "
                             "sweep (which requires 'every robot >= THRESHOLD' "
                             "before adding any of an object's robots), a probe "
                             "gates per-robot: whichever robots are individually "
                             ">= THRESHOLD get added right away, and the rest "
                             "are picked up by later probes -- so this is a "
                             "no-op only if NO robot on the USD is ready yet.")
    parser.add_argument("--output_dir",      type=str, default=None,
                        help="Dataset output directory, relative to the project "
                             "root (absolute paths also accepted). Overrides "
                             "dataset_dir from project_config.json. The "
                             "point-cloud cache stays in the configured "
                             "dataset_dir and is shared across output dirs.")
    parser.add_argument("--skip_existing",   action="store_true",
                        help="Skip (object, robot) pairs already generated. Existence is read from metadata.csv and any leftover metadata_shard*.csv.")
    parser.add_argument("--dry_run",         action="store_true",
                        help="Print task list without generating anything")
    parser.add_argument("--precompute",      action="store_true",
                        help="Save sparse geometry .npz files to dataset_dir/precompute/ for fast parameter tuning")
    parser.add_argument("--precompute_only", action="store_true",
                        help="Like --precompute but skip dataset generation entirely (implies --precompute)")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Run N parallel worker processes, pinned round-robin to "
                             "the GPUs in CUDA_VISIBLE_DEVICES (or all GPUs if unset). "
                             "Objects (not GPUs) are claimed live from a pool shared "
                             "across workers, so a worker that finishes its objects "
                             "early goes back for more instead of idling its GPU while "
                             "siblings still have work. Parent merges their CSVs at the end.")
    parser.add_argument("--max_worker_restarts", type=int, default=3,
                        help="Restart a parallel worker that exits non-zero (the OOM "
                             "killer takes one on a fat object now and then) up to N "
                             "times. Its unfinished object claims are released first, "
                             "so the objects it was holding go back into the shared "
                             "pool instead of being silently dropped from the run. "
                             "0 disables restarting.")
    parser.add_argument("--max_object_attempts", type=int, default=2,
                        help="Give up on an object after N workers have died on it "
                             "(it stays claimed so nobody retries it) and report it "
                             "at the end, instead of letting one huge object kill "
                             "worker after worker.")
    parser.add_argument("--restart_delay", type=float, default=20.0,
                        help="Seconds to wait before respawning a dead worker, so the "
                             "memory it was holding is actually back before another "
                             "process starts claiming objects.")
    parser.add_argument("--cpu_threads", type=int, default=0,
                        help="CPU thread cap per worker for BLAS/OMP/FAISS/torch. "
                             "0 (default) = cores // num_workers, so workers don't "
                             "oversubscribe the CPU. Set explicitly to override.")
    parser.add_argument("--bilateral_pass", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Edge-preserving (bilateral) in-bucket smoothing of the "
                             "per-contact dpos/rot_axis before averaging (weighted by "
                             "raw-contact distance and owner-normal angle). On by "
                             "default; pass --no-bilateral_pass to disable. The saved "
                             "'touch_data' is the smoothed field.")
    parser.add_argument("--bilateral_sigma_c", type=float, default=BILATERAL_SIGMA_C,
                        help="Bilateral closeness (mesh-distance) Gaussian sigma [m].")
    parser.add_argument("--bilateral_sigma_n", type=float, default=BILATERAL_SIGMA_N,
                        help="Bilateral range Gaussian sigma on (1 - cos(normal angle)).")
    parser.add_argument("--bilateral_radius", type=float, default=BILATERAL_RADIUS,
                        help="Bilateral spatial neighbour cutoff radius [m].")
    parser.add_argument("--normalize_after_avg",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Unit-normalize each bucket's averaged dpos/rot_axis "
                             "AFTER the per-bucket average and BEFORE bilateral "
                             "smoothing, so smoothing blends pure directions. On by "
                             "default; pass --no-normalize_after_avg to ablate.")
    parser.add_argument("--merge", choices=MERGE_MODES, default=None,
                        help="How to group contact sensors BEFORE assignment. "
                             "'merge_all' (default) uses the coarse semantic "
                             "taxonomy — every foot into one group, every shank "
                             "into another — which yields denser regions but "
                             "discards left/right and per-leg identity. 'urdf' "
                             "merges only the sensors whose links were rigidly "
                             "folded together when the URDF was pruned, so no "
                             "body part the pruned kinematics can distinguish is "
                             "lost (only ridgeback_franka is affected). 'none' "
                             "keeps every sensor separate.")
    parser.add_argument("--merge_sensors", action=argparse.BooleanOptionalAction,
                        default=None, help=argparse.SUPPRESS)   # deprecated
    parser.add_argument("--reinstate_discarded", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Count density-discarded (2%% sparse) contacts that "
                             "fall within assign_radius of an ALREADY-ACTIVE mesh "
                             "point (full contribution). They never activate a point "
                             "on their own. On by default (the full pipeline); pass "
                             "--no-reinstate_discarded to ablate.")
    parser.add_argument("--share_contacts", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Share each contact to NON-owner mesh points within "
                             "assign_radius (+ normal check), filling gaps so a mesh "
                             "point can be supported by nearby compatible contacts. On "
                             "by default (the full pipeline); pass --no-share_contacts "
                             "to ablate, so a mesh point aggregates ONLY the contacts it "
                             "is the nearest (owner) of.")
    parser.add_argument("--discard_small_contacts",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Discard contacts whose |dpos| < DPOS_MIN_M (%dcm) "
                             "BEFORE the density/outlier filter, so the too-small "
                             "contacts don't skew the kNN density estimate the "
                             "outlier removal is based on. On by default; with it "
                             "off, small-|dpos| contacts are NOT filtered anywhere "
                             "else downstream — they still activate mesh points and "
                             "count toward no_nearby_pts. Pass "
                             "--no-discard_small_contacts to keep them."
                             % int(DPOS_MIN_M * 100))
    # internal flags set by the parent when spawning workers — not for manual use
    parser.add_argument("--shard",       type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--num_shards",  type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--id_base",     type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--csv_suffix",  type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--claims_dir",  type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    # --merge wins; the deprecated --merge_sensors/--no-merge_sensors still map
    # onto it so existing commands keep working. Default stays merge_all, which
    # is what --merge_sensors defaulted to. Resolved BEFORE --output_dir below,
    # since --output_dir's merge_all default routes off this.
    if args.merge is None:
        if args.merge_sensors is None:
            args.merge = "merge_all"
        else:
            args.merge = resolve_merge_mode(args.merge_sensors)
            print("[deprecated] --%smerge_sensors -> --merge %s"
                  % ("" if args.merge_sensors else "no-", args.merge))
    elif args.merge_sensors is not None:
        raise SystemExit("pass either --merge or the deprecated --merge_sensors, not both")
    args.merge_sensors = args.merge != "none"      # legacy readers

    # --output_dir redirects every dataset artefact (pt_files/, metadata.csv,
    # precompute/, error logs) without touching project_config.json.
    # With no explicit --output_dir, --merge merge_all writes to project_config's
    # dataset_dir_merged instead of dataset_dir -- so the merged and unmerged
    # datasets never collide in the same folder just because merge_all is the
    # default mode.
    if args.output_dir:
        out = Path(args.output_dir)
        if not out.is_absolute():
            out = Path(cfg["project_root"]) / out
        cfg["dataset_dir"] = out
        os.makedirs(out, exist_ok=True)
        print(f"[config] dataset_dir -> {out}")
    elif args.merge == "merge_all":
        out = cfg["dataset_dir_merged"]
        cfg["dataset_dir"] = out
        os.makedirs(out, exist_ok=True)
        print(f"[config] --merge merge_all -> dataset_dir_merged: {out}")

    if args.precompute_only:
        args.precompute = True

    if args.num_workers > 1 and args.num_shards == 1:
        run_parallel(args)          # parent: spawn workers, then merge
    else:
        generate_dataset(args)      # single process, or one worker shard
