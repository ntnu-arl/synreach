"""Parses the robot-state / contact-force windows emitted by ContactLogger and expresses
all base (root) quantities, the object-pose/velocity windows and the contact-force window
in the **t0 object frame** — the object frame at the moment of contact.

NOTE on time ordering (propagation logging): a touch enters at index 0 and PROPAGATES down
the rolling history buffer; the log fires only when it reaches the OLDEST slot. So index -1
of the object/force windows is the TOUCH (t0) and index 0 is the newest frame (aftermath).
robot_*_at_touch is a single frame sampled AT the touch. The robot_*_history windows are
TWICE as long as the object/force windows (see contact_logging.py's robot_history_length):
idx history_length-1 is the touch (matching the "_at_touch" frame), idx 0..history_length-2 is
the same touch→aftermath span the object/force windows cover, and idx history_length..-1 is an
extra history_length steps of run-up BEFORE the touch. history_length here is half the robot
window's length, i.e. len(robot_root_state_history) // 2.

CONTACTLOG keys handled (see contact_logging.py):
    obj_pose_history          : array(T,7)  object pos(3)+quat(4), WORLD frame; idx -1=touch(t0)
    robot_root_state_at_touch : array(13)   root pos(3)+quat(4)+lin_vel(3)+ang_vel(3), WORLD, at touch
    robot_joint_pos_at_touch  : array(J)    joint positions at touch (joint space, no frame)
    robot_joint_vel_at_touch  : array(J)    joint velocities at touch (joint space, no frame)
    contact_force_w_history   : array(T,3)  filtered robot<->object force, WORLD frame
    object_vel_w_history      : array(T,6)  object root vel window lin(3)+ang(3), WORLD frame
    contact_pos_w             : array(3)    contact point at the touch, WORLD frame
    robot_root_state_history  : array(2T,13) root pos(3)+quat(4)+lin_vel(3)+ang_vel(3) window,
                                 WORLD frame; idx T-1=touch(t0), 0=newest, T..-1=run-up BEFORE
                                 the touch (see NOTE above) — use for approach angle/velocity.
    robot_joint_pos_history   : array(2T,J) joint position window (joint space, no frame)
    robot_joint_vel_history   : array(2T,J) joint velocity window (joint space, no frame)

t0 object frame transform (p0, q0 = object pos/quat at index -1 = the touch, q0c = conj):
    position    p_obj = quat_apply(q0c, p_w - p0)          # translation + rotation
    orientation q_obj = quat_mul(q0c, q_w)                 # rotation
    velocity    v_obj = quat_apply(q0c, v_w)               # rotation only (free vector)
    force       f_obj = quat_apply(q0c, f_w)               # rotation only (free vector)

REWRITTEN IN PLACE into the t0 object frame:
    robot_root_state_at_touch : single frame -> [pos_obj(3),quat_obj(4),lin_obj(3),ang_obj(3)]
    contact_force_w_history   : each frame rotated into obj frame (T,3); idx -1=touch
    object_vel_w_history      : each frame rotated into obj frame (T,6); idx -1=touch
    obj_pose_history          : each frame -> obj-frame pose (T,7); touch frame (idx -1)=identity
    robot_root_state_history  : each frame -> obj-frame [pos(3),quat(4),lin(3),ang(3)] (2T,13),
                                 same per-frame transform as robot_root_state_at_touch
Joint pos/vel (both the single at-touch frame and the *_history windows) are left untouched
(joint space, no world/object frame to transform between).
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
from pathlib import Path
import re
import os
import json
import pickle
import shutil
import numpy as np
import csv
import torch
import isaaclab.utils.math as math_utils
import argparse
from tqdm import tqdm
import sys
from datetime import datetime

# Locate project root (dir containing project_config.json) so load_config is importable.
_here = Path(__file__).resolve()
_project_root = next((p for p in _here.parents if (p / "project_config.json").exists()), None)
if _project_root is not None:
    sys.path.insert(0, str(_project_root / "utils"))
from load_config import cfg

DISPLACEMENT_THRESHOLD_M = 0.6  # 10 cm
_BATCH_SIZE = 8192  # contacts per GPU batch in parse_contact_log

# eval() namespace for CONTACTLOG dict literals. The logged history windows contain bare
# `nan` tokens (from NaN-filled run-up frames); without these names eval() raises NameError
# and every entry is silently dropped. `np` is needed for the `np.array(...)` rewrite.
_EVAL_GLOBALS = {"np": np, "nan": float("nan"), "inf": float("inf")}

# Displacement-gating keep window (must match generate_dataset.DPOS_MIN_M /
# DPOS_MAX_M).  Used to tally, per pkl, how many contacts are too small / valid /
# too large so the per-robot metadata.csv records data quality at write time.
DPOS_MIN_M = 0.01   # 1 cm
DPOS_MAX_M = 1.00   # 100 cm

# A contact is considered "near" a GPU narrow-phase corruption error if one fired in the raw
# Kit log within this many ms of the contact's own log line. Wide enough to catch an error that
# landed on an adjacent step, tight enough not to blanket-flag an entire multi-minute run.
PHYSX_ERROR_WINDOW_MS = 100

# Matches the GPU narrow-phase corruption errors PhysX emits when a contact/patch buffer
# overflows a preallocated size ("PhysX error: Scene state is corrupted..." / "GPU
# compressContactStageN fail to launch kernel..."). PhysX is known to keep re-emitting
# stale/garbage buffer contents on the following step(s) after one of these rather than a clean
# empty result, so contacts logged near one are suspect. Captured HERE, at parse time, because
# process_run_log() deletes the raw log right after this function returns -- this is the only
# point the two can ever be cross-referenced again.
_PHYSX_CORRUPTION_RE = re.compile(
    r"\[([\d,]+)ms\].*PhysX error:.*(?:Scene state is corrupted|fail to launch kernel)"
)
_LINE_MS_RE = re.compile(r"\[([\d,]+)ms\]")


def _physx_error_timestamps_ms(log: str) -> np.ndarray:
    """Sorted array of ms timestamps for every GPU narrow-phase corruption error line in the raw
    Kit log. Empty array if the run never hit one."""
    out = []
    for m in _PHYSX_CORRUPTION_RE.finditer(log):
        try:
            out.append(int(m.group(1).replace(",", "")))
        except ValueError:
            continue
    return np.array(sorted(out), dtype=np.int64)


def _line_ms_timestamp(log: str, offset: int):
    """ms timestamp of the log line containing character offset, or None if it has none."""
    line_start = log.rfind("\n", 0, offset) + 1
    m = _LINE_MS_RE.search(log, line_start, offset)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _parse_contactlog_entry(m: str):
    """Parse one CONTACTLOG payload (the ``{...}`` captured by the CONTACTLOG regex).

    Current loggers (contact_logging.py) emit this as JSON -- try that first, since
    json.loads is a C-accelerated parser and needs none of the string surgery below. This is
    the fast path for any log written after the JSON serialization switch.

    Falls back to the old Python-repr eval() path for logs written before that switch: those
    entries are repr(dict) text (numpy `array(...)` reprs, bare `nan`/`inf` tokens, unquoted
    keys) which only eval() can parse. Keeping this means already-collected/on-disk kit logs
    don't need to be re-run through the sim -- both formats parse to the same plain
    list/float/str/None structure either way (np.asarray() downstream doesn't care whether it
    started from a Python list or an ndarray).
    """
    try:
        return json.loads(m), False  # (data, is_legacy)
    except json.JSONDecodeError:
        pass
    entry = m.replace("array(", "np.array(")
    entry = re.sub(r",\s*dtype=float32\s*\)", ")", entry)
    return eval(entry, _EVAL_GLOBALS), True


def _drift_window_counts(contacts: list) -> tuple[int, int, int]:
    """Return (num_below_1cm, num_in_window, num_above_100cm) over the contact
    drift ||contact_pos_obj_t1 - contact_pos_obj_t0|| — the exact quantity
    generate_dataset.discard_small_contacts gates on."""
    n_below = n_in = n_above = 0
    for c in contacts:
        p0 = c.get("contact_pos_obj_t0")
        p1 = c.get("contact_pos_obj_t1")
        if p0 is None or p1 is None:
            continue
        a0 = np.asarray(p0, dtype=np.float32).ravel()
        a1 = np.asarray(p1, dtype=np.float32).ravel()
        if a0.shape != (3,) or a1.shape != (3,):
            continue
        if np.any(np.isnan(a0)) or np.any(np.isnan(a1)):
            continue
        d = float(np.linalg.norm(a1 - a0))
        if d < DPOS_MIN_M:
            n_below += 1
        elif d > DPOS_MAX_M:
            n_above += 1
        else:
            n_in += 1
    return n_below, n_in, n_above

logfile_for_testing = str(cfg["kit_log_dir"] / "kit_example.log")
parser = argparse.ArgumentParser(description="Test parser for new robot-state / force fields.")
parser.add_argument("--mode", type=str, default="manual_logparse", help="Mode to run")
# background_parse mode: parse a single already-staged log file and exit. This is what
# pipeline/contact_loop.py's spawn_background_parse() launches as a detached subprocess so a
# play_*.py script's log gets parsed while the NEXT simulation run is already starting,
# instead of blocking the orchestrator's loop -- see stage_log_for_background_parse() below.
parser.add_argument("--log_file", type=str, default=None, help="[background_parse] Path to the staged log file to parse.")
parser.add_argument("--sim_steps", type=int, default=0, help="[background_parse] sim_steps to record in metadata.csv.")
parser.add_argument("--num_envs", type=int, default=0, help="[background_parse] num_envs to record in metadata.csv.")
parser.add_argument("--num_episodes", type=int, default=None, help="[background_parse] num_episodes to record in metadata.csv.")
parser.add_argument("--contact_data_root", type=str, default=None,
                    help="Write parsed pkls under this root instead of project_config's contact_data_root, "
                         "e.g. to keep visualization-only runs out of the dataset.")
args_cli, _ = parser.parse_known_args()


def _process_batch_gpu(entries: list, device: str) -> list:
    """Compute contact_pos_obj_t0/t1 and displacement_obj_frame0 for a batch on GPU, and
    additionally transform the new robot base state + contact-force window into the t0
    object frame (in place).

    Same displacement logic as parse_log._process_batch_gpu; the extra block at the end
    handles the new fields.  Entries missing the new keys are handled gracefully.
    """
    N = len(entries)
    if N == 0:
        return entries

    # Stack all object pose histories: (N, T, 7). idx -1 = the touch (t0), idx 0 = newest
    # (aftermath). The touch propagates down the rolling buffer; the log fires when it reaches
    # the oldest slot, so t0 is at index -1 and the window is the touch→aftermath trajectory.
    obj_stack = torch.tensor(
        [e["obj_pose_history"] for e in entries], dtype=torch.float32, device=device
    )
    # Stack contact positions — safely flatten to 1-D and take first 3 values
    cp_stack = torch.tensor(
        [np.asarray(e["contact_pos_w"], dtype=np.float32).reshape(-1)[:3] for e in entries],
        dtype=torch.float32, device=device,
    )  # (N, 3)

    _, T, _ = obj_stack.shape

    # ── Valid frame mask ─────────────────────────────────────────────────────────
    # Episodes run longer than history_length, so by the time a touch reaches t0 the window
    # is fully real. But guard anyway: a frame is valid iff its object pose is not NaN. This
    # keeps the displacement search from crossing into any stray NaN.
    valid_mask = ~torch.isnan(obj_stack).any(dim=-1)        # (N, T) True where real data

    # ── t0 = touch pose (index -1) → defines the t0 object frame (p0, q0) ──
    p0   = obj_stack[:, -1, :3]                         # (N, 3)
    q0   = obj_stack[:, -1, 3:]                         # (N, 4)
    q0c  = math_utils.quat_conjugate(q0)                # (N, 4)

    # Contact point in t0 object frame
    c0_obj = math_utils.quat_apply(q0c, cp_stack - p0)  # (N, 3)

    # Compute relative pose and displacement for ALL (contact × timestep) at once.
    # NaN (invalid) frames are zeroed before the batched transform so NaN can't poison the
    # math; obj_pose_obj is re-NaN'd at those frames afterwards, and invalid frames are
    # excluded from the displacement search below.
    q0c_e = q0c.unsqueeze(1).expand(-1, T, -1).reshape(N * T, 4)
    p0_e  = p0.unsqueeze(1).expand(-1, T, -1).reshape(N * T, 3)
    c0_e  = c0_obj.unsqueeze(1).expand(-1, T, -1).reshape(N * T, 3)

    obj_stack_clean = torch.where(valid_mask.unsqueeze(-1), obj_stack, torch.zeros_like(obj_stack))
    q_all = obj_stack_clean[:, :, 3:].reshape(N * T, 4)
    p_all = obj_stack_clean[:, :, :3].reshape(N * T, 3)

    q_rel_all = math_utils.quat_mul(q0c_e, q_all)
    p_rel_all = math_utils.quat_apply(q0c_e, p_all - p0_e)
    c_i_all   = math_utils.quat_apply(q_rel_all, c0_e) + p_rel_all

    disps = torch.norm(c_i_all - c0_e, dim=1).reshape(N, T)  # (N, T)

    above       = disps >= DISPLACEMENT_THRESHOLD_M         # (N, T)
    above[:, -1] = False                                    # exclude touch frame (disp=0 by def)
    above       &= valid_mask                               # never cross into any stray NaN
    arange      = torch.arange(T, device=device).unsqueeze(0).expand(N, -1)
    tidx        = (arange * above.long()).max(dim=1).values  # (N,) — 0 if no crossing

    tidx_g      = tidx.view(N, 1, 1).expand(-1, 1, 7)
    target_pose = obj_stack.gather(1, tidx_g).squeeze(1)    # (N, 7)

    p1 = target_pose[:, :3]
    q1 = target_pose[:, 3:]

    q_rel  = math_utils.quat_mul(q0c, q1)
    p_rel  = math_utils.quat_apply(q0c, p1 - p0)
    c1_obj = math_utils.quat_apply(q_rel, c0_obj) + p_rel   # (N, 3)

    # ── obj_pose_history → t0 object frame (in place, (T,7)) ─────────────────────
    # Reuse q_rel_all / p_rel_all computed above (rel pose of every frame w.r.t. t0):
    # the touch frame (index -1) becomes identity pose. quat = q0c*q_w, pos = q0c*(p_w - p0).
    obj_pose_obj = torch.cat(
        (p_rel_all.reshape(N, T, 3), q_rel_all.reshape(N, T, 4)), dim=-1
    )  # (N, T, 7)
    # Re-NaN any invalid frames the transform touched (episodes run long so normally none).
    obj_pose_obj = torch.where(valid_mask.unsqueeze(-1), obj_pose_obj, torch.full_like(obj_pose_obj, float("nan")))
    obj_pose_obj_np = obj_pose_obj.cpu().numpy()

    # ── robot root state AT THE TOUCH → t0 object frame (single frame, (13,)) ─────
    # The logger emits robot_root_state_at_touch = the root state at the instant of contact.
    has_root = [i for i, e in enumerate(entries) if e.get("robot_root_state_at_touch") is not None]
    root_obj_np = None
    if has_root:
        root_stack = torch.tensor(
            [np.asarray(entries[i]["robot_root_state_at_touch"], dtype=np.float32).reshape(-1)[:13]
             for i in has_root],
            dtype=torch.float32, device=device,
        )  # (K, 13)
        idx = torch.tensor(has_root, device=device, dtype=torch.long)
        p0_k, q0c_k = p0[idx], q0c[idx]

        base_pos_w  = root_stack[:, 0:3]
        base_quat_w = root_stack[:, 3:7]
        base_lin_w  = root_stack[:, 7:10]
        base_ang_w  = root_stack[:, 10:13]

        base_pos_obj  = math_utils.quat_apply(q0c_k, base_pos_w - p0_k)   # translation + rotation
        base_quat_obj = math_utils.quat_mul(q0c_k, base_quat_w)           # rotation
        base_lin_obj  = math_utils.quat_apply(q0c_k, base_lin_w)          # rotation only
        base_ang_obj  = math_utils.quat_apply(q0c_k, base_ang_w)          # rotation only

        root_obj = torch.cat((base_pos_obj, base_quat_obj, base_lin_obj, base_ang_obj), dim=-1)  # (K, 13)
        root_obj_np = root_obj.cpu().numpy()

    # ── NEW: object root velocity window → t0 object frame (in place) ────────────
    # Window is (T, 6) = lin_vel[3] + ang_vel[3]; both are free vectors, rotate each
    # frame by q0c only (no translation).  Same batched pattern as the force window.
    obj_vel_obj_np = None
    has_objvel = [i for i, e in enumerate(entries) if e.get("object_vel_w_history") is not None]
    if has_objvel:
        objvel_stack = torch.tensor(
            [np.asarray(entries[i]["object_vel_w_history"], dtype=np.float32).reshape(-1, 6)
             for i in has_objvel],
            dtype=torch.float32, device=device,
        )  # (K, T, 6)
        Kv, Tv, _ = objvel_stack.shape
        q0c_v = q0c[torch.tensor(has_objvel, device=device, dtype=torch.long)]
        q0c_v = q0c_v.unsqueeze(1).expand(-1, Tv, -1).reshape(Kv * Tv, 4)
        lin_flat = objvel_stack[..., 0:3].reshape(Kv * Tv, 3)
        ang_flat = objvel_stack[..., 3:6].reshape(Kv * Tv, 3)
        lin_obj = math_utils.quat_apply(q0c_v, lin_flat).reshape(Kv, Tv, 3)
        ang_obj = math_utils.quat_apply(q0c_v, ang_flat).reshape(Kv, Tv, 3)
        obj_vel_obj_np = torch.cat((lin_obj, ang_obj), dim=-1).cpu().numpy()  # (K, T, 6)

    # ── NEW: contact_force_w_history → t0 object frame (in place) ────────────────
    # Force is a free vector: rotate each frame by q0c (no translation).
    has_force = [i for i, e in enumerate(entries) if e.get("contact_force_w_history") is not None]
    force_obj_np = None
    if has_force:
        # Histories can be jagged only if history_length differs across runs in one log;
        # within a single run T is fixed, so stack directly.
        force_stack = torch.tensor(
            [np.asarray(entries[i]["contact_force_w_history"], dtype=np.float32).reshape(-1, 3)
             for i in has_force],
            dtype=torch.float32, device=device,
        )  # (K, Tf, 3)
        K, Tf, _ = force_stack.shape
        idx_f = torch.tensor(has_force, device=device, dtype=torch.long)
        q0c_f = q0c[idx_f].unsqueeze(1).expand(-1, Tf, -1).reshape(K * Tf, 4)
        force_flat = force_stack.reshape(K * Tf, 3)
        force_obj = math_utils.quat_apply(q0c_f, force_flat).reshape(K, Tf, 3)
        force_obj_np = force_obj.cpu().numpy()

    # ── NEW: robot_root_state_history window → t0 object frame (in place) ────────
    # Window is (2T, 13) = pos[3]+quat[4]+lin_vel[3]+ang_vel[3], WORLD frame — twice as long as
    # obj_pose_history's T (idx T-1 = touch, 0 = newest, T..-1 = run-up before the touch; see
    # module docstring). The transform below is applied per-frame using the touch pose (p0,
    # q0c), so it's agnostic to window length / which index holds the touch — every frame,
    # including the pre-touch run-up, ends up correctly expressed in the t0 object frame.
    # pos/quat get the same per-frame translation+rotation transform as the single at-touch
    # frame above; lin/ang vel are free vectors, rotated only. Joint pos/vel windows stay
    # untouched (joint space).
    has_robot_hist = [i for i, e in enumerate(entries) if e.get("robot_root_state_history") is not None]
    robot_hist_obj_np = None
    if has_robot_hist:
        robot_hist_stack = torch.tensor(
            [np.asarray(entries[i]["robot_root_state_history"], dtype=np.float32).reshape(-1, 13)
             for i in has_robot_hist],
            dtype=torch.float32, device=device,
        )  # (K, T, 13)
        Kr, Tr, _ = robot_hist_stack.shape
        idx_r = torch.tensor(has_robot_hist, device=device, dtype=torch.long)
        p0_r  = p0[idx_r].unsqueeze(1).expand(-1, Tr, -1).reshape(Kr * Tr, 3)
        q0c_r = q0c[idx_r].unsqueeze(1).expand(-1, Tr, -1).reshape(Kr * Tr, 4)

        rpos_flat  = robot_hist_stack[..., 0:3].reshape(Kr * Tr, 3)
        rquat_flat = robot_hist_stack[..., 3:7].reshape(Kr * Tr, 4)
        rlin_flat  = robot_hist_stack[..., 7:10].reshape(Kr * Tr, 3)
        rang_flat  = robot_hist_stack[..., 10:13].reshape(Kr * Tr, 3)

        rpos_obj  = math_utils.quat_apply(q0c_r, rpos_flat - p0_r).reshape(Kr, Tr, 3)
        rquat_obj = math_utils.quat_mul(q0c_r, rquat_flat).reshape(Kr, Tr, 4)
        rlin_obj  = math_utils.quat_apply(q0c_r, rlin_flat).reshape(Kr, Tr, 3)
        rang_obj  = math_utils.quat_apply(q0c_r, rang_flat).reshape(Kr, Tr, 3)

        robot_hist_obj_np = torch.cat(
            (rpos_obj, rquat_obj, rlin_obj, rang_obj), dim=-1
        ).cpu().numpy()  # (K, T, 13)

    # ── Single bulk CPU transfer for the displacement fields ──
    c0_np    = c0_obj.cpu().numpy()
    c1_np    = c1_obj.cpu().numpy()
    tidx_np  = tidx.cpu().numpy()
    q_rel_np = q_rel.cpu().numpy()
    p_rel_np = p_rel.cpu().numpy()

    for i, entry in enumerate(entries):
        entry["contact_pos_obj_t0"]     = c0_np[i]
        entry["contact_pos_obj_t1"]     = c1_np[i]
        entry["displacement_5cm_index"] = int(tidx_np[i])
        # obj_pose_history → t0 object frame (T,7); index -1 (touch) becomes identity pose.
        entry["obj_pose_history"]       = obj_pose_obj_np[i]
        entry["displacement_obj_frame0"] = {
            "translation":   p_rel_np[i],
            "rotation_quat": q_rel_np[i],
        }
        # Joint pos/vel at the touch are single frames (joint space) — left untouched.

    # Write back the t0-object-frame robot state (single touch frame) and the object-frame
    # force / object-velocity windows (full touch→aftermath).
    if root_obj_np is not None:
        for k, i in enumerate(has_root):
            entries[i]["robot_root_state_at_touch"] = root_obj_np[k]
    if force_obj_np is not None:
        for k, i in enumerate(has_force):
            entries[i]["contact_force_w_history"] = force_obj_np[k]
    if obj_vel_obj_np is not None:
        for k, i in enumerate(has_objvel):
            entries[i]["object_vel_w_history"] = obj_vel_obj_np[k]
    if robot_hist_obj_np is not None:
        for k, i in enumerate(has_robot_hist):
            entries[i]["robot_root_state_history"] = robot_hist_obj_np[k]
    # robot_joint_pos_history / robot_joint_vel_history are joint space — no frame, left as-is.

    return entries


def parse_contact_log(log_path, sim_steps=0, num_envs=0, displacement_threshold_m=DISPLACEMENT_THRESHOLD_M,
                       num_episodes=None):
    """Same as parse_log.parse_contact_log but uses this module's _process_batch_gpu so
    the new fields are transformed into the t0 object frame before pickling.

    :param num_episodes: total number of episodes run to produce this log (num_envs concurrent
        at start + every subsequent per-env respawn), if the caller tracked it -- see the
        random_joint_vel/ play_*.py scripts. None (the default, e.g. callers that don't track
        this) is written to metadata.csv as an empty field rather than a misleading 0.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    error = False

    with open(log_path, "r") as f:
        log = f.read()

    pattern = r"CONTACTLOG:\s*({.*?})"

    error_ts = _physx_error_timestamps_ms(log)
    if error_ts.size:
        print(f"[WARN] {error_ts.size} GPU narrow-phase corruption error(s) in this log -- "
              f"tagging contacts with physx_error_ms_delta (nearby = within {PHYSX_ERROR_WINDOW_MS}ms).")

    base_dir = str(args_cli.contact_data_root or cfg["contact_data_root"])
    print(f'Using base dir: {base_dir}  |  device: {device}')

    raw_entries = []
    n_legacy = 0
    n_flagged = 0
    for m in re.finditer(pattern, log, flags=re.DOTALL):
        try:
            data, is_legacy = _parse_contactlog_entry(m.group(1))
            n_legacy += is_legacy
            if data.get("USD_path") and data.get("robot_USD_path"):
                # ms distance from this contact's own log line to the nearest corruption error
                # (None if the run had none, or this entry's line carries no timestamp).
                delta = None
                if error_ts.size:
                    entry_ms = _line_ms_timestamp(log, m.start())
                    if entry_ms is not None:
                        idx = np.searchsorted(error_ts, entry_ms)
                        candidates = error_ts[max(idx - 1, 0):idx + 1]
                        if candidates.size:
                            delta = int(np.min(np.abs(candidates - entry_ms)))
                data["physx_error_ms_delta"] = delta
                if delta is not None and delta <= PHYSX_ERROR_WINDOW_MS:
                    n_flagged += 1
                raw_entries.append(data)
        except Exception as e:
            print(f"Failed to parse entry: {e}")
            error = True

    if error_ts.size:
        print(f"  -> {n_flagged}/{len(raw_entries)} raw entries within {PHYSX_ERROR_WINDOW_MS}ms of a corruption error.")

    legacy_note = f" ({n_legacy} legacy eval() entries)" if n_legacy else ""
    print(f"Parsed {len(raw_entries)} raw entries{legacy_note}. Processing on {device}...")

    parsed_contacts = []
    n_batches = (len(raw_entries) + _BATCH_SIZE - 1) // _BATCH_SIZE
    for b in tqdm(range(n_batches), desc=f"GPU batches ({Path(log_path).name})", unit="batch"):
        chunk = raw_entries[b * _BATCH_SIZE : (b + 1) * _BATCH_SIZE]
        chunk = _process_batch_gpu(chunk, device)
        parsed_contacts.extend(chunk)

    counter = len(parsed_contacts)
    print(f"Found {counter} contact entries. Sim steps: {sim_steps}, Envs: {num_envs}")

    final_data_dir = None
    if parsed_contacts and base_dir:
        first = parsed_contacts[0]
        obj_name = os.path.splitext(os.path.basename(first["USD_path"]))[0]
        rob_name = os.path.splitext(os.path.basename(first["robot_USD_path"]))[0]
        final_data_dir = os.path.join(base_dir, obj_name, rob_name)
        os.makedirs(final_data_dir, exist_ok=True)
        for entry in parsed_contacts:
            entry["data_dir"] = final_data_dir

    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    pkl_filename = f"{timestamp}_{counter}_contacts.pkl"

    if final_data_dir:
        with open(os.path.join(final_data_dir, pkl_filename), "wb") as f:
            pickle.dump(parsed_contacts, f)

        n_below, n_in, n_above = _drift_window_counts(parsed_contacts)
        n_physx_error_nearby = sum(
            1 for e in parsed_contacts
            if e.get("physx_error_ms_delta") is not None and e["physx_error_ms_delta"] <= PHYSX_ERROR_WINDOW_MS
        )

        # A run only ever drives the robot one way, so every entry in this pkl carries the
        # same ContactLogger(gather_mode=...) tag (see contact_logging.py). Runs predating this
        # field (and the rl_games IK/policy scripts, which never pass gather_mode) log None --
        # normalize that to the explicit "policy" label so contact_loop.py's per-mode counting
        # (--random_joints) can tell old/IK-policy rows apart from "random_joint_vel" rows.
        gather_mode = first.get("gather_mode") or "policy"

        csv_path = os.path.join(final_data_dir, "metadata.csv")
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, mode="a", newline="") as csv_file:
            # num_episodes/num_physx_error_nearby appended at the END (like gather_mode before
            # them) so rows appended to a metadata.csv whose on-disk header predates these fields
            # stay column-aligned with it -- only rows written by this call get the extra values.
            fieldnames = ["timestamp", "pkl_file", "sim_steps", "num_envs", "contact_count",
                          "num_below_1cm", "num_in_window", "num_above_100cm", "gather_mode",
                          "num_episodes", "num_physx_error_nearby"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": timestamp,
                "pkl_file": pkl_filename,
                "sim_steps": sim_steps,
                "num_envs": num_envs,
                "num_episodes": num_episodes if num_episodes is not None else "",
                "contact_count": counter,
                "num_below_1cm": n_below,
                "num_in_window": n_in,
                "num_above_100cm": n_above,
                "num_physx_error_nearby": n_physx_error_nearby,
                "gather_mode": gather_mode,
            })

    return parsed_contacts, error


def process_run_log(log_filepath, sim_steps, num_envs, num_episodes=None):
    try:
        contact_data, error = parse_contact_log(log_filepath, sim_steps, num_envs, num_episodes=num_episodes)
        if contact_data:
            Path(log_filepath).unlink(missing_ok=True)
        return True if contact_data else False
    except Exception as e:
        print(f"Error occurred while processing run log: {e}")
        return False


_PENDING_LOG_SUBDIR = "pending_contact_logs"

# Where Kit writes its logs when nothing overrides /log/file. Only used as a fallback by
# resolve_kit_log_file() below.
DEFAULT_KIT_LOG_DIR = str(cfg["kit_log_dir"])


def resolve_kit_log_file(log_dir=DEFAULT_KIT_LOG_DIR, pre_existing=None):
    """Path of the Kit log THIS process is writing.

    Asks carb for the resolved ``/log/file`` setting first. That is the authoritative answer:
    it is this process's own log, whatever directory it lives in, so it stays correct when two
    Isaac Sim runs are in flight at once -- which the old "newest file in the shared log dir"
    scrape could not do (see pipeline/contact_loop.py --num_workers: each worker is launched with
    ``--kit_args=--/log/file=<private path>`` so the logs do not even share a directory).

    Falls back to the legacy scrape of `log_dir` (newest regular file, skipping any name in
    `pre_existing`) only if carb is unavailable (e.g. a process that never started the app).
    If carb names a file that isn't on disk, this RAISES instead of scraping: Kit names its log
    by start second, so two runs launched in the same second share one log file, and whichever
    finishes first stages (moves) it away. The scrape would then pick the newest log in the dir --
    on 2026-09-22 that was a third, still-running job's live log, which got moved out from under it.
    """
    try:
        import carb

        path = carb.settings.get_settings().get("/log/file")
    except Exception as e:  # carb missing, app not started, setting unresolved
        print(f"[WARN] Could not read /log/file from carb ({e}); falling back to log-dir scrape.")
        path = None
    if path:
        if os.path.isfile(path):
            return path
        raise FileNotFoundError(
            f"This process's Kit log {path} is not on disk (not created yet, or already staged by "
            f"another run that started in the same second and shared it). Not falling back to the "
            f"newest file in {log_dir}: that could be another running job's log.")

    entries = [os.path.join(log_dir, name) for name in os.listdir(log_dir)]
    if pre_existing is not None:
        entries = [p for p in entries if os.path.basename(p) not in pre_existing]
    files = [p for p in entries if os.path.isfile(p)]
    if not files:
        raise FileNotFoundError(f"No candidate Kit log files in {log_dir}")
    newest = max(files, key=os.path.getmtime)
    if len(files) > 1:
        print(f"[WARNING] {len(files)} candidate log files in {log_dir}; another Isaac Sim "
              f"process may be running. Using the newest: {newest}")
    return newest


class PhysxCorruptionWatch:
    """Live, in-loop version of the GPU narrow-phase corruption check parse_log.py otherwise
    only runs after the fact (see _PHYSX_CORRUPTION_RE / PHYSX_ERROR_WINDOW_MS above).

    A play_*.py script's main loop calls `.ok()` once per env.step; it tails this process's own
    Kit log (resolved lazily via resolve_kit_log_file, since the file may not exist yet in the
    first instants after AppLauncher starts) for a "Scene state is corrupted" / "fail to launch
    kernel" line. PhysX is known to keep re-emitting stale/garbage buffer contents on the steps
    after one of these rather than a clean empty result, so every contact gathered past that
    point is suspect and gets discarded by parse_log.py's own PHYSX_ERROR_WINDOW_MS filtering
    anyway -- there is nothing to gain by continuing to simulate. Once tripped this returns
    False forever, so `while ... and corruption_watch.ok():` stops the run on the very next
    iteration instead of running it out to its full contact/step target.

    Reads are cheap (a persistent handle, advanced incrementally -- never re-reads what it has
    already seen) next to a simulation step, so calling this every iteration is fine.
    """

    def __init__(self, log_dir=DEFAULT_KIT_LOG_DIR):
        self._log_dir = log_dir
        self._path = None
        self._fh = None
        self.tripped = False

    def ok(self) -> bool:
        if self.tripped:
            return False
        if self._fh is None:
            if self._path is None:
                try:
                    self._path = resolve_kit_log_file(self._log_dir)
                except Exception:
                    return True  # log not resolvable yet -- too early to check
            try:
                self._fh = open(self._path, "r", errors="replace")
            except OSError:
                return True
        chunk = self._fh.read()
        if _PHYSX_CORRUPTION_RE.search(chunk):
            self.tripped = True
            try:
                self._fh.close()
            except OSError:
                pass
            return False
        return True


def stage_log_for_background_parse(log_file_path, sim_steps, num_envs, num_episodes=None):
    """Hand a finished Kit log off to be parsed in the background instead of parsing it here.

    Moves the log out of the shared Kit log directory into a `pending_contact_logs/`
    subdirectory *synchronously* (a same-filesystem rename, effectively free) so the next
    Isaac Sim run's "grab the newest file in the log dir" scrape can never race this one --
    the move happens before this process has a chance to yield, and the subdirectory itself
    is invisible to `os.listdir(log_dir)` + `os.path.isfile` scrapes. Then prints a single
    marker line carrying the staged path (and metadata.csv fields) as JSON so an orchestrator
    like pipeline/contact_loop.py can pick it up from this process's stdout, spawn a detached
    background_parse subprocess against it, and immediately move on to the next simulation run
    rather than waiting on parse_contact_log()'s regex/eval/quaternion-math work here.

    Does NOT parse or delete anything itself -- that's process_run_log()'s job, run out-of-
    process via `--mode background_parse`.
    """
    log_file_path = str(log_file_path)
    pending_dir = os.path.join(os.path.dirname(log_file_path), _PENDING_LOG_SUBDIR)
    os.makedirs(pending_dir, exist_ok=True)
    # pid-tagged so two concurrent runs can never stage onto the same name (their Kit logs are
    # named by start timestamp, which collides if both launch within the same second).
    stem, ext = os.path.splitext(os.path.basename(log_file_path))
    staged_path = os.path.join(pending_dir, f"{stem}_pid{os.getpid()}{ext}")
    shutil.move(log_file_path, staged_path)

    payload = {"log_file": staged_path, "sim_steps": sim_steps, "num_envs": num_envs}
    if num_episodes is not None:
        payload["num_episodes"] = num_episodes
    print("CONTACTLOG_FILE_READY " + json.dumps(payload), flush=True)
    return staged_path


def inspect_new_fields(log_path: str, n_show: int = 3):
    """Parse without writing/deleting and print the new t0-object-frame fields for a few
    contacts so you can eyeball the transform. Does NOT write pkls or touch the log."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(log_path, "r") as f:
        log = f.read()
    matches = re.findall(r"CONTACTLOG:\s*({.*?})", log, flags=re.DOTALL)
    raw = []
    for m in matches:
        try:
            data, _is_legacy = _parse_contactlog_entry(m)
            raw.append(data)
        except Exception:
            pass
    print(f"Parsed {len(raw)} entries from {log_path}")

    with_root  = sum(1 for e in raw if e.get("robot_root_state_at_touch") is not None)
    with_jpos  = sum(1 for e in raw if e.get("robot_joint_pos_at_touch") is not None)
    with_jvel  = sum(1 for e in raw if e.get("robot_joint_vel_at_touch") is not None)
    with_force = sum(1 for e in raw if e.get("contact_force_w_history") is not None)
    with_ovel  = sum(1 for e in raw if e.get("object_vel_w_history") is not None)
    with_rhist = sum(1 for e in raw if e.get("robot_root_state_history") is not None)
    with_jphist = sum(1 for e in raw if e.get("robot_joint_pos_history") is not None)
    with_jvhist = sum(1 for e in raw if e.get("robot_joint_vel_history") is not None)
    print(f"  robot_root_state_at_touch present: {with_root}/{len(raw)}")
    print(f"  robot_joint_pos_at_touch  present: {with_jpos}/{len(raw)}")
    print(f"  robot_joint_vel_at_touch  present: {with_jvel}/{len(raw)}")
    print(f"  contact_force_w_history   present: {with_force}/{len(raw)}")
    print(f"  object_vel_w_history      present: {with_ovel}/{len(raw)}")
    print(f"  robot_root_state_history  present: {with_rhist}/{len(raw)}")
    print(f"  robot_joint_pos_history   present: {with_jphist}/{len(raw)}")
    print(f"  robot_joint_vel_history   present: {with_jvhist}/{len(raw)}")

    sample = raw[:n_show]
    transformed = _process_batch_gpu([dict(e) for e in sample], device)  # copies so raw stays world-frame
    for i, (w, o) in enumerate(zip(sample, transformed)):
        print(f"\n─── contact {i}  (sensor={w.get('sensor_name')}) ───")
        rw = w.get("robot_root_state_at_touch")
        ro = o.get("robot_root_state_at_touch")
        if rw is not None:
            rw = np.asarray(rw).reshape(-1)[:13]
            ro = np.asarray(ro).reshape(-1)[:13]
            print(f"  [at touch] root pos   world {np.round(rw[0:3], 3)}  ->  obj_t0 {np.round(ro[0:3], 3)}")
            print(f"  [at touch] root quat  world {np.round(rw[3:7], 3)}  ->  obj_t0 {np.round(ro[3:7], 3)}")
            print(f"  [at touch] base linvel world {np.round(rw[7:10], 3)}  ->  obj_t0 {np.round(ro[7:10], 3)}")
            print(f"  [at touch] base angvel world {np.round(rw[10:13], 3)}  ->  obj_t0 {np.round(ro[10:13], 3)}")
        fw = w.get("contact_force_w_history")
        fo = o.get("contact_force_w_history")
        if fw is not None:
            fw = np.asarray(fw).reshape(-1, 3)
            fo = np.asarray(fo).reshape(-1, 3)
            print(f"  force shape {fw.shape}  |  |F| at touch(idx -1) world {np.linalg.norm(fw[-1]):.3f} "
                  f"obj {np.linalg.norm(fo[-1]):.3f}  (norms should match)")
            print(f"  force touch world {np.round(fw[-1], 3)}  ->  obj_t0 {np.round(fo[-1], 3)}")
        ovw = w.get("object_vel_w_history")
        if ovw is not None:
            ovw = np.asarray(ovw).reshape(-1, 6)
            ovo = np.asarray(o.get("object_vel_w_history")).reshape(-1, 6)
            print(f"  obj vel shape {ovw.shape} (T,6)=lin+ang; idx -1=touch(t0), 0=newest")
            print(f"  obj linvel touch world {np.round(ovw[-1, 0:3], 3)}  ->  obj_t0 {np.round(ovo[-1, 0:3], 3)}")
            print(f"  obj angvel touch world {np.round(ovw[-1, 3:6], 3)}  ->  obj_t0 {np.round(ovo[-1, 3:6], 3)}")
        jp = o.get("robot_joint_pos_at_touch")
        jv = o.get("robot_joint_vel_at_touch")
        if jp is not None:
            print(f"  joint_pos len {np.asarray(jp).reshape(-1).shape[0]} (joint space, untouched)")
        if jv is not None:
            print(f"  joint_vel len {np.asarray(jv).reshape(-1).shape[0]} (joint space, untouched)")
        rhw = w.get("robot_root_state_history")
        rho = o.get("robot_root_state_history")
        if rhw is not None:
            rhw = np.asarray(rhw).reshape(-1, 13)
            rho = np.asarray(rho).reshape(-1, 13)
            print(f"  robot root hist shape {rhw.shape} (T,13); idx -1=touch(t0), 0=newest")
            print(f"  root pos touch(idx -1) world {np.round(rhw[-1, 0:3], 3)}  ->  obj_t0 {np.round(rho[-1, 0:3], 3)}")
            print(f"  root pos newest(idx 0)  world {np.round(rhw[0, 0:3], 3)}  ->  obj_t0 {np.round(rho[0, 0:3], 3)}")
        jph = w.get("robot_joint_pos_history")
        jvh = w.get("robot_joint_vel_history")
        if jph is not None:
            print(f"  joint_pos hist shape {np.asarray(jph).shape} (T,J) (joint space, untouched)")
        if jvh is not None:
            print(f"  joint_vel hist shape {np.asarray(jvh).shape} (T,J) (joint space, untouched)")


if __name__ == "__main__":
    if args_cli.mode == "background_parse":
        # Launched by pipeline/contact_loop.py's spawn_background_parse() as a detached
        # subprocess -- see stage_log_for_background_parse() above. Runs alone (no simulation
        # in this process), so it's fine for this to take as long as it needs.
        if not args_cli.log_file:
            print("[ERROR] --mode background_parse requires --log_file")
            sys.exit(1)
        ok = process_run_log(args_cli.log_file, args_cli.sim_steps, args_cli.num_envs, num_episodes=args_cli.num_episodes)
        print(f"[background_parse] {'succeeded' if ok else 'failed'} for {args_cli.log_file}")
        sys.exit(0 if ok else 1)

    if args_cli.mode == "manual_logparse":
        log_base = str(cfg["kit_log_dir"])
        logs_to_process = [
            "kit_20260831_142441.log",
            "kit_20260831_142441.log",
        ]
        for log_name in logs_to_process:
            log_file_path = os.path.join(log_base, log_name)
            success = process_run_log(log_file_path, sim_steps=0, num_envs=0)
            print(f"Log processing {'succeeded' if success else 'failed'} for {log_file_path}")
            Path(log_file_path).unlink(missing_ok=True)

    if args_cli.mode == "inspect":
        inspect_new_fields(logfile_for_testing)
