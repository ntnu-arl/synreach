import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import subprocess
import os
import sys
import numpy as np
import json
import csv
import shutil
import signal
import threading
import time
import pty
import re
import select
from collections import Counter, deque
from datetime import datetime

INACTIVITY_TIMEOUT = 200  # seconds; overridden by --inactivity_timeout

# ── parallel execution (--num_workers) ──────────────────────────────────────
# Kit's default log directory. With more than one worker each run is given its OWN log file
# inside a private subdirectory of this (via --kit_args=--/log/file=...), because the play_*.py
# scripts used to identify "their" log by taking the newest file here -- two concurrent runs
# would then steal each other's contacts. The scripts now ask Kit directly (carb /log/file, see
# mdp.resolve_kit_log_file), and the private path keeps even the fallback scrape unambiguous.
KIT_LOG_ROOT = str(cfg["kit_log_dir"])

# Multi-worker console output: two Isaac Sim runs writing to one terminal is unreadable, so each
# worker's stream is tee'd in full to a file and only sampled on screen -- every line matching
# _IMPORTANT_LINE_RE, plus one progress line per PROGRESS_ECHO_INTERVAL seconds.
PROGRESS_ECHO_INTERVAL = 20.0
_IMPORTANT_LINE_RE = re.compile(
    r"ERROR|Error|Traceback|Exception|WARNING|\[SUCCESS\]|\[INFO\] Using log file|"
    r"Reached contact threshold|CONTACTLOG_FILE_READY|Simulation App"
)

# spawn_background_generate's CPU budget: caps BLAS/OMP/FAISS/torch thread pools inside that
# subprocess (generate_dataset.py reads GEN_CPU_THREADS before importing any of them -- see its
# own top-of-file comment) and lowers its scheduling priority, so a probe running alongside the
# next Isaac Sim task never starves it for CPU.
GEN_BG_CPU_THREADS = 16
GEN_BG_NICE        = 10

# Same idea for the background parses. They used to be at most one per worker, but the parse
# queue can now keep MAX_CONCURRENT_PARSES of them busy at once, and each runs torch on the CPU -- unbounded, that is every core several times over.
PARSE_BG_CPU_THREADS = 8
PARSE_BG_NICE        = 10

# Marker a play_*.py script prints (via mdp.stage_log_for_background_parse) once it has moved
# its finished Kit log out of the shared log dir and is ready to hand it off for parsing.
LOG_READY_MARKER = "CONTACTLOG_FILE_READY "

# Runs background_parse standalone (no simulation in that process) -- see the "background_parse"
# mode added to parse_log.py. Every robot's play_*.py script logs through ContactSampler's mdp,
# so one parser script covers all of them.
PARSE_LOG_SCRIPT = str(cfg["parse_log_script"])

# Lives right next to this script. Invoked with --object_name to probe-generate ONE usd's
# dataset object as soon as its contacts finish parsing (see queue_generate_probe below),
# instead of leaving all dataset generation for one big pass after every object is gathered.
GENERATE_DATASET_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generate_dataset.py")

# ── run-private log directory ───────────────────────────────────────────────
# Every Kit log this invocation causes to be written lives under one directory named after
# THIS process, so that (a) two contact_loop.py instances never share -- or clean up -- each
# other's logs, and (b) the parent knows the exact path of every run's log. (b) is what lets
# it parse the log of a run that was interrupted before it could stage one itself (see
# recover_unstaged_log) and sweep the directory again on the way out (see cleanup_run_logs).
RUN_LOG_DIR = os.path.join(KIT_LOG_ROOT, f"contact_loop_pid{os.getpid()}")

# Mirrors parse_log._PENDING_LOG_SUBDIR: the subdirectory a finished log is moved into before
# it is handed to a background parse.
PENDING_LOG_SUBDIR = "pending_contact_logs"

# Cap on simultaneous background_parse subprocesses. Each reads a several-hundred-MB log and
# does torch work over it, so a burst of finished runs must not fire dozens at once.
MAX_CONCURRENT_PARSES = 3


def _parse_log_ready_line(line_bytes):
    """Decode one raw PTY line and pull out the CONTACTLOG_FILE_READY JSON payload, if present."""
    text = line_bytes.decode("utf-8", errors="replace")
    idx = text.find(LOG_READY_MARKER)
    if idx == -1:
        return None
    try:
        return json.loads(text[idx + len(LOG_READY_MARKER):].strip())
    except json.JSONDecodeError:
        return None


def spawn_background_parse(log_ready_info):
    """Launch parse_log.py --mode background_parse as a detached subprocess for a log a
    play_*.py script just staged, and return immediately without waiting on it.

    This is the whole point of the decoupling: the caller can go straight on to launching the
    next simulation run while this parses (regex/eval + per-contact quaternion math + pickle/csv
    writes) in parallel on the CPU. CUDA is hidden from this subprocess so it never competes
    with the next run's Isaac Sim process for GPU memory/compute, and it is thread-capped and
    niced so several of them at once cannot starve that run for CPU either.
    """
    cmd = [
        "nice", "-n", str(PARSE_BG_NICE),
        sys.executable, PARSE_LOG_SCRIPT,
        "--mode", "background_parse",
        "--log_file", log_ready_info["log_file"],
        "--sim_steps", str(log_ready_info.get("sim_steps", 0)),
        "--num_envs", str(log_ready_info.get("num_envs", 0)),
    ]
    if log_ready_info.get("num_episodes") is not None:
        cmd += ["--num_episodes", str(log_ready_info["num_episodes"])]

    parse_env = os.environ.copy()
    parse_env["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        parse_env[var] = str(PARSE_BG_CPU_THREADS)

    return subprocess.Popen(
        cmd, env=parse_env, start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
    )


def spawn_background_generate(usd_name):
    """Launch generate_dataset.py restricted to one USD (--object_name) as a detached, CPU-only
    subprocess, right after that USD's contacts finish parsing.

    CUDA is hidden here for the same reason as spawn_background_parse: this must never compete
    with the next Isaac Sim run for GPU. generate_dataset.py's own "every robot >= THRESHOLD"
    gate makes this a safe no-op if usd_name isn't fully gathered yet (e.g. some other robot on
    it is still being sampled) -- the caller is expected to fire this speculatively, once per
    finished parse, without checking readiness itself.

    Also capped/niced (GEN_CPU_THREADS + `nice -n`) so it stays a background citizen: it's
    running alongside the next Isaac Sim task and must not starve it for CPU either.
    """
    cmd = [
        "nice", "-n", str(GEN_BG_NICE),
        sys.executable, GENERATE_DATASET_SCRIPT,
        "--object_name", usd_name,
        "--robot", "all",
        "--skip_existing",
        # generate_dataset.py's old --no_merge_sensors flag is gone, replaced by --merge; the
        # old name made argparse reject the command, so EVERY incremental probe exited 2
        # without generating anything. 'urdf' merges only the sensors whose links were rigidly
        # folded together when the URDF was pruned (affects ridgeback_franka only), so no body
        # part the pruned kinematics can still distinguish is lost.
        "--merge", "urdf",
    ]
    gen_env = os.environ.copy()
    gen_env["CUDA_VISIBLE_DEVICES"] = ""
    gen_env["GEN_CPU_THREADS"] = str(GEN_BG_CPU_THREADS)

    return subprocess.Popen(
        cmd, env=gen_env, start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
    )


def _log_has_contacts(path, chunk_size=1 << 20):
    """True if `path` holds at least one CONTACTLOG entry.

    Much cheaper than finding out by running a parse (which reads the whole file and regexes
    it), and it is the test that decides a log's fate everywhere below: a Kit log without a
    single CONTACTLOG line holds nothing this pipeline could ever recover and is safe to
    delete, while one that has them is never deleted unless a parse actually consumed it.
    """
    needle = b"CONTACTLOG:"
    tail = b""
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    return False
                if needle in tail + chunk:
                    return True
                tail = chunk[-len(needle):]
    except OSError:
        return False


def _remove_file(path):
    """Delete `path`, returning the bytes reclaimed (0 if it is kept, missing, or --keep_logs)."""
    if not path or args_cli.keep_logs or not os.path.isfile(path):
        return 0
    try:
        size = os.path.getsize(path)
        os.unlink(path)
        return size
    except OSError as e:
        with print_lock:
            print(f"[WARNING] Could not remove {path}: {e}", flush=True)
        return 0


def stage_log_locally(log_file_path):
    """Move a finished Kit log into its `pending_contact_logs/` subdirectory, exactly as
    mdp.stage_log_for_background_parse does from inside a play script.

    Used for the logs of runs whose play script never got to stage them itself -- interrupted,
    timed out, or crashed. Re-implemented here rather than imported because importing that mdp
    package drags in all of Isaac Lab.
    """
    pending_dir = os.path.join(os.path.dirname(log_file_path), PENDING_LOG_SUBDIR)
    os.makedirs(pending_dir, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(log_file_path))
    staged_path = os.path.join(pending_dir, f"{stem}_pid{os.getpid()}{ext}")
    shutil.move(log_file_path, staged_path)
    return staged_path


def recover_unstaged_log(kit_log_path, num_envs):
    """Salvage the Kit log of a run that ended without printing CONTACTLOG_FILE_READY.

    A run killed by Ctrl+C -- or by the inactivity timeout, or by a crash -- never reaches
    mdp.stage_log_for_background_parse, so nothing hands its log to a parser; yet every contact
    it gathered before dying is already written in that log. Since every run is launched with
    an explicit --/log/file, the parent knows precisely which file that is and can stage it on
    the dead script's behalf instead of writing the work off.

    Returns a log_ready_info payload (the same shape the marker line carries), or None if there
    is nothing to parse -- in which case the useless log is deleted on the spot.

    sim_steps/num_episodes are unknown here (the script died before reporting them) and only
    ever reach metadata.csv as informational columns; everything the dataset is keyed on --
    object, robot, gather_mode -- is read back out of the log itself.
    """
    if not kit_log_path or not os.path.isfile(kit_log_path):
        return None
    if not _log_has_contacts(kit_log_path):
        _remove_file(kit_log_path)
        return None
    return {"log_file": stage_log_locally(kit_log_path), "sim_steps": 0, "num_envs": num_envs}


def run_with_inactivity_timeout(cmd, env_extra=None, prefix=None, tee_path=None, stop_event=None):
    """Run cmd inside a PTY so tqdm renders correctly, killing if silent for INACTIVITY_TIMEOUT
    seconds.

    env_extra   extra environment variables for the child (per-worker CUDA_VISIBLE_DEVICES).
    prefix      when set (multi-worker mode), the child's output is NOT streamed verbatim:
                it is labelled with this prefix and sampled (see PROGRESS_ECHO_INTERVAL), so
                two simultaneous runs stay readable on one terminal.
    tee_path    when set, every byte the child writes is also appended here verbatim -- the
                full, unsampled console log of the run.
    stop_event  checked while waiting; set it to kill the child early (Ctrl+C).

    Returns (success, log_ready_info): log_ready_info is the JSON payload parsed from the
    child's CONTACTLOG_FILE_READY marker line (path to the log it staged for background
    parsing, plus sim_steps/num_envs/num_episodes for metadata.csv), or None if the child never
    printed one -- e.g. it errored before finding a log, or gathered zero contacts.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)

    tee = open(tee_path, "wb") if tee_path else None

    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        cmd, stdout=slave_fd, stderr=slave_fd, stdin=slave_fd,
        env=env, close_fds=True,
    )
    os.close(slave_fd)

    last_output_time = [time.monotonic()]
    silence_deadline = [time.monotonic() + INACTIVITY_TIMEOUT]
    last_echo_time = [0.0]
    timed_out = [False]
    line_buf = b""
    log_ready_info = None

    def handle_chunk(data):
        """Tee, echo (verbatim or sampled), and scan for the CONTACTLOG_FILE_READY marker."""
        nonlocal line_buf, log_ready_info
        if tee is not None:
            tee.write(data)
        if prefix is None:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        line_buf += data
        # Split on \r as well as \n so a tqdm bar (which only ever emits \r) still surfaces
        # instead of sitting in the buffer until the run ends.
        parts = re.split(rb"[\r\n]", line_buf)
        line_buf = parts.pop()
        for raw in parts:
            info = _parse_log_ready_line(raw)
            if info is not None:
                log_ready_info = info
            if prefix is None:
                continue
            text = raw.decode("utf-8", errors="replace").rstrip()
            if not text:
                continue
            important = _IMPORTANT_LINE_RE.search(text) is not None
            now = time.monotonic()
            if important or now - last_echo_time[0] >= PROGRESS_ECHO_INTERVAL:
                last_echo_time[0] = now
                with print_lock:
                    print(f"{prefix} {text}", flush=True)

    while proc.poll() is None:
        if stop_event is not None and stop_event.is_set():
            proc.kill()
            break
        ready, _, _ = select.select([master_fd], [], [], 5.0)
        if ready:
            try:
                data = os.read(master_fd, 4096)
                if data:
                    last_output_time[0] = time.monotonic()
                    silence_deadline[0] = last_output_time[0] + INACTIVITY_TIMEOUT
                    handle_chunk(data)
            except OSError:
                break
        elif time.monotonic() > silence_deadline[0]:
            silent_for = time.monotonic() - last_output_time[0]
            timed_out[0] = True
            proc.kill()
            with print_lock:
                print(f"\n{prefix or ''}[TIMEOUT] No output for {silent_for:.0f}s "
                      f"\u2014 process killed.", flush=True)
            break

    # Catch a marker that landed in the last chunk without a trailing newline.
    info = _parse_log_ready_line(line_buf)
    if info is not None:
        log_ready_info = info

    try:
        os.close(master_fd)
    except OSError:
        pass
    if tee is not None:
        tee.close()
    proc.wait()
    success = not timed_out[0] and proc.returncode == 0
    return success, log_ready_info


def available_gpu_ids():
    """GPU indices this process may hand out to workers, honouring an inherited
    CUDA_VISIBLE_DEVICES. Falls back to [0] if nvidia-smi is unavailable."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if ids:
            return ids
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        n = len([ln for ln in out.splitlines() if ln.startswith("GPU ")])
        if n:
            return [str(i) for i in range(n)]
    except Exception:
        pass
    return ["0"]


# Guards stdout so two workers' status lines never interleave mid-line.
print_lock = threading.Lock()


from objects.obj_database import ObjectDatabase
from usd_mesh import usd_to_open3d

# 1. Setup CLI
parser = argparse.ArgumentParser(description="Batch process multiple objects through Isaac Lab play script.")
parser.add_argument("--contacts_to_generate", type=int, default=100000, help="Number of contact points to generate for each object.")
parser.add_argument("--headless", action="store_true", help="Run without UI.")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments per run.")
parser.add_argument("--task", type=str, default="Isaac-AnymalC-ContactSampler-Play-v0", help="Task name.")
parser.add_argument("--object_class", type=str, default="all", help="Object class to process.")
parser.add_argument("--usd_filepath", type=str, default=None, help="(Optional) Path to a single USD file to process instead of the dataset filtering.")
parser.add_argument("--dataset", type=str, default=None, help="Dataset name to filter objects.")
parser.add_argument("--robot_name", type=str, default="all", help="Robot name (Anymal_C, ridgeback_franka, h1, jackal_basic, or 'all').")
parser.add_argument("--check_loader", action="store_true", help="Run the data loader check instead of the full loop.")
parser.add_argument("--summary_csv", type=str, default=None, metavar="PATH", help="Also write the per-pair summary (one row per object/robot pair: existing, target, needed, status) to this CSV, so the full picture can be sliced outside the console listing -- which is truncated for big sweeps. Written whether or not --check_loader is passed.")
parser.add_argument("--up_to_contacts", type=int, default=None, help="Limit per robot-object pair.")
parser.add_argument("--locomotion", action="store_true", help="For anymal_c and h1 only, drive the robot with its pre-trained LOCOMOTION policy (scripts/locomotion/play_*.py): the robot spawns facing the object a short walk away -- the random_joint_vel spawn envelope pushed out by --extra_spawn_distance (1m by default, see those scripts) -- and walks into it. Contacts land in their own 'locomotion' gather_mode pool, so --up_to_contacts/--match_gather_mode cap that pool alone. Mutually exclusive with --random_joints; other robots have no locomotion script and are skipped.")
parser.add_argument("--match_gather_mode", type=str, default=None, metavar="MODE", help="Instead of a fixed --contacts_to_generate/--up_to_contacts target, give each object/robot pair a target equal to how many contacts it ALREADY has in MODE (e.g. --match_gather_mode random_joint_vel while running --locomotion, to gather an equal-sized locomotion pool per object). Pairs with no contacts in MODE get no target and are skipped, so this also restricts the run to whatever is already present under contact_data_root. Rounded by --match_round.")
parser.add_argument("--match_round", type=int, default=1000, help="Rounding (contacts) applied to --match_gather_mode's matched target, so a pool of e.g. 50,214 asks for a round 50,000 back. 0 disables rounding.")
parser.add_argument("--num_workers", type=int, default=1, help="Run this many simulation runs CONCURRENTLY, one worker per GPU by default (see --gpus). Each worker pulls the next task off the shared queue, gets its own CUDA_VISIBLE_DEVICES and its own private Kit log file, so two runs can no longer steal each other's contact logs. With >1 worker the console shows sampled, worker-prefixed output; each run's full output is tee'd to a file under the worker's log dir (path printed when the task starts). Background parsing and dataset-generation probes stay in this one parent process, so metadata.csv/stats.csv are still written serially.")
parser.add_argument("--gpus", type=str, default=None, metavar="IDS", help="Comma-separated GPU indices for workers to use, e.g. --gpus 0,1 (default: every GPU nvidia-smi reports, or whatever CUDA_VISIBLE_DEVICES already restricts this process to). Worker w runs on gpus[w %% len(gpus)], so --num_workers larger than the GPU count deliberately shares GPUs -- watch VRAM.")
parser.add_argument("--random_joints", action="store_true", help="Where supported (h1, anymal_c, jackal_basic), drive the robot with its scripts/random_joint_vel/play_*.py variant (independent/random-velocity actuation, no IK/walking policy or pursuit controller) instead of the default rl_games/goal-directed script. Existing/needed contact counts are tracked separately per gather mode (via metadata.csv's 'gather_mode' column, tagged 'random_joint_vel' vs 'policy'), so --up_to_contacts caps the mode you're actually running, not the combined total.")
parser.add_argument("--keep_logs", action="store_true", help="Keep everything this run writes under the Kit log directory: the per-run console tees and every Kit log, including ones whose contacts were parsed successfully or that hold no contacts at all. Off by default -- the run cleans up after itself (see cleanup_run_logs). Note that a Kit log still holding UNPARSED contacts is never deleted either way.")
parser.add_argument("--inactivity_timeout", type=int, default=INACTIVITY_TIMEOUT, help="Seconds of silence after which a simulation run is killed. A silent run that is still burning CPU is NOT killed at that point -- it gets another window, up to MAX_SILENT_WINDOWS of them (see CPU_PROGRESS_MIN_S) -- so this only ends runs that are both quiet and idle. Raise it if you see runs die during the silent stretch after 'Starting the simulation'.")
parser.add_argument("--min_free_ram_gb", type=float, default=10.0, help="Hold background jobs (log parses and dataset-generation probes) whenever less than this much RAM is available and a simulation is running. A parse reads a several-hundred-MB log and a generate probe is several GB of torch, while one Isaac Sim run at --num_envs 16000 is ~25GB: unthrottled they push the box into swap, the simulation stops making progress, and it dies to the inactivity timeout or the OOM killer. Held jobs simply stay queued -- nothing is lost -- and run once memory frees up or the last simulation finishes. 0 disables the gate.")
args_cli = parser.parse_args()
# run_with_inactivity_timeout reads this global at call time, so the flag simply replaces it.
INACTIVITY_TIMEOUT = args_cli.inactivity_timeout

# Canonical (lowercase) robot names -- these double as the per-robot folder name under
# contact_data_root, so --robot_name must match exactly (case-sensitive). A mismatched case
# like "Anymal_C" silently fails: find_contact_count_for_robot() builds a path against a
# folder that never exists (Linux paths are case-sensitive), reads existing=0 forever, and
# re-gathers the full --contacts_to_generate/--up_to_contacts amount on every run.
_VALID_ROBOTS = ("anymal_c", "ridgeback_franka", "h1", "jackal_basic")

# Robots with a scripts/locomotion/play_*.py (pre-trained locomotion policy) variant.
_LOCOMOTION_ROBOTS = ("anymal_c", "h1")

if args_cli.random_joints and args_cli.locomotion:
    parser.error("--random_joints and --locomotion select different gathering scripts (and different "
                 "gather_mode pools); pass at most one.")

if args_cli.locomotion and args_cli.robot_name != "all" and args_cli.robot_name not in _LOCOMOTION_ROBOTS:
    parser.error(f"--locomotion is only implemented for {_LOCOMOTION_ROBOTS!r}; "
                 f"--robot_name {args_cli.robot_name!r} has no locomotion script.")

if args_cli.robot_name != "all" and args_cli.robot_name not in _VALID_ROBOTS:
    parser.error(
        f"--robot_name {args_cli.robot_name!r} is invalid or wrong case. "
        f"Must be exactly 'all' or one of {_VALID_ROBOTS!r} (case-sensitive, lowercase)."
    )

# Robots that currently have more than one gathering script; maps whether --random_joints
# selects a distinct gather_mode pool for them. Every other robot only has a single script, so
# its metadata.csv rows are counted/limited as one pool regardless of this flag.
_MULTI_MODE_ROBOTS = {"h1", "anymal_c", "jackal_basic"}


def gather_mode_for_robot(robot_name: str) -> str | None:
    """gather_mode column value to filter/tag for this robot's run, or None to not filter
    (i.e. count all rows regardless of mode -- used for robots with only one script)."""
    if args_cli.locomotion:
        # Only ever set for _LOCOMOTION_ROBOTS (the robot list is filtered below), and its pool
        # is distinct for them regardless of _MULTI_MODE_ROBOTS.
        return "locomotion"
    if robot_name.lower() in _MULTI_MODE_ROBOTS:
        return "random_joint_vel" if args_cli.random_joints else "policy"
    return None

# contact_data_base_dir = os.getenv("CONTACT_DATA_BASE")
contact_data_base_dir = cfg["contact_data_root"]

os.environ["OMNI_KIT_ALLOW_CORE_DUMP"] = "1"

def _row_matches_mode(row, gather_mode_filter):
    """True if this metadata.csv row belongs to the requested gather_mode pool.

    gather_mode_filter=None means "don't filter, count everything" -- used for robots
    with only a single gathering script. Rows written before the 'gather_mode' column
    existed (or landed on a metadata.csv whose header predates it) read back as an
    empty/missing value, which we treat as "policy" since every script before
    random_joint_vel/play_H1_IKPO.py drove the robot via rl_games IK/policy control."""
    if gather_mode_filter is None:
        return True
    return (row.get("gather_mode") or "policy") == gather_mode_filter


def find_contact_count_for_robot(object_name, robot_name, gather_mode_filter=None):
    item = os.path.splitext(object_name)[0] if object_name.endswith(".usd") else object_name
    metadata = os.path.join(contact_data_base_dir, item, robot_name, "metadata.csv")
    num = 0
    if os.path.exists(metadata):
        with open(metadata, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not _row_matches_mode(row, gather_mode_filter):
                    continue
                val = row.get("contact_count")
                num += int(val) if val not in (None, "") else 0
    return num


def _round_target(count, rounding):
    """Floor a matched contact count to a multiple of `rounding` (0 = no rounding).

    Floor rather than nearest: a gathered pool always OVERSHOOTS the count it was asked for (a
    run stops on the first step that crosses the threshold, and that step can log several
    contacts at once), so 50,214 and 100,680 are really "50k" and "100k" runs -- flooring
    recovers the round target they were asked for, while rounding to nearest would ask for
    101,000 back. Clamped to at least one `rounding` so a small non-zero pool never floors to
    zero and silently skips the pair."""
    if rounding and rounding > 0 and count > 0:
        return max(rounding, (count // rounding) * rounding)
    return count


def compute_task_targets(name, robot, mode_filter):
    """(existing, target, needed) for one object/robot pair, read fresh off disk."""
    existing = find_contact_count_for_robot(name, robot, gather_mode_filter=mode_filter)

    # --match_gather_mode: target this pair's EXISTING size in another gather mode, so the
    # new pool ends up the same size as the one it is being compared against, per object.
    # A pair with nothing in that mode gets target 0 and is skipped -- which is what
    # restricts a --match_gather_mode run to the objects already under contact_data_root.
    target = None
    if args_cli.match_gather_mode is not None:
        matched = find_contact_count_for_robot(
            name, robot, gather_mode_filter=args_cli.match_gather_mode
        )
        target = _round_target(matched, args_cli.match_round)
        needed = max(0, target - existing)
    elif args_cli.up_to_contacts is not None:
        needed = max(0, args_cli.up_to_contacts - existing)
    else:
        needed = args_cli.contacts_to_generate

    return existing, target, needed


# 2. Database Fetching
target_class = args_cli.object_class.lower()
db = ObjectDatabase(cfg["obj_db_path"])

# --object_class all means every category. ObjectDatabase has no "all" bucket (get_by_category
# is a literal dict lookup), so it has to be unioned here -- without this the DEFAULT invocation
# builds an empty candidate list and the script exits with "No work to be done".
if target_class == "all":
    candidate_list = [obj for category in db.list_categories() for obj in db.get_by_category(category)]
else:
    candidate_list = db.get_by_category(target_class)

if args_cli.dataset:
    candidate_list = [obj for obj in candidate_list if obj.get("source", "").lower() == args_cli.dataset.lower()]

# Define robots to iterate
if args_cli.robot_name.lower() == "all":
    # NOTE: these names double as the per-robot folder under contact_data_root, so each must
    # match what parse_log.py derives -- os.path.splitext(basename(robot_USD_path))[0]. That is
    # why the Jackal is "jackal_basic" (from Collected_jackal_basic/jackal_basic.usd) and not a
    # prettier "Jackal": get it wrong and find_contact_count_for_robot() reads an empty folder,
    # so --up_to_contacts sees existing=0 and re-gathers from scratch every time.
    robots_to_process = ["anymal_c", "h1", "ridgeback_franka", "jackal_basic"] # , "jackal_basic"]  # jackal_basic is disabled for now because it has no IK phase and is not very useful for contact sampling
else:
    robots_to_process = [args_cli.robot_name]

if args_cli.locomotion:
    # Only anymal_c/h1 have a scripts/locomotion/play_*.py; drop the rest rather than falling
    # back to another script and silently mixing modes into the 'locomotion' pool.
    dropped = [r for r in robots_to_process if r not in _LOCOMOTION_ROBOTS]
    if dropped:
        print(f"[INFO] --locomotion: skipping {dropped} (no locomotion script for them).")
    robots_to_process = [r for r in robots_to_process if r in _LOCOMOTION_ROBOTS]

# 3. Task Generation (The "Interleaving" Logic)
all_tasks = []

for obj in candidate_list:
    uid = obj["id"]
    name = obj["name"]
    full_path = cfg["project_root"] / obj["usd_path"]

    if not full_path.exists():
        print(f"⚠️ Warning: USD not found at {full_path}")
        continue

    for robot in robots_to_process:
        mode_filter = gather_mode_for_robot(robot)
        # Calculate needed contacts
        existing, target, needed = compute_task_targets(name, robot, mode_filter)

        skip = needed <= 0

        task = {
            'uid': uid,
            'name': name,
            'robot': robot,
            'mode': mode_filter or "-",
            'full_path': str(full_path),
            'existing': existing,
            'target': target,
            'needed': needed,
            'skip': skip,
        }
        all_tasks.append(task)

# How many robots each object still needs a run for (needed > 0). Used below to prioritize the
# EXECUTION queue towards nearly-finished objects; the table/CSV below keep the old ordering.
robots_left_by_object = Counter(t['name'] for t in all_tasks if t['needed'] > 0)

# 4. Show the "Nice Overview"
# Sort by number of new contacts to gather (most work first)
all_tasks.sort(key=lambda x: x['needed'], reverse=True)

print("\n" + "="*100)
print(f"{'STATUS':<12} {'OBJECT':<25} {'ROBOT':<20} {'MODE':<16} {'EXISTING':<10} {'TARGET':<10} {'TARGET NEW'}")
print("-" * 112)

for t in all_tasks:
    status = "[SKIPPED]" if t['skip'] else "[RUN]"
    target = str(t['target']) if t['target'] is not None else "-"
    print(f"{status:<12} {t['name']:<25} {t['robot']:<20} {t['mode']:<16} {t['existing']:<10} {target:<10} +{t['needed']}")
print("="*112 + "\n")

# ── what is still missing, at a glance ──────────────────────────────────────
# The table above is one line per object/robot pair, i.e. thousands of lines on a full
# --object_class all sweep. This rolls it up into the numbers a campaign is actually planned
# with: how many play_*.py runs are left in total and per robot, and -- the case that is easy
# to miss in the table -- which objects are gathered for most robots but still hold NOTHING
# for one of them. One pair with needed > 0 is one play_*.py run (a run gathers a pair up to
# its target in one go), so "runs left" is the number of simulations still to launch.
def summarize_pairs(tasks, max_listed=40):
    if not tasks:
        return
    todo     = [t for t in tasks if t['needed'] > 0]
    objects  = sorted({t['name'] for t in tasks})

    print("=" * 112)
    print("SUMMARY — object/robot pairs still to gather (one pair = one play_*.py run)")
    print("-" * 112)
    print(f"  pairs               : {len(tasks)}  ({len(objects)} object(s) x {len(robots_to_process)} robot(s))")
    print(f"  already at target   : {len(tasks) - len(todo)}")
    print(f"  RUNS LEFT           : {len(todo)}")
    print(f"  contacts left       : {sum(t['needed'] for t in todo):,}")

    # Per robot: which embodiment is holding the campaign up, and whether its remaining pairs
    # are empty (never gathered) or merely short of the target.
    print()
    print(f"  {'ROBOT':<18} {'MODE':<16} {'PAIRS':>6} {'DONE':>6} {'RUNS LEFT':>10} "
          f"{'EMPTY(0)':>9} {'PARTIAL':>8} {'CONTACTS LEFT':>14}")
    for robot in robots_to_process:
        rows    = [t for t in tasks if t['robot'] == robot]
        if not rows:
            continue
        r_todo  = [t for t in rows if t['needed'] > 0]
        empty   = [t for t in r_todo if t['existing'] == 0]
        print(f"  {robot:<18} {rows[0]['mode']:<16} {len(rows):>6} {len(rows) - len(r_todo):>6} "
              f"{len(r_todo):>10} {len(empty):>9} {len(r_todo) - len(empty):>8} "
              f"{sum(t['needed'] for t in r_todo):>14,}")

    # How the remaining work spreads over objects: an object needing 1 robot is a single run,
    # one needing all of them has never been touched.
    per_object_todo = Counter()
    for t in todo:
        per_object_todo[t['name']] += 1
    print()
    print("  objects by number of robots still needing a run:")
    print(f"    {'0 (complete)':<18} {len(objects) - len(per_object_todo)}")
    for k in sorted(set(per_object_todo.values())):
        names = [n for n, c in per_object_todo.items() if c == k]
        print(f"    {str(k) + ' robot(s)':<18} {len(names)}")

    # The gaps the user actually hunts for: objects with real contacts for at least one robot
    # and ZERO for another. Sorted so the nearly-finished objects (one robot missing) come first.
    by_object = {}
    for t in tasks:
        by_object.setdefault(t['name'], []).append(t)
    gaps = []
    for name, rows in by_object.items():
        missing = sorted(t['robot'] for t in rows if t['existing'] == 0 and t['needed'] > 0)
        have    = sorted(t['robot'] for t in rows if t['existing'] > 0)
        if missing and have:
            gaps.append((len(missing), name, missing, have))
    if gaps:
        gaps.sort()
        print()
        print(f"  {len(gaps)} object(s) have contacts for some robots but NONE for others:")
        for _, name, missing, have in gaps[:max_listed]:
            print(f"    {name:<30} missing: {','.join(missing):<45} has: {','.join(have)}")
        if len(gaps) > max_listed:
            print(f"    ... and {len(gaps) - max_listed} more "
                  f"(use --summary_csv to get the full list)")
    print("=" * 112 + "\n")


summarize_pairs(all_tasks)

if args_cli.summary_csv:
    # One row per pair, so the whole picture can be sliced outside this script (e.g. to list
    # every object still missing h1) instead of scrolling the table above.
    with open(args_cli.summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "robot", "gather_mode", "existing", "target", "needed", "status"])
        for t in sorted(all_tasks, key=lambda x: (x['name'], x['robot'])):
            status = "done" if t['needed'] <= 0 else "run"
            w.writerow([t['name'], t['robot'], t['mode'], t['existing'],
                        "" if t['target'] is None else t['target'], t['needed'], status])
    print(f"[INFO] pair summary written to {args_cli.summary_csv}\n")

if args_cli.check_loader:
    sys.exit(0)

# Filter for active execution.
#
# Ordered to prioritize nearly-finished objects: an object with only ONE robot left to gather
# jumps ahead of one that still needs four, so a campaign that gets interrupted partway through
# has already turned as many objects "complete" as possible, instead of leaving a wide front of
# half-done objects. Ties (same number of robots left) fall back to the smaller 'needed' count,
# i.e. the quicker run of the two -- clearing more objects sooner. This only reorders the
# execution queue; the table/CSV above stay sorted by 'needed' (most work first) for readability.
active_tasks = [t for t in all_tasks if not t['skip']]
active_tasks.sort(key=lambda t: (robots_left_by_object[t['name']], t['needed']))

if not active_tasks:
    print("No contacts left to gather.")

# 5. Execution Loop
#
# Tasks are executed by --num_workers worker threads pulling from one shared queue (a single
# worker reproduces the old strictly-sequential behaviour, including verbatim console output).
# Each worker owns a GPU and a private Kit log directory; everything that touches shared state
# on disk -- background parses, dataset-generation probes -- is still coordinated here in the
# parent, under state_lock, exactly as before.
# ── background log parsing ──────────────────────────────────────────────────
# Parses are queued rather than spawned on the spot, so at most MAX_CONCURRENT_PARSES
# multi-hundred-MB parses run at once.
parse_queue    = deque()  # (log_ready_info, usd_name, robot) waiting for a free parse slot
pending_parses = []       # [(Popen, usd_name, robot, log_file), ...] parses currently running

# Logs deliberately left on disk at exit, reported by cleanup_run_logs: their parse failed
# while they still held contacts, so deleting them would throw data away.
kept_logs = []

# [(console_tee_path, disposable), ...] for every task this run executed -- cleanup_run_logs
# keeps the tees of tasks that actually FAILED (the only record of what went wrong) and bins
# the rest (successful and interrupted runs).
console_logs = []

# ── incremental dataset generation ──────────────────────────────────────────
# Every time a background parse finishes successfully, queue_generate_probe()
# asks generate_dataset.py to try that usd -- a fast no-op until its LAST
# robot crosses THRESHOLD, at which point it actually generates the .pt/CSV
# rows for that object. This spreads dataset generation out over the whole
# contact-gathering campaign instead of leaving it as one compounding pass
# (previously ~2hrs) after every object is done.
#
# Probes are run through ONE serialized background slot -- never more than one
# generate_dataset.py subprocess at a time. generate_dataset.py reads
# metadata.csv once at start and rewrites them whole on every save,
# so two instances running concurrently against the canonical (non-sharded)
# CSVs would silently clobber each other's rows. Serializing avoids that race
# outright; running CPU-only (CUDA hidden in spawn_background_generate) avoids
# GPU contention with whichever Isaac Sim task is running next. This stays true
# with --num_workers > 1: only the SIMULATION runs are parallel, the probe slot
# is still one at a time, driven by the parent thread.
generate_queue   = deque()  # usd names waiting to be (re)probed
generate_queued  = set()    # usd names currently queued OR running (dedup)
current_generate = None     # (Popen, usd_name) for the in-flight probe, or None

# Guards pending_parses / generate_queue / generate_queued / current_generate, which worker
# threads append to and the parent thread drains.
state_lock = threading.Lock()

# usd_to_open3d() pulls a USD through pxr + open3d; keep those single-threaded rather than
# trusting them to be re-entrant across workers. It is milliseconds next to a simulation run.
mesh_lock = threading.Lock()


# Simulations currently running, so the gate below knows whether there is anything to protect.
active_sims = 0

_last_throttle_report = [0.0]


def _mem_available_gb():
    """MemAvailable from /proc/meminfo, in GiB (inf if it cannot be read)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return float("inf")


def background_jobs_allowed():
    """False while memory is too tight to start another background job.

    A log parse (a several-hundred-MB log through torch) and a generate probe (several GB) are
    both patient -- a held job stays queued and loses nothing. An Isaac Sim run is not: at
    --num_envs 16000 it is ~25GB, and once the box starts swapping it stops producing output
    and dies to INACTIVITY_TIMEOUT or to the OOM killer, throwing away however far it had got.
    So when the two compete for the last few GB, the simulation wins.

    Only enforced while a simulation is actually running, which also keeps drain_background_jobs
    from waiting on memory that nothing is going to free. Caller holds state_lock.
    """
    if args_cli.min_free_ram_gb <= 0 or active_sims == 0:
        return True
    free_gb = _mem_available_gb()
    if free_gb >= args_cli.min_free_ram_gb:
        return True
    now = time.monotonic()
    if now - _last_throttle_report[0] > 60.0:
        _last_throttle_report[0] = now
        with print_lock:
            print(f"  [throttle] {free_gb:.1f} GiB RAM available (< {args_cli.min_free_ram_gb} "
                  f"GiB) with {active_sims} simulation(s) running — holding background jobs.",
                  flush=True)
    return False


def queue_generate_probe(usd_name):
    """Ask for usd_name's dataset object to be (re)probed once the serialized
    slot is free. Deduped -- a usd already queued/running is not re-added.
    Caller must hold state_lock."""
    if usd_name in generate_queued:
        return
    generate_queued.add(usd_name)
    generate_queue.append(usd_name)


def pump_generate_queue():
    """Non-blocking: reap the in-flight probe if it finished, then start the
    next queued usd if the slot is now free. Call this often -- it's the only
    place queued probes actually get to run."""
    global current_generate
    with state_lock:
        if current_generate is not None:
            proc, usd_name = current_generate
            if proc.poll() is not None:
                status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
                with print_lock:
                    print(f"  [generate {status}] {usd_name}", flush=True)
                generate_queued.discard(usd_name)
                current_generate = None
        if current_generate is None and generate_queue and background_jobs_allowed():
            usd_name = generate_queue.popleft()
            current_generate = (spawn_background_generate(usd_name), usd_name)


def queue_parse(log_ready_info, usd_name, robot):
    """Ask for a staged log to be parsed once a parse slot is free."""
    with state_lock:
        parse_queue.append((log_ready_info, usd_name, robot))
        pump_parse_queue()


def pump_parse_queue():
    """Start queued parses until MAX_CONCURRENT_PARSES are in flight. Caller holds state_lock."""
    while (parse_queue and len(pending_parses) < MAX_CONCURRENT_PARSES
           and background_jobs_allowed()):
        info, usd_name, robot = parse_queue.popleft()
        proc = spawn_background_parse(info)
        pending_parses.append((proc, usd_name, robot, info["log_file"]))
        with print_lock:
            print(f"  [parse start] {usd_name or '?'} @ {robot} (pid {proc.pid}) "
                  f"{info['log_file']}", flush=True)


def resolve_failed_parse_log(log_file, label):
    """Decide what becomes of a log whose background parse exited non-zero.

    parse_log.py reports the same failure for "this log holds no contacts" and "the parse threw",
    so the log is only deleted when it is provably empty of CONTACTLOG entries. One that does
    hold contacts stays on disk -- it is either a parser bug worth looking at or data still to
    be recovered, and stays for manual recovery."""
    if not os.path.isfile(log_file):
        return
    if not _log_has_contacts(log_file):
        _remove_file(log_file)
        return
    with state_lock:
        kept_logs.append(log_file)
    with print_lock:
        print(f"  [parse] {label}: log still holds contacts after a failed parse — keeping "
              f"{log_file}", flush=True)


def reap_finished_parses():
    """Non-blocking: pop any background parse that has finished, print its status, queue a
    generate probe for its usd on success, and start whatever the freed slot allows."""
    with state_lock:
        # One poll() per entry: splitting the list with two comprehensions would drop any parse
        # that happens to finish between them.
        finished, still_running = [], []
        for entry in pending_parses:
            (finished if entry[0].poll() is not None else still_running).append(entry)
        pending_parses[:] = still_running
        for proc, usd_name, _robot, _log_file in finished:
            if proc.returncode == 0 and usd_name:
                queue_generate_probe(usd_name)
        pump_parse_queue()

    # Outside the lock: deciding a failed log's fate rescans it, which can take seconds on a
    # multi-hundred-MB file — not something to hold the workers' state_lock for.
    for proc, usd_name, robot, log_file in finished:
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        with print_lock:
            print(f"  [parse {status}] {usd_name or '?'} @ {robot}", flush=True)
        if proc.returncode != 0:
            resolve_failed_parse_log(log_file, f"{usd_name or '?'} @ {robot}")


def prune_empty_dirs(root):
    """Remove `root` and every subdirectory of it that is left empty."""
    if not os.path.isdir(root):
        return
    for dirpath, _dirnames, _filenames in os.walk(root, topdown=False):
        try:
            if not os.listdir(dirpath):
                os.rmdir(dirpath)
        except OSError:
            pass


def cleanup_run_logs():
    """Sweep what is no longer needed out of the Kit log directories and prune the directories.

    Kit logs are deliberately NOT swept wholesale: a parsed one is already gone (parse_log.py
    unlinks it the moment its contacts are safely written), and one still on disk at this point
    was kept on purpose -- never parsed, or parsed unsuccessfully while still holding contacts
    -- so a later run can retry it. What does go is the console tee of every run that succeeded
    (pure noise once its contacts are parsed). Failed runs keep theirs: it is the only record of what went wrong.
    """
    if args_cli.keep_logs:
        print(f"\n[CLEANUP] --keep_logs: leaving everything under {RUN_LOG_DIR}")
        return

    freed = 0
    kept_console = []
    for tee_path, disposable in console_logs:
        if tee_path is None:
            continue
        if disposable:
            freed += _remove_file(tee_path)
        elif os.path.isfile(tee_path):
            kept_console.append(tee_path)

    prune_empty_dirs(RUN_LOG_DIR)

    print(f"\n[CLEANUP] Reclaimed {freed / 2**30:.2f} GiB of console/log files.")
    if kept_console:
        print(f"[CLEANUP] Kept the console log of {len(kept_console)} failed run(s):")
        for path in kept_console[:10]:
            print(f"    {path}")
    if kept_logs:
        print(f"[CLEANUP] Kept {len(kept_logs)} Kit log(s) that still hold contacts after a "
              f"failed parse (still need parsing):")
        for path in kept_logs[:10]:
            print(f"    {path}")
    with state_lock:
        n_unparsed = len(parse_queue)
    if n_unparsed:
        print(f"[CLEANUP] {n_unparsed} log(s) never got a parse slot and were left on disk; "
              f"they still need parsing.")


def build_cmd(task, bounding_radius):
    """Command line for one task's play_*.py run, or None for an unknown robot."""
    usd_filepath = task['full_path']
    robot = task['robot']

    if robot.lower() == "anymal_c":
        if args_cli.locomotion:
            # Pre-trained blind locomotion policy (the task cfg's own PreTrainedPolicyAction):
            # spawns facing the object with --extra_spawn_distance of walking room (default 1m
            # on top of the random_joint_vel envelope) and walks in. No checkpoint/--task: the
            # env cfg is instantiated directly and there is no navigation policy to load.
            return [
                sys.executable, str(cfg["play_scripts_root"] / "locomotion/play_Anymal.py"),
                "--num_envs", str(args_cli.num_envs),
                "--contacts_to_generate", str(int(task['needed'])),
                "--usd_path", usd_filepath,
                "--headless",
            ]
        if args_cli.random_joints:
            return [
                sys.executable, str(cfg["play_scripts_root"] / "random_joint_vel/play_Anymal.py"),
                "--task", args_cli.task,
                # "--bounding_radius", str(bounding_radius),  # replaced by OBB-based spawning
                "--num_envs", str(args_cli.num_envs),
                f"--checkpoint={cfg['anymal_c_checkpoint']}",
                "--contacts_to_generate", str(int(task['needed'])),
                "--usd_path", usd_filepath,
                "--resume",
                "--headless",
                "--info",
            ]
        return [
            sys.executable, str(cfg["play_scripts_root"] / "rsl_rl/play_Anymal.py"),
            "--task", args_cli.task,
            # "--bounding_radius", str(bounding_radius),  # replaced by OBB-based spawning
            "--num_envs", str(args_cli.num_envs),
            f"--checkpoint={cfg['anymal_c_checkpoint']}",
            "--contacts_to_generate", str(int(task['needed'])),
            "--usd_path", usd_filepath,
            "--resume",
            "--headless",
            "--info",
        ]

    if robot.lower() == "ridgeback_franka":
        script = "random_joint_vel/play_RF.py" if args_cli.random_joints else "rl_games/play_RF.py"
        return [
            sys.executable, str(cfg["play_scripts_root"] / f"{script}"),
            "--num_envs", str(args_cli.num_envs),
            "--contacts_to_generate", str(int(task['needed'])),
            "--usd_path", usd_filepath,
            "--headless",
        ]

    if robot.lower() == "jackal_basic":
        # Skid-steer base with no arm: it makes contact by driving into the object, so there is
        # no checkpoint or IK phase to configure. --random_joints picks independent random
        # left/right wheel velocities instead of the pursuit controller (whose --standoff /
        # --speed keep their defaults).
        script = "random_joint_vel/play_Jackal.py" if args_cli.random_joints else "rl_games/play_Jackal.py"
        return [
            sys.executable, str(cfg["play_scripts_root"] / f"{script}"),
            "--num_envs", str(args_cli.num_envs),
            "--contacts_to_generate", str(int(task['needed'])),
            "--usd_path", usd_filepath,
            "--headless",
        ]

    if robot.lower() == "h1":
        if args_cli.locomotion:
            # Pre-trained RSL-RL walking policy (same exported actor the rl_games script's WALK
            # phase uses), free-floating pelvis, object spawned dead ahead with
            # --extra_spawn_distance of walking room. No IK phase, so no --leg_switch_pct.
            return [
                sys.executable, str(cfg["play_scripts_root"] / "locomotion/play_H1.py"),
                "--num_envs", str(args_cli.num_envs),
                "--contacts_to_generate", str(int(task['needed'])),
                "--usd_path", usd_filepath,
                "--headless",
            ]
        if args_cli.random_joints:
            # Independent per-joint random velocity targets, no IK/walking policy. Its CLI
            # doesn't have --leg_switch_pct (that's an IK-policy leg/arm phase-switch knob).
            return [
                sys.executable, str(cfg["play_scripts_root"] / "random_joint_vel/play_H1_IKPO.py"),
                "--num_envs", str(args_cli.num_envs),
                "--contacts_to_generate", str(int(task['needed'])),
                "--usd_path", usd_filepath,
                "--headless",
            ]
        return [
            sys.executable, str(cfg["play_scripts_root"] / "rl_games/play_H1_IKPO.py"),
            "--num_envs", str(args_cli.num_envs),
            "--contacts_to_generate", str(int(task['needed'])),
            "--usd_path", usd_filepath,
            "--headless",
            "--leg_switch_pct=50",
        ]

    return None


# ── worker pool ─────────────────────────────────────────────────────────────
gpu_ids = [g.strip() for g in args_cli.gpus.split(",") if g.strip()] if args_cli.gpus else available_gpu_ids()
num_workers = max(1, args_cli.num_workers)
if num_workers > len(gpu_ids):
    print(f"[WARNING] {num_workers} workers over {len(gpu_ids)} GPU(s) {gpu_ids}: "
          f"some workers share a GPU. Watch VRAM (each run is a full Isaac Sim instance).")

task_iter_lock = threading.Lock()
task_cursor = [0]
stop_event = threading.Event()


def next_task():
    """Pop the next task off the shared queue, or None when the queue is empty/stopping."""
    if stop_event.is_set():
        return None
    with task_iter_lock:
        idx = task_cursor[0]
        if idx < len(active_tasks):
            task_cursor[0] = idx + 1
            return idx, active_tasks[idx]
    return None


def worker(wid, gpu_id, log_dir):
    """One serial stream of simulation runs, pinned to gpu_id."""
    global active_sims
    prefix = f"[w{wid}|gpu{gpu_id}]" if num_workers > 1 else None
    env_extra = {"CUDA_VISIBLE_DEVICES": gpu_id} if (args_cli.gpus or num_workers > 1) else None

    while True:
        item = next_task()
        if item is None:
            return
        i, task = item

        # Calculate bounding radius once per object
        with mesh_lock:
            usd_mesh = usd_to_open3d(task['full_path'], db)
            vertices = np.asarray(usd_mesh.vertices)
            distances = np.linalg.norm(vertices[:, :2], axis=1)
            bounding_radius = np.max(distances)

        cmd = build_cmd(task, bounding_radius)
        if cmd is None:
            with print_lock:
                print(f"{prefix or ''}❌ Unknown robot config for {task['robot']}, skipping.", flush=True)
            continue
        if args_cli.headless:
            cmd.append("--headless")

        # Private Kit log file for EVERY run, not just concurrent ones. The play script asks
        # carb where its log is (see mdp.resolve_kit_log_file), so two simultaneous runs can
        # never mistake each other's log for their own -- and, whatever the worker count, the
        # parent knows the path to fall back on when a run dies before staging it itself
        # (recover_unstaged_log).
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}_{i:04d}_{task['name']}_{task['robot']}"
        kit_log_path = os.path.join(log_dir, base + ".log")
        cmd.append(f"--kit_args=--/log/file={kit_log_path}")
        # The full console output only needs saving when the shared terminal is showing a
        # sample of it; a single worker's output is already on screen verbatim.
        tee_path = os.path.join(log_dir, base + ".console.txt") if num_workers > 1 else None

        with print_lock:
            print("\n" + "#" * 80)
            print(f"{prefix or ''} TASK [{i+1}/{len(active_tasks)}]: {task['name']} @ {task['robot']}")
            print(f"PATH: {task['full_path']}")
            print(f"Radius: {bounding_radius:.4f} | Target: +{task['needed']} contacts")  # radius unused for Anymal (OBB-based)
            if tee_path:
                print(f"Console output: {tee_path}")
            print("#" * 80 + "\n", flush=True)

        # Counted for background_jobs_allowed(): while this is up, parses and generate probes
        # give way to the simulation rather than swapping it out from under itself.
        with state_lock:
            active_sims += 1
        try:
            success, log_ready_info = run_with_inactivity_timeout(
                cmd, env_extra=env_extra, prefix=prefix, tee_path=tee_path, stop_event=stop_event,
            )
        finally:
            with state_lock:
                active_sims -= 1

        with print_lock:
            if success:
                print(f"\n{prefix or ''}[SUCCESS] Finished {task['name']} for {task['robot']}", flush=True)
            elif stop_event.is_set():
                print(f"\n{prefix or ''}[STOPPED] {task['name']} ({task['robot']}) — killed on interrupt.", flush=True)
            else:
                print(f"\n{prefix or ''}[SKIPPED] {task['name']} ({task['robot']}) — timed out or non-zero exit.", flush=True)

        # A run that was interrupted (Ctrl+C), timed out, or crashed never staged its own log,
        # but the contacts it did gather are in it all the same -- take it over here.
        if not log_ready_info:
            log_ready_info = recover_unstaged_log(kit_log_path, args_cli.num_envs)
            if log_ready_info:
                with print_lock:
                    print(f"{prefix or ''}[RECOVERED] {task['name']} ({task['robot']}) never "
                          f"staged its log; parsing it anyway.", flush=True)

        # Parsing runs in a detached background subprocess -- we don't wait on it here, so the
        # next task's simulation launches immediately instead of sitting behind it.
        if log_ready_info:
            queue_parse(log_ready_info, task['name'], task['robot'])
        elif success:
            with print_lock:
                print(f"{prefix or ''}[WARNING] {task['name']} ({task['robot']}) exited cleanly "
                      f"but produced no contacts to parse.", flush=True)

        # An interrupted run counts as disposable like a successful one: its console output
        # says nothing a failure investigation needs, and its contacts were just recovered.
        with state_lock:
            console_logs.append((tee_path, success or stop_event.is_set()))


workers = []
for wid in range(num_workers):
    gpu_id = gpu_ids[wid % len(gpu_ids)]
    # Per-run, per-worker log dir (see RUN_LOG_DIR) -- created for single-worker runs too, so
    # every run's Kit log has a path this process owns, can recover, and cleans up afterwards.
    wdir = os.path.join(RUN_LOG_DIR, f"w{wid}")
    os.makedirs(wdir, exist_ok=True)
    t = threading.Thread(target=worker, args=(wid, gpu_id, wdir), name=f"worker{wid}", daemon=True)
    workers.append(t)

if num_workers > 1:
    print(f"[INFO] Running {len(active_tasks)} task(s) on {num_workers} worker(s), "
          f"GPUs {[gpu_ids[w % len(gpu_ids)] for w in range(num_workers)]}.")

# `kill <pid>` from another terminal should shut down exactly like Ctrl+C does -- kill the
# running simulations, parse their logs, clean up -- rather than dropping everything on the
# floor. The handler runs in this (main) thread, so the raise lands in the loops below.
def _on_sigterm(_signum, _frame):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, _on_sigterm)

for t in workers:
    t.start()


def drain_background_jobs():
    """Block until every queued/running background parse and generate probe is finished."""
    last_report = 0.0
    while True:
        reap_finished_parses()
        pump_generate_queue()
        with state_lock:
            n_parse = len(pending_parses) + len(parse_queue)
            n_gen = len(generate_queue) + (1 if current_generate else 0)
        if not n_parse and not n_gen:
            return
        now = time.monotonic()
        if now - last_report > 30.0:
            last_report = now
            print(f"[INFO] Waiting on {n_parse} log-parse job(s) and {n_gen} "
                  f"dataset-generation probe(s)...", flush=True)
        time.sleep(2.0)


# Parent thread: drive the parse queue and the (serialized) generate-probe slot while the
# workers run their simulations, and stay responsive to Ctrl+C.
#
# Shutdown is interruptible at every step but always ends in cleanup_run_logs(): a second Ctrl+C
# gives up on whatever is still running rather than on tidying the log directory. Parses already
# spawned are detached, so they keep going and delete their own logs when they succeed; anything
# still queued stays on disk.
try:
    while any(t.is_alive() for t in workers):
        reap_finished_parses()
        pump_generate_queue()
        time.sleep(2.0)
except KeyboardInterrupt:
    print("\n[STOP] Batch process interrupted by user — stopping workers "
          "(the logs of the runs being killed are still parsed)...")
    stop_event.set()

try:
    for t in workers:
        t.join()
    drain_background_jobs()
except KeyboardInterrupt:
    print("\n[STOP] Interrupted while finishing background jobs — logs that were not parsed "
          "are left on disk for the next run to pick up.")

cleanup_run_logs()

print("\n" + "#" * 80)
print("ALL TASKS COMPLETED")
print("#" * 80)
