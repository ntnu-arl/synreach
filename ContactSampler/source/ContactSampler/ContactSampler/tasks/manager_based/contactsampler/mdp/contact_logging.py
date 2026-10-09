# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This module provides contact logging utilities for contact sampling environments."""

from __future__ import annotations

import json
import numpy as np
import torch
import omni.log

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ContactLogger:
    def __init__(
        self,
        env: ManagerBasedRLEnv,
        buffer_size: int = 1,
        history_length: int = 20,
        step_decimation: int = 1,
        gather_mode: str | None = None,
        spawn_guard_steps: int = 0,
        print_multi_contacts: bool = False,
    ):
        """
        Initializes the ContactLogger, caching references to avoid per-step overhead.

        Args:
            env: The environment instance.
            buffer_size: Number of log messages to accumulate before flushing to omni.log.
            history_length: Length of the logger-owned history window (in *logged* steps, i.e.
                after step_decimation — see below), used for contact position/force and object
                root state. The contact sensors are configured with sensor-side
                ``history_length=0`` (a live single-frame view); ALL rolling — contact position,
                contact force, robot and object state — is done here in ``step()`` so every
                window rolls at the same instant and stays perfectly in sync.
                The robot-state buffers (root state, joint pos, joint vel) are allocated at
                TWICE this length: they roll in the same synced block as everything else, so by
                the time a touch propagates to its oldest slot (and the log fires), the robot
                buffers still hold ``history_length`` extra steps further back — the run-up
                BEFORE the touch — in addition to the touch→aftermath window every other buffer
                holds. See ``robot_root_state_history`` in ``step()`` below.
            step_decimation: Only do the sensor read / history roll / contact-detection work
                once every ``step_decimation`` calls to ``step()``. On skipped calls,
                ``envs_to_reset`` is all-False (a skipped call never reports a new
                reset/termination — it's a one-shot event, not steady state, so there's nothing
                sane to replay) and ``envs_with_no_contacts_ever`` is the cached result from the
                last real call (steady per-episode state, safe to read slightly stale). Lets a
                caller run env.step() at a higher rate than it wants contact logging/termination
                sampled at (e.g. to match a pre-trained policy's required control rate) without
                paying full per-step logging cost. Termination detection lags by up to
                step_decimation-1 env steps as a result.
            gather_mode: Free-form tag identifying how the calling play script drives the robot
                (e.g. "random_joint_vel" vs a trained-policy run). Stamped verbatim into every
                logged contact's ``gather_mode`` field so it survives into the parsed pkl —
                purely for downstream provenance/filtering, unused by the logger itself.
            spawn_guard_steps: If a sensor already reports contact within this many real
                ``step()`` calls of the env's last ``reset_idx()`` (i.e. it spawned already
                touching -- e.g. a randomly-sampled arm pose that happens to overlap the object,
                or two OBBs placed exactly touching), that env is terminated/reset immediately
                instead of being logged: the touch never reaches the oldest history slot (that
                env's history gets wiped by the caller's next reset_idx() first), so nothing is
                written to the log buffer for it. 0 (default) disables this -- every contact is
                logged normally, matching prior behavior for existing callers. Callers whose
                spawn poses are chosen independently of the object (e.g. random-joint scripts)
                should pass a small positive value; callers that only ever reach the object via
                deliberate motion (e.g. IK-goal-directed scripts) can safely leave this at 0.
            print_multi_contacts: Print a debug block every time a sensor prim touches the filter
                object at MORE THAN ONE point in the same frame. The sensor's ``contact_pos_w``
                (and therefore everything that gets logged) is the AVERAGE of those points, which
                can sit off the surface entirely (e.g. two contacts on opposite sides of a bar
                average to a point inside it). The block prints the individual points behind the
                average so that averaging artefact is visible while gathering. Purely diagnostic:
                it goes to stdout, never to omni.log, so it can never be mistaken for a
                ``CONTACTLOG:`` line by the parser. Set False for quiet bulk runs.
        """
        self.env = env
        self.gather_mode = gather_mode
        # Per-env, per-episode tags stamped into every logged touch alongside gather_mode, e.g.
        # {"base_frozen": bool tensor (num_envs,)} -- set/updated by the play script. Unlike
        # gather_mode (one value per run, which metadata.csv and contact_loop's pools key on),
        # these vary between episodes of the same run.
        self.env_tags: dict = {}
        self.buffer_size = buffer_size
        self.print_multi_contacts = print_multi_contacts
        # set True once we have warned that the sensors carry no per-contact data to print
        self._warned_no_contact_counts = False
        self._log_buffer = []
        self.step_decimation = step_decimation
        self.spawn_guard_steps = spawn_guard_steps
        self._step_counter = 0
        # Real step() calls since each env's last reset_idx() (including this env starting out
        # "freshly placed" before the very first step() -- see _skip_contact_read below for why
        # that first read needs the same treatment). Used only by the spawn-contact guard above.
        self._steps_since_reset = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._last_envs_with_no_contacts_ever = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        # {env_idx: touch_dict} of the CONTACTLOG entries written by the LAST step() call (empty
        # after a call that logged nothing). Lets a caller look at what was just logged -- e.g.
        # matte_capture.py puts each clip's contact displacement in its meta.json -- without
        # re-parsing the Kit log. See logged_displacements().
        self.last_logged: dict[int, dict] = {}

        # Envs whose NEXT sensor read must be thrown away. A caller respawns an env with
        # env.reset_to(), which writes the new robot/object state and then only calls
        # sim.forward() — a kinematics refresh, NOT a physics step, so no collision detection
        # runs. On the following step() the articulation/rigid-body views already report the
        # new (re-randomised) pose, but PhysX's contact report still holds the pairs from the
        # last simulated substep, i.e. the PREVIOUS episode at the PREVIOUS object yaw. Writing
        # both into the same head slot pairs a stale contact point with a fresh object pose;
        # the parser then un-rotates that point by the wrong yaw, which preserves its radius
        # and z but randomises its bearing — this is what smeared logged contacts into a disc
        # in the t0 object frame (~50% of all logged touches). One frame is exactly the right
        # amount to drop: the step after that reads contacts produced by real post-teleport
        # physics. Set by reset_idx(), consumed (and cleared) by the next real step().
        #
        # Starts all-True: callers place every env with an initial reset_to() BEFORE the first
        # step() and without a matching reset_idx() (there is no episode to reset yet), so the
        # very first read is stale for the same reason. Anything PhysX reports at that point
        # belongs to the pre-placement pose and must be dropped regardless.
        self._skip_contact_read = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        # 1. Cache link and sensor names
        try:
            self.part_names = self.env.cfg.link_list
        except AttributeError:
            print("[WARNING] env does not have link_list attribute. Using default part names.")
            self.part_names = [
                "base_link", "arm_mount_link", "panda_link0", "panda_link1", 
                "panda_link2", "panda_link3", "panda_link4", "panda_link5", 
                "panda_link6", "panda_link7", "panda_hand", "panda_leftfinger", 
                "panda_rightfinger"
            ]
            
        self.sensor_names = [f"objsensor_{part}" for part in self.part_names]

        # Which sensors currently count towards contact detection/logging. All enabled by
        # default; callers can narrow this at runtime (e.g. play_H1_IKPO.py excludes leg
        # sensors during its hands-only IK phase) via set_active_sensors()/set_sensors_enabled().
        # Legs stay fully simulated throughout — only the logger's bookkeeping ignores them.
        self.active_sensor_mask = torch.ones(len(self.sensor_names), dtype=torch.bool)

        # 2. Cache Scene Data (Avoids dict lookups every step)
        self.contact_sensors = {name: self.env.scene[name] for name in self.sensor_names}
        self.aff_object = self.env.scene["aff_object"]

        # Cache static paths
        self.usd_path = self.aff_object.cfg.usd_path
        self.robot = self.env.scene["robot"]
        self.robot_usd_path = self.robot.cfg.usd_path

        # 3. Initialize Contact Memory Tracker internally (Cleaned up from polluting `env`)
        self.contact_in_episode = torch.zeros(
            [self.env.num_envs, len(self.sensor_names)],
            dtype=torch.bool,
            device=self.env.device
        )

        # 4. History buffers, maintained with torch.roll(). The sensors run sensor-side
        #    history_length=0, so contact position/force are live single-frame views here —
        #    the logger owns the whole history window. Every buffer below is rolled together
        #    each step() (one roll call per buffer), so their logical windows stay perfectly in
        #    sync — but they are NOT all the same length: the robot-state buffers (root state,
        #    joint pos, joint vel) are TWICE as long as the rest (see robot_history_length
        #    below), so they still hold ``history_length`` steps of run-up BEFORE the touch once
        #    the (shorter) contact/object buffers have propagated it to their oldest slot.
        #
        #    Logical index 0 = newest, always — no separate physical/logical mapping to track.
        #    Each step(), every buffer is rolled by 1 along dim=1 (the previously-newest frame
        #    ages to index 1, ..., the oldest frame rolls off) and the newest frame is written
        #    into index 0. For the SHORT buffers (contact pos/force, object root state), index
        #    -1 is the oldest slot == t0, the touch. For the LONG robot-state buffers, the touch
        #    instead sits at index ``history_length - 1`` (see _robot_touch_slot()) — index -1 on
        #    those is a further ``history_length`` steps back, before the touch.
        #
        #    ALL buffers init to NaN. NaN means "no real data yet" — frames before an env's
        #    first reset (or beyond the run-up filled so far) stay NaN, and the parser clips
        #    each window at its first all-NaN frame. reset_idx() re-NaNs on every reset.
        self.history_length = history_length
        self.robot_history_length = 2 * history_length
        num_joints = self.robot.data.joint_pos.shape[1]
        num_sensors = len(self.sensor_names)
        # filter_count of the contact sensors (M dim, usually 1 for these object sensors).
        # contact_pos_w is (N, num_bodies, filter_count, 3); num_bodies is 1 per objsensor_*.
        sample_sensor = next(iter(self.contact_sensors.values()))
        self.filter_count = sample_sensor.data.contact_pos_w.shape[2]

        def _nan(*shape):
            return torch.full(shape, torch.nan, dtype=torch.float32, device=self.env.device)

        self.joint_pos_history = _nan(self.env.num_envs, self.robot_history_length, num_joints)
        self.joint_vel_history = _nan(self.env.num_envs, self.robot_history_length, num_joints)
        self.root_state_history = _nan(self.env.num_envs, self.robot_history_length, 13)
        # Object root state (pos3+quat4+lin_vel3+ang_vel3), pose+vel from the rigid body root.
        self.obj_root_state_history = _nan(self.env.num_envs, self.history_length, 13)
        # Logger-owned contact-point history (N, T, num_sensors, filter_count, 3).
        self.contact_pos_history = _nan(
            self.env.num_envs, self.history_length, num_sensors, self.filter_count, 3
        )
        # Logger-owned filtered robot<->object contact-force history, same layout.
        self.contact_force_history = _nan(
            self.env.num_envs, self.history_length, num_sensors, self.filter_count, 3
        )

    # ── History-buffer index helpers ──
    # Buffers are rolled every step() so logical order always matches physical storage:
    # index 0 = newest, index -1 = oldest (t0/the touch). These are trivial now, but kept as
    # named helpers so the call sites below read the same regardless of index convention.
    def _newest_slot(self) -> int:
        """Index of the newest frame (logical index 0)."""
        return 0

    def _oldest_slot(self) -> int:
        """Index of the oldest frame (logical index -1, == t0/the touch).

        Only valid for the SHORT (history_length-long) buffers: contact position/force and
        object root state. For the robot-state buffers, which are twice as long, use
        _robot_touch_slot() instead — their true oldest slot (-1) is further back than the
        touch, not at it.
        """
        return -1

    def _robot_touch_slot(self) -> int:
        """Index of the touch (t0) frame within the robot-state buffers (root state, joint
        pos, joint vel). These buffers are robot_history_length == 2 * history_length long and
        roll in lockstep with the short buffers, so the frame written at the same step as the
        touch always ends up history_length steps in once the touch reaches the short buffers'
        oldest slot. Indices 0..history_length-2 are the aftermath (same window the short
        buffers cover), this index is the touch itself, and indices history_length..-1 are the
        extra run-up BEFORE the touch.
        """
        return self.history_length - 1

    def _ordered(self, buf: torch.Tensor) -> torch.Tensor:
        """Return the LOGICAL-order view of a history buffer along dim=1: index 0 = newest,
        index -1 = oldest (t0). No-op — buffers are already stored in this order.
        """
        return buf

    def set_sensors_enabled(self, part_names: Sequence[str], enabled: bool):
        """Enables/disables contact detection for the given link names (as in ``cfg.link_list``,
        without the ``objsensor_`` prefix), without touching physics/simulation at all.

        Disabled sensors' contact data is still read from PhysX every step (harmless), but is
        excluded from ``has_contact_now``/``has_contact_old`` and therefore never triggers a
        termination or a logged touch. Used by callers such as play_H1_IKPO.py to make legs
        "invisible" to contact logging during a hands-only IK phase, while leaving the legs
        physically simulated (bent, static, pinned pelvis) the whole time.
        """
        for part in part_names:
            sensor_name = f"objsensor_{part}"
            if sensor_name in self.sensor_names:
                idx = self.sensor_names.index(sensor_name)
                self.active_sensor_mask[idx] = enabled
            else:
                print(f"[WARNING] set_sensors_enabled: unknown part '{part}' (sensor '{sensor_name}' not found).")

    def _report_multi_contacts(self, stale_envs: torch.Tensor, max_pairs: int = 10):
        """Print the raw contact points behind every averaged contact point made of >1 contact.

        A contact sensor prim can touch the filter object at several places in the same frame;
        ``contact_pos_w`` is the MEAN of those places, so the logged point may not be on the
        surface at all. This prints, per offending (env, sensor, filter) triple, the individual
        world-frame points and the average they collapse into.

        Args:
            stale_envs: Envs whose contact read this frame is pre-teleport garbage (the same mask
                that NaNs out ``pos_now``); their contacts are skipped so the print matches what
                actually enters the history window.
            max_pairs: Cap on printed triples per frame, so a contact-rich frame across many envs
                cannot flood stdout. The number suppressed is reported on the trailing line.
        """
        step = int(self._step_counter)
        printed = 0
        suppressed = 0
        for s_idx, (s_name, sensor) in enumerate(self.contact_sensors.items()):
            if not bool(self.active_sensor_mask[s_idx]):
                continue
            counts = sensor.data.contact_count
            if counts is None:
                # sensor built without track_contact_points (or an older isaaclab): nothing to show
                if not self._warned_no_contact_counts:
                    print(
                        "[WARNING] print_multi_contacts is on but the contact sensors report no"
                        " 'contact_count' — enable ContactSensorCfg.track_contact_points."
                    )
                    self._warned_no_contact_counts = True
                return
            counts = counts[:, 0, :]  # (N, filter_count); num_bodies is 1 per objsensor_*
            multi = counts > 1
            multi[stale_envs] = False
            if not bool(multi.any()):
                continue
            points = sensor.data.contact_points_w[:, 0, :, :, :]  # (N, filter_count, K, 3)
            avg = sensor.data.contact_pos_w[:, 0, :, :]  # (N, filter_count, 3)
            for env_idx, f_idx in multi.nonzero(as_tuple=False).tolist():
                if printed >= max_pairs:
                    suppressed += 1
                    continue
                n = int(counts[env_idx, f_idx])
                # contact_points_w only stores the first K points; contact_count is the true total
                stored = points[env_idx, f_idx, :n].cpu().numpy()
                mean = avg[env_idx, f_idx].cpu().numpy()
                trunc = f" (only first {stored.shape[0]} stored)" if stored.shape[0] < n else ""
                print(
                    f"[MULTI-CONTACT] step={step} env={env_idx} sensor={s_name}"
                    f" filter={f_idx} n_contacts={n}{trunc}"
                )
                for k, pt in enumerate(stored.tolist()):
                    print(f"                  pt[{k}] : [{pt[0]: .5f}, {pt[1]: .5f}, {pt[2]: .5f}]")
                print(
                    f"                  avg   : [{mean[0]: .5f}, {mean[1]: .5f}, {mean[2]: .5f}]"
                    "   <-- this is what gets logged"
                )
                printed += 1
        if suppressed:
            print(f"[MULTI-CONTACT] step={step} ... and {suppressed} more multi-contact pair(s) this frame")

    def _add_to_buffer(self, message: str):
        """Adds a message to the buffer and flushes if it reaches capacity."""
        self._log_buffer.append(message)
        if len(self._log_buffer) >= self.buffer_size:
            self.flush()

    def flush(self):
        """Writes all buffered messages to omni.log and clears the buffer."""
        if not self._log_buffer:
            return
            
        for msg in self._log_buffer:
            omni.log.info(msg)
            
        self._log_buffer.clear()

    def logged_displacements(self, env_ids=None) -> dict[int, dict]:
        """{env_idx: displacement} for the CONTACTLOG entries the last step() wrote (all of
        them, or just `env_ids`), computed with parse_log's own _process_batch_gpu -- so the
        numbers are exactly the contact_pos_obj_t0/t1 (and dpos = t1 - t0) the parsed pkl gets.
        Object-frame quantities are in the t0 (touch) object frame, in metres.

        Call after step() and before reset_idx() / the next step(), which clear last_logged."""
        from .parse_log import _process_batch_gpu

        ids = [i for i in (self.last_logged if env_ids is None else env_ids) if i in self.last_logged]
        if not ids:
            return {}
        # Only the two keys the displacement needs: _process_batch_gpu rewrites entries in place,
        # and last_logged must keep the world-frame values that went to the log.
        entries = [{"obj_pose_history": self.last_logged[i]["obj_pose_history"],
                    "contact_pos_w": self.last_logged[i]["contact_pos_w"]} for i in ids]
        entries = _process_batch_gpu(entries, str(self.env.device))
        out = {}
        for i, e in zip(ids, entries):
            c0 = np.asarray(e["contact_pos_obj_t0"], dtype=np.float64)
            c1 = np.asarray(e["contact_pos_obj_t1"], dtype=np.float64)
            dpos = c1 - c0
            out[i] = {
                "dpos_obj": dpos.tolist(),
                "dpos_norm_m": float(np.linalg.norm(dpos)),
                "contact_pos_obj_t0": c0.tolist(),
                "contact_pos_obj_t1": c1.tolist(),
                "contact_pos_w": list(self.last_logged[i]["contact_pos_w"]),
                # Index into obj_pose_history (0 = newest, T-1 = touch) the displacement is read at.
                "displacement_index": int(e["displacement_5cm_index"]),
                "obj_translation_obj_frame0": np.asarray(e["displacement_obj_frame0"]["translation"]).tolist(),
                "obj_rotation_quat_obj_frame0": np.asarray(e["displacement_obj_frame0"]["rotation_quat"]).tolist(),
            }
        return out

    def reset_idx(self, env_ids: Sequence[int]):
        """
        Clears contact tracking and wipes ALL history windows to NaN for the reset envs.

        A fresh episode has no history: every frame is NaN until real data rolls in one per
        step(). The parser detects the first all-NaN frame and clips the run-up window there,
        so partially-filled windows never expose stale pre-reset frames. (Force is also NaN
        here — NOT 0.0 — so "no data yet" is distinguishable from "zero force".)
        """
        if len(env_ids) == 0:
            return

        self.contact_in_episode[env_ids, :] = False

        # The caller has just teleported these envs (env.reset_to()); PhysX has not re-run
        # collision detection yet, so the next sensor read is stale. Drop it — see
        # _skip_contact_read in __init__.
        self._skip_contact_read[env_ids] = True

        # Re-arm the spawn-contact guard (see spawn_guard_steps in __init__): the clock on
        # "how long has this env been alive since its last placement" restarts here.
        self._steps_since_reset[env_ids] = 0

        self.contact_pos_history[env_ids] = torch.nan
        self.contact_force_history[env_ids] = torch.nan
        self.joint_pos_history[env_ids] = torch.nan
        self.joint_vel_history[env_ids] = torch.nan
        self.root_state_history[env_ids] = torch.nan
        self.obj_root_state_history[env_ids] = torch.nan

    def step(self, terminate_on_multiple_contacts: bool = False):
        """
        Evaluates contacts, triggers terminations, and buffers logs.
        Call this every simulation step.

        If ``step_decimation > 1``, the actual sensor read / history roll / contact-detection
        work below only runs once every ``step_decimation`` calls. Skipped calls return a fresh
        all-False ``envs_to_reset`` (a reset/termination is a one-shot event tied to the touch
        reaching the oldest history slot on a specific real step — replaying a cached True on
        every subsequent skipped call would re-trigger the same reset up to step_decimation-1
        extra times) and the cached ``envs_with_no_contacts_ever`` (steady per-episode state,
        fine to read slightly stale).

        Returns (envs_to_reset, envs_with_no_contacts_ever, envs_logged):
            envs_to_reset: envs that need env.reset_to() this step. Includes spawn-guard and
                dual-touch terminations, which reset an env WITHOUT writing a CONTACTLOG line
                (see their comments below) -- so this is the right mask to reset on, but the
                WRONG one to sum for a "contacts gathered" counter.
            envs_with_no_contacts_ever: unchanged (see above).
            envs_logged: envs a CONTACTLOG line was actually appended for THIS call (all-False
                on a skipped/decimated call, same as envs_to_reset -- logging is as one-shot an
                event as termination is). Sum THIS for a "contacts gathered" counter/progress
                bar; summing envs_to_reset instead over-counts by every spawn-guard/dual-touch
                termination and makes a caller stop short of contacts_to_generate real entries.
        """
        self._step_counter += 1
        self.last_logged = {}
        # Counts real step() calls regardless of decimation below, so it stays in the same units
        # as the caller's own per-env-step ticker (e.g. play_RF.py's env_ticker) -- see
        # spawn_guard_steps in __init__.
        self._steps_since_reset += 1
        if self._step_counter % self.step_decimation != 0:
            # A skipped call still consumes one env step, and the caller runs env.step()
            # (i.e. real physics) after it — so by the next REAL read the post-teleport
            # contacts exist and nothing needs dropping. Clearing here rather than letting the
            # flag persist keeps the skip to the one genuinely stale frame instead of
            # discarding the first real read up to step_decimation-1 steps later.
            # (Assumes step() is called once per env.step(), which is what step_decimation is
            # for; a caller that calls step() less often than it steps the env would need the
            # flag cleared on its own cadence.)
            self._skip_contact_read[:] = False
            # Clone: envs_with_no_contacts_ever is read (not further mutated) by callers today,
            # but clone anyway so a future in-place write on the caller's side can't corrupt the
            # cache the way the (now-removed) envs_to_reset cache once did.
            no_reset = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
            return no_reset, self._last_envs_with_no_contacts_ever.clone(), no_reset.clone()

        # ── 0. ROLL EVERY BUFFER & WRITE THE NEWEST FRAME (single synced block) ──
        # Each buffer is rolled by 1 along dim=1 (out-of-place, reallocates) so the previously-
        # newest frame ages to logical index 1, ..., the oldest frame rolls off — then the
        # newest frame is written into index 0. Every buffer rolls in the same step, so logical
        # index 0 (newest) / -1 (oldest == t0) stay aligned across contact position, contact
        # force, robot state and object state.
        self.joint_pos_history = self.joint_pos_history.roll(1, dims=1)
        self.joint_vel_history = self.joint_vel_history.roll(1, dims=1)
        self.root_state_history = self.root_state_history.roll(1, dims=1)
        self.obj_root_state_history = self.obj_root_state_history.roll(1, dims=1)
        self.contact_pos_history = self.contact_pos_history.roll(1, dims=1)
        self.contact_force_history = self.contact_force_history.roll(1, dims=1)
        head = self._newest_slot()

        # -- robot / object state --
        self.joint_pos_history[:, head] = self.robot.data.joint_pos
        self.joint_vel_history[:, head] = self.robot.data.joint_vel
        self.root_state_history[:, head] = self.robot.data.root_state_w
        self.obj_root_state_history[:, head] = self.aff_object.data.root_state_w

        # -- contact position / force (sensor-side history_length=0 → live single frame) --
        # Gather this step's live frame from every sensor into (N, num_sensors, filter_count, 3).
        # contact_pos_w is (N, num_bodies=1, filter_count, 3); force_matrix_w same layout.
        pos_now = torch.stack(
            [s.data.contact_pos_w[:, 0, :, :] for s in self.contact_sensors.values()], dim=1
        )
        force_now = torch.stack(
            [s.data.force_matrix_w[:, 0, :, :] for s in self.contact_sensors.values()], dim=1
        )
        # Envs respawned since the last read report PRE-teleport contacts this frame (PhysX
        # has not re-run collision detection — see _skip_contact_read in __init__). NaN them
        # out so they enter the window as "no data yet" rather than as a phantom touch at the
        # previous episode's contact site. The robot/object state written above is NOT stale
        # (the views reflect the teleport immediately), so only contact position/force are
        # dropped. One frame is enough: the next step() reads real post-teleport physics.
        stale_envs = self._skip_contact_read.clone()
        if self._skip_contact_read.any():
            pos_now[self._skip_contact_read] = torch.nan
            force_now[self._skip_contact_read] = torch.nan
            self._skip_contact_read[:] = False

        self.contact_pos_history[:, head] = pos_now
        self.contact_force_history[:, head] = force_now

        # Report the frames where the averaging above actually hides something (>1 contact).
        if self.print_multi_contacts:
            self._report_multi_contacts(stale_envs)

        # env_to_print = 0
        # if self.env.num_envs > 0:
        #     import numpy as np # Ensure numpy is imported if not already at the top
            
        #     # Move to CPU, convert to numpy, and round to 4 decimals for clean logs
        #     jpos_debug = np.round(self.robot.data.joint_pos[env_to_print].cpu().numpy(), 4)
        #     jvel_debug = np.round(self.robot.data.joint_vel[env_to_print].cpu().numpy(), 4)
        #     root_debug = np.round(self.robot.data.root_state_w[env_to_print].cpu().numpy(), 4)
        #     obj_root_debug = np.round(self.aff_object.data.root_state_w[env_to_print].cpu().numpy(), 4)
            
        #     omni.log.info(f"=== DEBUG TICK: ENV {env_to_print} ===")
        #     omni.log.info(f"  Robot Root (13) : {root_debug.tolist()}")
        #     omni.log.info(f"  Robot JPos (J)  : {jpos_debug.tolist()}")
        #     omni.log.info(f"  Robot JVel (J)  : {jvel_debug.tolist()}")
        #     omni.log.info(f"  Object Root (13): {obj_root_debug.tolist()}")
        #     omni.log.info(f"==============================")

        num_sensors = len(self.sensor_names)

        # ── 1. PRE-PASS: contact presence at the OLDEST slot (index -1 == t0) ──
        # contact_pos_history is (N, T, num_sensors, filter_count, 3). A touch first appears at
        # index 0 and PROPAGATES down the rolling buffer (0 → 1 → ... → -1) over history_length
        # steps while the env keeps living. The log fires only when the touch reaches the oldest
        # slot (index -1). By then the object pose/vel and force windows hold the full
        # touch→aftermath trajectory, and the robot state at _robot_touch_slot() (the robot
        # buffers are twice as long — see __init__) is the state AT the touch.
        #
        # has_contact_now (index 0) is tracked only for the dual-touch bookkeeping below.
        pos_now = self.contact_pos_history[:, self._newest_slot()]   # (N, num_sensors, filter_count, 3)
        pos_old = self.contact_pos_history[:, self._oldest_slot()]   # oldest slot == t0 (the touch)
        has_contact_now = ~torch.isnan(pos_now).reshape(self.env.num_envs, num_sensors, -1).all(dim=-1)
        has_contact_old = ~torch.isnan(pos_old).reshape(self.env.num_envs, num_sensors, -1).all(dim=-1)

        # Sensors disabled via set_sensors_enabled() (e.g. legs during a hands-only IK phase)
        # never count towards contact detection, termination, or logging — even though their
        # underlying PhysX contacts are still physically happening and read into history above.
        sensor_mask = self.active_sensor_mask.to(self.env.device)
        has_contact_now &= sensor_mask
        has_contact_old &= sensor_mask

        # Single tensor op replaces per-sensor index() + scatter in loop
        self.contact_in_episode |= has_contact_now

        envs_to_terminate = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)

        # ── SPAWN-CONTACT GUARD ──
        # An env already touching within spawn_guard_steps of its own reset_idx() was placed
        # already in contact (e.g. a randomly-sampled arm pose overlapping the object, or two
        # OBBs placed exactly touching) -- not a touch reached by any actual motion. Terminate it
        # immediately (has_contact_NOW, not waiting for has_contact_OLD below) instead of letting
        # the touch run out the full history window: the caller's next reset_idx() wipes this
        # env's history before that touch could ever reach the oldest slot, so the logging block
        # below (keyed off has_contact_old, which is still all-False for a freshly-reset env)
        # never sees it and nothing is written to the log buffer.
        if self.spawn_guard_steps > 0:
            spawn_contact_envs = has_contact_now.any(dim=1) & (self._steps_since_reset <= self.spawn_guard_steps)
            envs_to_terminate |= spawn_contact_envs

        # ── 2. DUAL-TOUCH TERMINATION LOGIC ──
        if terminate_on_multiple_contacts:
            termination_mask = self.contact_in_episode.sum(dim=1) >= 2
            newly_terminated_mask = termination_mask & ~envs_to_terminate
            if newly_terminated_mask.any():
                for env_idx in newly_terminated_mask.nonzero(as_tuple=True)[0]:
                    sensor_indices = self.contact_in_episode[env_idx].nonzero(as_tuple=True)[0].tolist()
                    triggered_sensors = [self.sensor_names[i] for i in sensor_indices]
                    self._add_to_buffer(f"[DEBUG] Env {env_idx.item()} first two contact sensors: {triggered_sensors[:2]}")
            envs_to_terminate |= termination_mask
            self.contact_in_episode[termination_mask, :] = False

        # ── 3. LOGGING LOGIC ──
        # An env registers (and resets) once its touch has propagated to the oldest slot (t0).
        # envs_logged (returned separately below) is EXACTLY the envs a CONTACTLOG line gets
        # written for this step -- unlike envs_to_terminate, which also includes spawn-guard
        # and dual-touch terminations that reset an env WITHOUT logging anything (see their
        # comments above). A caller summing envs_to_terminate to count "contacts gathered" (as
        # opposed to summing this) silently over-counts by however many envs those two paths
        # terminated, so it stops the run before contacts_to_generate real entries actually
        # exist on disk. Sum envs_logged instead for that purpose.
        envs_logged = has_contact_old.any(dim=1)
        envs_to_terminate[envs_logged] = True

        contacting_env_indices, contacting_sensor_indices = has_contact_old.nonzero(as_tuple=True)
        active_sensors_per_env: dict[int, list[str]] = {}
        for env_i, s_idx in zip(contacting_env_indices.tolist(), contacting_sensor_indices.tolist()):
            active_sensors_per_env.setdefault(env_i, []).append(self.sensor_names[s_idx])

        for env_idx, touching_sensors in active_sensors_per_env.items():
            primary_sensor_name = touching_sensors[0]
            primary_idx = self.sensor_names.index(primary_sensor_name)

            oldest = self._oldest_slot()

            # Contact point at t0 (the touch) = oldest slot, index -1, filter 0.
            contact_pos_w = self.contact_pos_history[env_idx, oldest, primary_idx, 0, :]

            # Object pose window (T, 7) = pos[3] + quat[4], world frame. index -1 = the touch
            # (t0), index 0 = newest (aftermath). The parser measures object drift across this.
            obj_root_state_ordered = self._ordered(self.obj_root_state_history[env_idx : env_idx + 1])[0]
            obj_pose_window = obj_root_state_ordered[:, 0:7]

            # Force vector over the whole window (filtered robot<->object force). (T, 3),
            # filter 0. index -1 = force at the touch, index 0 = newest.
            force_window = self._ordered(
                self.contact_force_history[env_idx : env_idx + 1]
            )[0, :, primary_idx, 0, :]

            # Robot state AT THE TOUCH only: robot_touch is the frame that entered alongside the
            # contact and propagated with it — NOT the oldest slot of these buffers, since the
            # robot buffers are twice as long as the rest (robot_history_length, see __init__)
            # so they still hold history_length steps of run-up BEFORE the touch as well.
            robot_touch = self._robot_touch_slot()
            robot_root_state_at_touch = self.root_state_history[env_idx, robot_touch, :]
            robot_joint_pos_at_touch  = self.joint_pos_history[env_idx, robot_touch, :]
            robot_joint_vel_at_touch  = self.joint_vel_history[env_idx, robot_touch, :]
            object_vel_w_history = obj_root_state_ordered[:, 7:13]

            # Robot state windows (T_robot, ...), same idx-0-is-newest convention as
            # obj_pose_history/force_window, but T_robot == robot_history_length == 2 *
            # history_length: idx 0..history_length-2 is the aftermath (same span the short
            # buffers cover), idx history_length-1 is the touch (t0, == robot_touch above), and
            # idx history_length..-1 is the extra history_length steps of approach BEFORE the
            # touch. Lets a consumer fit an approach trajectory/velocity direction over the
            # run-up to contact instead of only the single touch-time frame above (kept as-is
            # for existing "_at_touch" consumers).
            robot_root_state_window = self._ordered(self.root_state_history[env_idx : env_idx + 1])[0]
            robot_joint_pos_window  = self._ordered(self.joint_pos_history[env_idx : env_idx + 1])[0]
            robot_joint_vel_window  = self._ordered(self.joint_vel_history[env_idx : env_idx + 1])[0]
            J = robot_joint_pos_window.shape[1]
            T_robot = robot_root_state_window.shape[0]

            # Single GPU->CPU sync for the whole touch payload instead of one per field: flatten and concatenate everything (shapes differ, so 1-D each) into one tensor, transfer once, then split/reshape back out on the CPU side (cheap, no further device sync).
            T = obj_pose_window.shape[0]
            flat_fields = [
                contact_pos_w.reshape(-1),
                obj_pose_window.reshape(-1),
                robot_root_state_at_touch.reshape(-1),
                robot_joint_pos_at_touch.reshape(-1),
                robot_joint_vel_at_touch.reshape(-1),
                force_window.reshape(-1),
                object_vel_w_history.reshape(-1),
                robot_root_state_window.reshape(-1),
                robot_joint_pos_window.reshape(-1),
                robot_joint_vel_window.reshape(-1),
            ]
            sizes = [f.shape[0] for f in flat_fields]
            flat_cpu = torch.cat(flat_fields).cpu().numpy()
            splits = np.split(flat_cpu, np.cumsum(sizes)[:-1])
            (
                contact_pos_w_np, obj_pose_window_np, robot_root_state_np,
                robot_joint_pos_np, robot_joint_vel_np, force_window_np, object_vel_np,
                robot_root_state_window_np, robot_joint_pos_window_np, robot_joint_vel_window_np,
            ) = splits

            touch_dict = {
                "sensor_name": primary_sensor_name,
                "secondary_contacts": touching_sensors[1:],
                "USD_path": self.usd_path,
                "robot_USD_path": self.robot_usd_path,
                "gather_mode": self.gather_mode,
                "contact_pos_w": contact_pos_w_np.tolist(),
                # Object pose window (T, 7) = pos[3]+quat[4], world frame. idx -1=touch(t0), 0=newest.
                "obj_pose_history": obj_pose_window_np.reshape(T, 7).tolist(),
                # Robot state sampled AT the touch (single frame, t0). Kept for existing consumers.
                "robot_root_state_at_touch": robot_root_state_np.tolist(),
                "robot_joint_pos_at_touch": robot_joint_pos_np.tolist(),
                "robot_joint_vel_at_touch": robot_joint_vel_np.tolist(),
                "contact_force_w_history": force_window_np.reshape(T, 3).tolist(),  # (T, 3), idx -1=touch, 0=newest
                # Object root velocity window (T, 6) = lin_vel[3] + ang_vel[3], world frame.
                # idx -1 = the touch (t0), 0 = newest. Pose is in obj_pose_history.
                "object_vel_w_history": object_vel_np.reshape(T, 6).tolist(),
                # Robot state windows spanning BOTH the touch→aftermath window (idx 0 ..
                # history_length-2, newest first) AND, unlike the object/force windows above,
                # a further history_length steps of run-up BEFORE the touch (idx history_length
                # .. -1). idx history_length-1 is the touch itself (t0), matching "_at_touch"
                # above. Use these (not the "_at_touch" single frame) to derive an approach
                # angle/velocity direction over the run-up rather than an instantaneous one.
                "robot_root_state_history": robot_root_state_window_np.reshape(T_robot, 13).tolist(),
                "robot_joint_pos_history": robot_joint_pos_window_np.reshape(T_robot, J).tolist(),
                "robot_joint_vel_history": robot_joint_vel_window_np.reshape(T_robot, J).tolist(),
            }
            # JSON, not repr(): parse_log.py reads this with json.loads (C-accelerated) instead
            # of eval() on a Python-literal string -- eval() on a dict this size (T-length
            # joint/root/force history windows) was the dominant cost of offline log parsing,
            # by a wide margin over sim time itself. json.dumps() needs no special handling here
            # since every value above is already a plain list/float/str/None (post-.tolist()),
            # and Python's json module round-trips NaN/Infinity/-Infinity by default (allow_nan),
            # which these NaN-initialized run-up windows rely on.
            for tag, values in self.env_tags.items():
                v = values[env_idx]
                touch_dict[tag] = v.item() if hasattr(v, "item") else v
            self._add_to_buffer(f"CONTACTLOG: {json.dumps(touch_dict, separators=(',', ':'))}")
            self.last_logged[env_idx] = touch_dict

        envs_with_no_contacts_ever = ~self.contact_in_episode.any(dim=1)
        # print(f"[DEBUG] Step completed. Terminating {envs_to_terminate.sum().item()} envs due to contact. {envs_with_no_contacts_ever.sum().item()} envs have had no contacts ever.")

        # Cache for skipped (decimated) calls to read (see the skip-path above for why only
        # this one, not envs_to_reset, is cached). Cloned so the caller's read-only usage today
        # can't accidentally corrupt the cache if that ever changes.
        self._last_envs_with_no_contacts_ever = envs_with_no_contacts_ever.clone()
        return envs_to_terminate, envs_with_no_contacts_ever, envs_logged