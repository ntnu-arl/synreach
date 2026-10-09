# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# needed to import for allowing type-hinting: torch.Tensor | None
from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass
class ContactSensorData:
    """Data container for the contact reporting sensor."""

    pos_w: torch.Tensor | None = None
    """Position of the sensor origin in world frame.

    Shape is (N, 3), where N is the number of sensors.

    Note:
        If the :attr:`ContactSensorCfg.track_pose` is False, then this quantity is None.

    """

    contact_pos_w: torch.Tensor | None = None
    """Average of the positions of contact points between sensor body and filter prim in world frame.

    Shape is (N, B, M, 3), where N is the number of sensors, B is number of bodies in each sensor
    and M is the number of filtered bodies.

    Collision pairs not in contact will result in NaN.

    The number of contact points that went into this average is reported in :attr:`contact_count`, and the
    individual points in :attr:`contact_points_w`.

    Note:

        * If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
        * If the :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty, then this quantity is an empty tensor.
        * If the :attr:`ContactSensorCfg.max_contact_data_per_prim` is not specified or less than 1, then this quantity
          will not be calculated.

    """

    contact_count: torch.Tensor | None = None
    """Number of contact points that :attr:`contact_pos_w` is the average of.

    Shape is (N, B, M), where N is the number of sensors, B is number of bodies in each sensor
    and M is the number of filtered bodies. Dtype is int32.

    Collision pairs not in contact report 0. This is the number of contacts reported by PhysX, which may be
    larger than the number of points stored in :attr:`contact_points_w` (see
    :attr:`ContactSensorCfg.max_contact_points_per_pair`).

    Note:
        If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
    """

    contact_count_history: torch.Tensor | None = None
    """Number of contact points that :attr:`contact_pos_w_history` is the average of.

    Shape is (N, T, B, M), where N is the number of sensors, T is the configured history length,
    B is number of bodies in each sensor and M is the number of filtered bodies. Dtype is int32.

    In the history dimension, the first index is the most recent and the last index is the oldest.

    Note:
        If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
    """

    contact_points_w: torch.Tensor | None = None
    """The individual (non-averaged) positions of the contact points between sensor body and filter prim
    in world frame.

    Shape is (N, B, M, K, 3), where N is the number of sensors, B is number of bodies in each sensor,
    M is the number of filtered bodies and K is :attr:`ContactSensorCfg.max_contact_points_per_pair`.

    The K dimension is padded with NaN: for a given pair, the first :attr:`contact_count` entries are valid
    and the rest are NaN. Collision pairs not in contact are all NaN. To get the actual points for a pair::

        points = sensor.data.contact_points_w[env_id, body_id, filter_id, : sensor.data.contact_count[env_id, body_id, filter_id]]

    Note:
        * If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
        * If more than K contacts are reported for a pair, only the first K are stored while
          :attr:`contact_count` still reports the true number.
    """

    contact_forces_w: torch.Tensor | None = None
    """The individual (non-aggregated) contact forces in world frame, one per point of
    :attr:`contact_points_w`.

    Shape is (N, B, M, K, 3), matching :attr:`contact_points_w` element for element: entry k is the
    force at contact point k, computed as the PhysX contact-force magnitude times the contact normal.

    NaN-padded exactly like :attr:`contact_points_w` — the first :attr:`contact_count` entries of a
    pair are valid, the rest are NaN.

    Note:
        * If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
        * This is the per-contact breakdown of :attr:`force_matrix_w`, which reports only the
          aggregated force for the whole (body, filter) pair.
    """

    contact_forces_w_history: torch.Tensor | None = None
    """The individual (non-aggregated) contact forces in world frame, one per point of
    :attr:`contact_points_w_history`.

    Shape is (N, T, B, M, K, 3). In the history dimension, the first index is the most recent and
    the last index is the oldest. NaN-padded like :attr:`contact_points_w_history`.

    Note:
        If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
    """

    contact_points_w_history: torch.Tensor | None = None
    """The individual (non-averaged) positions of the contact points between sensor body and filter prim
    in world frame.

    Shape is (N, T, B, M, K, 3), where N is the number of sensors, T is the configured history length,
    B is number of bodies in each sensor, M is the number of filtered bodies and K is
    :attr:`ContactSensorCfg.max_contact_points_per_pair`.

    In the history dimension, the first index is the most recent and the last index is the oldest.

    The K dimension is padded with NaN, see :attr:`contact_points_w`.

    Note:
        If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
    """

    contact_pos_w_history: torch.Tensor | None = None
    """Average of the positions of contact points between sensor body and filter prim in world frame.

    Shape is (N, T, B, M, 3), where N is the number of sensors, T is the configured history length,
    B is number of bodies in each sensor and M is the number of filtered bodies.

    In the history dimension, the first index is the most recent and the last index is the oldest.

    Collision pairs not in contact will result in NaN.

    The number of contact points that went into this average is reported in :attr:`contact_count_history`, and the
    individual points in :attr:`contact_points_w_history`.

    Note:

        * If the :attr:`ContactSensorCfg.track_contact_points` is False, then this quantity is None.
        * If the :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty, then this quantity is an empty tensor.
        * If the :attr:`ContactSensorCfg.max_contact_data_per_prim` is not specified or less than 1, then this quantity
          will not be calculated.

    """

    quat_w: torch.Tensor | None = None
    """Orientation of the sensor origin in quaternion (w, x, y, z) in world frame.

    Shape is (N, 4), where N is the number of sensors.

    Note:
        If the :attr:`ContactSensorCfg.track_pose` is False, then this quantity is None.
    """

    net_forces_w: torch.Tensor | None = None
    """The net normal contact forces in world frame.

    Shape is (N, B, 3), where N is the number of sensors and B is the number of bodies in each sensor.

    Note:
        This quantity is the sum of the normal contact forces acting on the sensor bodies. It must not be confused
        with the total contact forces acting on the sensor bodies (which also includes the tangential forces).
    """

    net_forces_w_history: torch.Tensor | None = None
    """The net normal contact forces in world frame.

    Shape is (N, T, B, 3), where N is the number of sensors, T is the configured history length
    and B is the number of bodies in each sensor.

    In the history dimension, the first index is the most recent and the last index is the oldest.

    Note:
        This quantity is the sum of the normal contact forces acting on the sensor bodies. It must not be confused
        with the total contact forces acting on the sensor bodies (which also includes the tangential forces).
    """

    force_matrix_w: torch.Tensor | None = None
    """The normal contact forces filtered between the sensor bodies and filtered bodies in world frame.

    Shape is (N, B, M, 3), where N is the number of sensors, B is number of bodies in each sensor
    and M is the number of filtered bodies.

    Note:
        If the :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty, then this quantity is None.
    """

    force_matrix_w_history: torch.Tensor | None = None
    """The normal contact forces filtered between the sensor bodies and filtered bodies in world frame.

    Shape is (N, T, B, M, 3), where N is the number of sensors, T is the configured history length,
    B is number of bodies in each sensor and M is the number of filtered bodies.

    In the history dimension, the first index is the most recent and the last index is the oldest.

    Note:
        If the :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty, then this quantity is None.
    """

    last_air_time: torch.Tensor | None = None
    """Time spent (in s) in the air before the last contact.

    Shape is (N, B), where N is the number of sensors and B is the number of bodies in each sensor.

    Note:
        If the :attr:`ContactSensorCfg.track_air_time` is False, then this quantity is None.
    """

    current_air_time: torch.Tensor | None = None
    """Time spent (in s) in the air since the last detach.

    Shape is (N, B), where N is the number of sensors and B is the number of bodies in each sensor.

    Note:
        If the :attr:`ContactSensorCfg.track_air_time` is False, then this quantity is None.
    """

    last_contact_time: torch.Tensor | None = None
    """Time spent (in s) in contact before the last detach.

    Shape is (N, B), where N is the number of sensors and B is the number of bodies in each sensor.

    Note:
        If the :attr:`ContactSensorCfg.track_air_time` is False, then this quantity is None.
    """

    current_contact_time: torch.Tensor | None = None
    """Time spent (in s) in contact since the last contact.

    Shape is (N, B), where N is the number of sensors and B is the number of bodies in each sensor.

    Note:
        If the :attr:`ContactSensorCfg.track_air_time` is False, then this quantity is None.
    """
