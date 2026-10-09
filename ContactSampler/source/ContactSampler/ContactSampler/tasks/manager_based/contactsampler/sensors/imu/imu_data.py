# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass
class ImuData:
    """Data container for the Imu sensor."""

    pos_w: torch.Tensor = None
    """Position of the sensor origin in world frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    pos_w_history: torch.Tensor = None
    """Position of the sensor origin in world frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    quat_w: torch.Tensor = None
    """Orientation of the sensor origin in quaternion ``(w, x, y, z)`` in world frame.

    Shape is (N, 4), where ``N`` is the number of environments.
    """

    quat_w_history: torch.Tensor = None
    """Orientation of the sensor origin in quaternion ``(w, x, y, z)`` in world frame.

    Shape is (N, T, 4), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    projected_gravity_b: torch.Tensor = None
    """Gravity direction unit vector projected on the imu frame.

    Shape is (N,3), where ``N`` is the number of environments.
    """

    projected_gravity_b_history: torch.Tensor = None
    """Gravity direction unit vector projected on the imu frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    lin_vel_b: torch.Tensor = None
    """IMU frame angular velocity relative to the world expressed in IMU frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    lin_vel_b_history: torch.Tensor = None
    """IMU frame angular velocity relative to the world expressed in IMU frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    ang_vel_b: torch.Tensor = None
    """IMU frame angular velocity relative to the world expressed in IMU frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    ang_vel_b_history: torch.Tensor = None
    """IMU frame angular velocity relative to the world expressed in IMU frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    lin_acc_b: torch.Tensor = None
    """IMU frame linear acceleration relative to the world expressed in IMU frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    lin_acc_b_history: torch.Tensor = None
    """IMU frame linear acceleration relative to the world expressed in IMU frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """

    ang_acc_b: torch.Tensor = None
    """IMU frame angular acceleration relative to the world expressed in IMU frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    ang_acc_b_history: torch.Tensor = None
    """IMU frame angular acceleration relative to the world expressed in IMU frame.

    Shape is (N, T, 3), where ``N`` is the number of environments and ``T`` is the configured history length.

    In the history dimension, the first index is the most recent and the last index is the oldest.
    """
