
from isaaclab.envs import ManagerBasedRLEnv
import torch


def no_contact_near_goal(
    env: ManagerBasedRLEnv,
    command_name: str = "pose_command",
    distance_threshold: float = 0.1,
) -> torch.Tensor:
    """Terminate when the robot is within distance_threshold of its goal but has made no contact yet.

    This catches the "miss" case: the robot navigated to the goal without touching the object.
    """
    if not hasattr(env, "contact_sensor_names"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # Distance to goal in robot body frame (x, y only for 2D nav)
    command = env.command_manager.get_command(command_name)
    distance = torch.norm(command[:, :2], dim=1)
    near_goal = distance < distance_threshold

    # All NaN across entire contact history means no contact has occurred
    all_nan = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for s_name in env.contact_sensor_names:
        sensor = env.scene[s_name]
        # shape: [num_envs, history_length, num_prims, max_contacts, 3]
        has_any_contact = ~torch.isnan(sensor.data.contact_pos_w_history).reshape(env.num_envs, -1).all(dim=-1)
        all_nan[has_any_contact] = False

    return near_goal & all_nan


def illegal_contact_filtered(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: str) -> torch.Tensor:
    """Terminate when the contact force on the sensor exceeds the force threshold."""
    # extract the used quantities (to enable type-hinting)
    contact_sensor = env.scene[sensor_cfg]
    contact_forces = contact_sensor.data.force_matrix_w_history
    net_forces = contact_sensor.data.net_forces_w_history

    # compute per-environment magnitudes (collapse extra dims and take max per env)
    net_mag = torch.norm(net_forces, dim=-1).view(net_forces.shape[0], -1).max(dim=1).values
    contact_mag = torch.norm(contact_forces, dim=-1).view(contact_forces.shape[0], -1).max(dim=1).values

    return net_mag.abs() > 1.1 * contact_mag.abs()

    # check if any contact force exceeds the threshold
    return torch.max(torch.max(torch.max(torch.norm(contact_forces[:, :, :], dim=-1), dim=3)[0], dim=2)[0], dim=1)[0] > threshold
