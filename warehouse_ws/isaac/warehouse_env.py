"""DirectRLEnv: differential-drive navigation with dynamic obstacle ray casting."""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import MultiMeshRayCaster
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply_inverse, sample_uniform

from env_cfg import WAREHOUSE_SCENE_USD, WarehouseNavEnvCfg


class WarehouseNavEnv(DirectRLEnv):
    cfg: WarehouseNavEnvCfg

    def __init__(self, cfg: WarehouseNavEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._left_wheel_ids, _ = self.robot.find_joints("left_wheel_joint")
        self._right_wheel_ids, _ = self.robot.find_joints("right_wheel_joint")
        self._wheel_ids = self._left_wheel_ids + self._right_wheel_ids
        if len(self._wheel_ids) != 2:
            raise RuntimeError(f"Expected two wheel joints, got {self._wheel_ids}")
        self._actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._goal_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._lane_y = torch.zeros(self.num_envs, device=self.device)
        self._battery = torch.ones(self.num_envs, 1, device=self.device)
        self._previous_goal_distance = torch.zeros(self.num_envs, device=self.device)
        self._spin_steps = torch.zeros(self.num_envs, device=self.device)
        self._obstacle_stall_steps = torch.zeros(self.num_envs, device=self.device)
        self._blocked_route = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Temporal LiDAR state.  The actor receives the original 41 values
        # followed by 36 normalized range deltas.  A reset invalidates the
        # history so the first observation of every episode has zero deltas.
        self._previous_lidar_ranges = torch.zeros(self.num_envs, 36, device=self.device)
        self._lidar_history_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Match the deployed ROS resampling contract exactly: 36 rays from
        # -pi (inclusive) to +pi (exclusive), in 10-degree increments.
        self._lidar_angles = (
            torch.arange(36, device=self.device, dtype=torch.float32)
            * (2.0 * torch.pi / 36.0)
            - torch.pi
        )
        self._front_lidar_indices = torch.nonzero(
            self._lidar_angles.abs() <= self.cfg.teacher_front_cone_half_angle,
            as_tuple=False,
        ).squeeze(1)
        if self._front_lidar_indices.numel() == 0:
            raise ValueError("The configured teacher frontal cone contains no LiDAR rays")
        if not (
            0.0 < self.cfg.teacher_hard_brake_distance < self.cfg.teacher_evasion_distance
            <= self.cfg.lidar_max_range
        ):
            raise ValueError("Require 0 < hard-brake distance < evasion distance <= LiDAR range")
        if self.cfg.proximity_danger_distance <= 0.0 or self.cfg.proximity_epsilon <= 0.0:
            raise ValueError("Proximity distance and epsilon must be positive")
        # Isaac Lab root velocity is [linear xyz, angular xyz].
        self._obstacle_velocity = torch.zeros(self.num_envs, 6, device=self.device)
        self._obstacle_center_y = torch.zeros(self.num_envs, device=self.device)
        self._episode_sums = {
            name: torch.zeros(self.num_envs, device=self.device)
            for name in (
                "progress", "heading", "steering", "clearance", "proximity", "teacher",
                "time", "standstill", "spin", "obstacle_stall", "collision", "success", "timeout",
            )
        }
        self._terminal_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terminal_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terminal_distance = torch.zeros(self.num_envs, device=self.device)
        # Preserved across automatic environment resets so external evaluators
        # can report the true distance at termination rather than the next
        # episode's reset distance.
        self._last_terminal_distance = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self):
        if not WAREHOUSE_SCENE_USD.is_file():
            raise FileNotFoundError(
                f"Missing {WAREHOUSE_SCENE_USD}. Import the Gazebo warehouse assets to this USD first."
            )
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        spawn_ground_plane("/World/ground", GroundPlaneCfg())
        sim_utils.UsdFileCfg(usd_path=str(WAREHOUSE_SCENE_USD)).func(
            "/World/envs/env_0/Warehouse", sim_utils.UsdFileCfg(usd_path=str(WAREHOUSE_SCENE_USD))
        )
        obstacle_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/DynamicObstacle",
            spawn=sim_utils.CuboidCfg(
                size=(0.45, 0.45, 0.45),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True, kinematic_enabled=True
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=4.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.25, 0.1)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.225)),
        )
        self.dynamic_obstacle = RigidObject(obstacle_cfg)
        self.scene.rigid_objects["dynamic_obstacle"] = self.dynamic_obstacle
        # Sensors must be registered before cloning.  This lets the source
        # sensor resolve its meshes and clone one instance per environment.
        self.lidar = MultiMeshRayCaster(self.cfg.lidar)
        self.scene.sensors["lidar"] = self.lidar
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        light_cfg = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.8, 0.8))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clamp(-1.0, 1.0)

    def _apply_action(self):
        # Policy action [-1, 1]^2 maps to [0, max_v] m/s and [-max_w, max_w] rad/s.
        linear = (self._actions[:, 0] + 1.0) * 0.5 * self.cfg.max_linear_speed
        angular = self._actions[:, 1] * self.cfg.max_angular_speed
        left = (linear - 0.5 * self.cfg.wheel_track * angular) / self.cfg.wheel_radius
        right = (linear + 0.5 * self.cfg.wheel_track * angular) / self.cfg.wheel_radius
        self.robot.set_joint_velocity_target(torch.stack((left, right), dim=-1), joint_ids=self._wheel_ids)

        # Move the kinematic obstacle laterally and reflect it at the aisle
        # edges. This gives repeatable moving contacts without floor friction
        # gradually bringing the obstacle to a stop.
        obstacle_pose = self.dynamic_obstacle.data.root_pose_w.clone()
        local_y = obstacle_pose[:, 1] - self.scene.env_origins[:, 1]
        half_travel = 0.18
        velocity_y = self._obstacle_velocity[:, 1]
        reverse = ((local_y >= self._obstacle_center_y + half_travel) & (velocity_y > 0.0)) | (
            (local_y <= self._obstacle_center_y - half_travel) & (velocity_y < 0.0)
        )
        velocity_y[reverse] *= -1.0
        obstacle_pose[:, 1] += velocity_y * self.physics_dt
        self.dynamic_obstacle.write_root_pose_to_sim(obstacle_pose)
        self.dynamic_obstacle.write_root_velocity_to_sim(self._obstacle_velocity)

    def _get_observations(self) -> dict:
        goal_body = quat_apply_inverse(self.robot.data.root_quat_w, self._goal_w - self.robot.data.root_pos_w)
        ranges = self._lidar_ranges()[:, :36]
        lidar_delta = torch.where(
            self._lidar_history_valid.unsqueeze(1),
            ranges - self._previous_lidar_ranges,
            torch.zeros_like(ranges),
        )
        self._previous_lidar_ranges.copy_(ranges)
        self._lidar_history_valid.fill_(True)
        # The configured 10-degree lidar pattern produces 36 horizontal bins.
        # Keep the original 41-value prefix byte-for-byte compatible with the
        # deployed ROS node, then append (current - previous) / max_range.
        observation = torch.cat((
            goal_body[:, :2] / self.cfg.lidar_max_range,
            ranges / self.cfg.lidar_max_range,
            self.robot.data.root_lin_vel_b[:, :1] / self.cfg.max_linear_speed,
            self.robot.data.root_ang_vel_b[:, 2:3] / self.cfg.max_angular_speed,
            self._battery,
            lidar_delta / self.cfg.lidar_max_range,
        ), dim=-1)
        if observation.shape[1] != self.cfg.observation_space:
            raise RuntimeError(
                f"Observation contract mismatch: produced {observation.shape[1]}, "
                f"configured {self.cfg.observation_space}"
            )
        return {"policy": observation}

    def _get_rewards(self) -> torch.Tensor:
        distance = torch.linalg.vector_norm(self._goal_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=-1)
        self._terminal_distance = distance
        # Dense signed progress is the primary navigation signal.  Moving
        # toward the goal is rewarded at every control step; reversing away
        # from it is penalised by the same amount.
        progress = self.cfg.progress_reward_scale * (self._previous_goal_distance - distance)
        goal_body = quat_apply_inverse(self.robot.data.root_quat_w, self._goal_w - self.robot.data.root_pos_w)
        heading = self.cfg.heading_reward_scale * goal_body[:, 0] / distance.clamp_min(0.05)
        steering_penalty = -0.005 * torch.square(self._actions[:, 1])
        ranges = self._lidar_ranges()
        front_clearance = ranges[:, self._front_lidar_indices].amin(dim=1)
        unsafe_forward = (self._actions[:, 0] + 1.0) * 0.5 * torch.relu(0.75 - front_clearance) / 0.75
        # Shifted inverse-distance barrier: exactly zero at and beyond the
        # danger boundary, then continuously more negative before collision.
        inverse_distance_excess = torch.relu(
            1.0 / (front_clearance + self.cfg.proximity_epsilon)
            - 1.0 / (self.cfg.proximity_danger_distance + self.cfg.proximity_epsilon)
        )
        proximity_penalty = -self.cfg.proximity_penalty_scale * inverse_distance_excess
        teacher_error = torch.square(self._actions - self._teacher_actions(ranges)).sum(dim=1)
        teacher_scale = torch.where(
            self._blocked_route,
            torch.full_like(distance, self.cfg.teacher_obstacle_action_reward_scale),
            torch.full_like(distance, self.cfg.teacher_action_reward_scale),
        )
        collision = self._collision_mask()
        success = distance <= self.cfg.goal_tolerance

        # A stationary robot in a clear corridor cannot obtain a competitive
        # return by waiting out the episode.  Use measured body-frame speed,
        # not the command, so blocked wheels and turn-in-place behavior are
        # also detected.  The clearance gate preserves a safe pause near a
        # genuine obstacle.
        linear_speed = torch.linalg.vector_norm(self.robot.data.root_lin_vel_b[:, :2], dim=1)
        far_from_goal = distance > 1.5 * self.cfg.goal_tolerance
        clear_to_move = front_clearance >= self.cfg.standstill_clearance_threshold
        standstill = far_from_goal & clear_to_move & (linear_speed < self.cfg.standstill_speed_threshold)

        # Track sustained angular motion separately.  Normal driving turns
        # carry linear velocity and therefore reset the counter; repeated
        # spinning in a clear aisle grows the penalty after the grace period.
        angular_speed = self.robot.data.root_ang_vel_b[:, 2].abs()
        spinning = (
            far_from_goal
            & clear_to_move
            & (linear_speed < self.cfg.standstill_speed_threshold)
            & (angular_speed > self.cfg.spin_angular_speed_threshold)
        )
        self._spin_steps = torch.where(spinning, self._spin_steps + 1.0, torch.zeros_like(self._spin_steps))
        spin_excess = ((angular_speed - self.cfg.spin_angular_speed_threshold) /
                       self.cfg.max_angular_speed).clamp_min(0.0)
        spin_duration = ((self._spin_steps - self.cfg.spin_grace_steps).clamp_min(0.0) /
                         max(1, self.cfg.spin_grace_steps))
        obstacle_stalled = self._blocked_route & far_from_goal & (
            linear_speed < self.cfg.standstill_speed_threshold
        )
        self._obstacle_stall_steps = torch.where(
            obstacle_stalled,
            self._obstacle_stall_steps + 1.0,
            torch.zeros_like(self._obstacle_stall_steps),
        )
        obstacle_stall_duration = (
            (self._obstacle_stall_steps - self.cfg.obstacle_wait_grace_steps).clamp_min(0.0)
            / max(1, self.cfg.obstacle_wait_grace_steps)
        ).clamp_max(4.0)
        timeout = (
            (self.episode_length_buf >= self.max_episode_length - 1)
            & ~collision
            & ~success
        )
        terms = {
            "progress": progress,
            "heading": heading,
            "steering": steering_penalty,
            "clearance": -self.cfg.unsafe_forward_penalty_scale * unsafe_forward,
            "proximity": proximity_penalty,
            "teacher": -teacher_scale * teacher_error,
            "time": torch.full_like(distance, self.cfg.time_penalty),
            "standstill": -self.cfg.standstill_penalty_scale * standstill.float(),
            "spin": -self.cfg.spin_penalty_scale * spin_excess.square() * (1.0 + spin_duration),
            "obstacle_stall": -self.cfg.obstacle_stall_penalty_scale * obstacle_stall_duration,
            "collision": self.cfg.collision_penalty * collision.float(),
            "success": self.cfg.success_reward * success.float(),
            "timeout": self.cfg.timeout_penalty * timeout.float(),
        }
        reward = torch.stack(tuple(terms.values())).sum(dim=0)
        for name, value in terms.items():
            self._episode_sums[name] += value
        self._previous_goal_distance = distance
        self._battery[:, 0] -= self.cfg.battery_drain_per_step
        self._battery.clamp_(min=0.0)
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        distance = torch.linalg.vector_norm(self._goal_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=-1)
        self._last_terminal_distance.copy_(distance)
        self._terminal_collision = self._collision_mask()
        self._terminal_success = distance <= self.cfg.goal_tolerance
        # A collision is terminal in the same environment step.  It cannot be
        # reclassified as a timeout or remain active to accrue additional
        # shaping rewards.
        terminated = self._terminal_collision | self._terminal_success | (self._battery[:, 0] <= 0.0)
        timed_out = (self.episode_length_buf >= self.max_episode_length - 1) & ~terminated
        return terminated, timed_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        # Publish auditable outcome rates before state is replaced.
        if hasattr(self, "_episode_sums"):
            final_distance = torch.linalg.vector_norm(
                self._goal_w[env_ids, :2] - self.robot.data.root_pos_w[env_ids, :2], dim=-1
            )
            collision = self._collision_mask()[env_ids]
            success = final_distance <= self.cfg.goal_tolerance
            self.extras["log"] = {
                "Episode/success_rate": success.float().mean().item(),
                "Episode/collision_rate": collision.float().mean().item(),
                "Episode/timeout_rate": self.reset_time_outs[env_ids].float().mean().item(),
                "Episode/final_distance_m": final_distance.mean().item(),
            }
            for name, values in self._episode_sums.items():
                self.extras["log"][f"Episode_Reward/{name}"] = values[env_ids].mean().item()
                values[env_ids] = 0.0
        self.robot.reset(env_ids)
        self.dynamic_obstacle.reset(env_ids)
        super()._reset_idx(env_ids)
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        # Keep robots clear of shelf geometry.  The previous unrestricted
        # y-sampling placed many robots inside a shelf, making their wheels
        # appear to work while PhysX correctly prevented any motion.
        aisle_centres = torch.tensor(self.cfg.aisle_centres, device=self.device)
        lane_indices = torch.randint(0, len(self.cfg.aisle_centres), (len(env_ids),), device=self.device)
        lane_y = aisle_centres[lane_indices]
        self._lane_y[env_ids] = lane_y
        root_state[:, 0] += sample_uniform(-3.80, -3.10, (len(env_ids),), self.device)
        root_state[:, 1] += lane_y + sample_uniform(-0.18, 0.18, (len(env_ids),), self.device)
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]), env_ids)
        self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos[env_ids],
                                            self.robot.data.default_joint_vel[env_ids], None, env_ids)
        self._actions[env_ids] = 0.0
        self._spin_steps[env_ids] = 0.0
        self._obstacle_stall_steps[env_ids] = 0.0
        self._previous_lidar_ranges[env_ids] = 0.0
        self._lidar_history_valid[env_ids] = False
        # Stage-one curriculum: a 1.8--3.1 m route supplies frequent success
        # signals before later long-route/obstacle fine-tuning.
        self._goal_w[env_ids, 0] = self.scene.env_origins[env_ids, 0] + sample_uniform(-1.30, -0.50, (len(env_ids),), self.device)
        self._goal_w[env_ids, 1] = self.scene.env_origins[env_ids, 1] + lane_y + sample_uniform(
            -0.28, 0.28, (len(env_ids),), self.device
        )
        self._goal_w[env_ids, 2] = 0.0
        obstacle_state = self.dynamic_obstacle.data.default_root_state[env_ids].clone()
        obstacle_state[:, :3] += self.scene.env_origins[env_ids]
        start_local_x = root_state[:, 0] - self.scene.env_origins[env_ids, 0]
        goal_local_x = self._goal_w[env_ids, 0] - self.scene.env_origins[env_ids, 0]
        route_fraction = sample_uniform(0.40, 0.72, (len(env_ids),), self.device)
        obstacle_state[:, 0] = self.scene.env_origins[env_ids, 0] + (
            start_local_x + route_fraction * (goal_local_x - start_local_x)
        )
        # Curriculum: initially leave most routes clear so PPO discovers goal
        # completion.  The remaining routes contain an in-lane moving obstacle
        # that teaches the learned policy to steer rather than simply rush.
        blocked_route = torch.rand(len(env_ids), device=self.device) < self.cfg.obstacle_probability
        self._blocked_route[env_ids] = blocked_route
        obstacle_lane_y = torch.where(blocked_route, lane_y, -lane_y)
        side = torch.where(torch.rand(len(env_ids), device=self.device) < 0.5, -1.0, 1.0)
        obstacle_center_y = obstacle_lane_y + torch.where(blocked_route, 0.48 * side, 0.0)
        self._obstacle_center_y[env_ids] = obstacle_center_y
        obstacle_state[:, 1] = self.scene.env_origins[env_ids, 1] + obstacle_center_y + sample_uniform(
            -0.10, 0.10, (len(env_ids),), self.device
        )
        self.dynamic_obstacle.write_root_pose_to_sim(obstacle_state[:, :7], env_ids)
        self._obstacle_velocity[env_ids] = 0.0
        speed = sample_uniform(0.08, 0.16, (len(env_ids),), self.device)
        direction = torch.where(torch.rand(len(env_ids), device=self.device) < 0.5, -1.0, 1.0)
        self._obstacle_velocity[env_ids, 1] = speed * direction
        self.dynamic_obstacle.write_root_velocity_to_sim(self._obstacle_velocity[env_ids], env_ids)
        self._battery[env_ids] = 1.0
        self._previous_goal_distance[env_ids] = torch.linalg.vector_norm(
            self._goal_w[env_ids, :2] - root_state[:, :2], dim=-1
        )

    def _collision_mask(self) -> torch.Tensor:
        local_position = self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2]
        x_position, y_position = local_position.unbind(dim=-1)
        rack_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for rack_y in (-2.7, 0.0, 2.7):
            rack_collision |= ((x_position.abs() <= 5.25 + self.cfg.robot_radius) &
                               ((y_position - rack_y).abs() <= 0.275 + self.cfg.robot_radius))
        wall_collision = ((x_position.abs() >= 7.0 - self.cfg.robot_radius) |
                          (y_position.abs() >= 6.0 - self.cfg.robot_radius))
        separation = torch.linalg.vector_norm(
            self.dynamic_obstacle.data.root_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=-1
        )
        dynamic_collision = separation <= self.cfg.robot_radius + 0.32
        return rack_collision | wall_collision | dynamic_collision

    def _teacher_actions(self, ranges: torch.Tensor | None = None) -> torch.Tensor:
        """Return privileged, deterministic detour actions for reward shaping.

        Ground-truth obstacle pose is available only to this simulation teacher.
        The actor never observes it: the exported network still receives only
        the 77-value goal/LiDAR/velocity/battery/delta observation.  This asymmetric
        teacher/student pattern supplies a stable demonstration signal while
        preserving the deployment contract.
        """
        if ranges is None:
            ranges = self._lidar_ranges()
        robot_position = self.robot.data.root_pos_w
        obstacle_position = self.dynamic_obstacle.data.root_pos_w
        lane_y_w = self.scene.env_origins[:, 1] + self._lane_y
        obstacle_in_lane = (obstacle_position[:, 1] - lane_y_w).abs() < 1.0
        obstacle_ahead = (
            (obstacle_position[:, 0] > robot_position[:, 0] - 0.10)
            & (obstacle_position[:, 0] < self._goal_w[:, 0] + 0.50)
        )
        detour_active = obstacle_in_lane & obstacle_ahead & (
            robot_position[:, 0] <= obstacle_position[:, 0] + 0.85
        )
        approaching = detour_active & (robot_position[:, 0] < obstacle_position[:, 0] - 0.28)
        obstacle_side = torch.where(obstacle_position[:, 1] >= lane_y_w, 1.0, -1.0)
        target = self._goal_w.clone()
        detour_x = torch.where(approaching, obstacle_position[:, 0] - 0.28, obstacle_position[:, 0] + 0.85)
        target[:, 0] = torch.where(detour_active, detour_x, target[:, 0])
        target[:, 1] = torch.where(detour_active, lane_y_w - 0.60 * obstacle_side, target[:, 1])
        target_body = quat_apply_inverse(self.robot.data.root_quat_w, target - robot_position)
        heading = torch.atan2(target_body[:, 1], target_body[:, 0])
        angular = (2.80 * heading).clamp(
            -self.cfg.max_angular_speed, self.cfg.max_angular_speed
        )
        front_ranges = ranges[:, self._front_lidar_indices]
        front_clearance, closest_local_index = front_ranges.min(dim=1)
        closest_ray_index = self._front_lidar_indices[closest_local_index]
        closest_hit_angle = self._lidar_angles[closest_ray_index]
        clearance_scale = ((front_clearance - 0.38) / 0.45).clamp(0.18, 1.0)
        heading_scale = (1.0 - heading.abs() / 0.60).clamp(0.0, 1.0)
        distance = torch.linalg.vector_norm(target_body[:, :2], dim=1)
        stopping_scale = (distance / 0.55).clamp(0.12, 1.0)
        linear = self.cfg.max_linear_speed * clearance_scale * heading_scale * stopping_scale

        # LiDAR repulsive override.  A hit at +angle (left side) produces a
        # negative lateral repulsive component and therefore a right turn;
        # the opposite applies to a right-side hit.  A perfectly centered hit
        # has no lateral component, so choose the side with more free space.
        repulsive_vector = -torch.stack(
            (torch.cos(closest_hit_angle), torch.sin(closest_hit_angle)), dim=1
        ) / (front_clearance.unsqueeze(1) + self.cfg.proximity_epsilon)
        repulsive_lateral = repulsive_vector[:, 1]
        front_angles = self._lidar_angles[self._front_lidar_indices]
        left_clearance = front_ranges[:, front_angles > 0.0].mean(dim=1)
        right_clearance = front_ranges[:, front_angles < 0.0].mean(dim=1)
        clearer_side = torch.where(
            left_clearance >= right_clearance,
            torch.ones_like(front_clearance),
            -torch.ones_like(front_clearance),
        )
        evasion_active = front_clearance < self.cfg.teacher_evasion_distance
        evasion_strength = (
            (self.cfg.teacher_evasion_distance - front_clearance)
            / self.cfg.teacher_evasion_distance
        ).clamp(0.0, 1.0)
        # Blend the nominal detour turn with the lateral component of the
        # inverse-distance repulsive vector.  Scaling by penetration into the
        # evasion zone makes this term continuous at 1.5 m and avoids the
        # angular limit cycle caused by a full-lock steering override.
        vector_turn = (
            self.cfg.teacher_repulsive_angular_gain
            * repulsive_lateral
            * evasion_strength
        )
        centered_turn = (
            clearer_side
            * self.cfg.max_angular_speed
            * self.cfg.teacher_centered_evasion_angular_fraction
            * evasion_strength
        )
        repulsive_turn = torch.where(
            repulsive_lateral.abs() > 1.0e-4,
            vector_turn,
            centered_turn,
        )
        evasive_angular = (angular + repulsive_turn).clamp(
            -self.cfg.max_angular_speed,
            self.cfg.max_angular_speed,
        )
        angular = torch.where(evasion_active, evasive_angular, angular)

        # Differential-drive action 0 maps to normalized action -1.0.  Make
        # that hard brake explicit while retaining steering authority, and
        # smoothly reduce nominal speed throughout the outer evasion zone.
        braking_scale = (
            (front_clearance - self.cfg.teacher_hard_brake_distance)
            / (self.cfg.teacher_evasion_distance - self.cfg.teacher_hard_brake_distance)
        ).clamp(0.0, 1.0)
        evasive_linear = torch.minimum(
            linear,
            self.cfg.max_linear_speed * braking_scale,
        )
        linear = torch.where(evasion_active, evasive_linear, linear)
        linear = torch.where(
            front_clearance <= self.cfg.teacher_hard_brake_distance,
            torch.zeros_like(linear),
            linear,
        )
        normalized_linear = 2.0 * linear / self.cfg.max_linear_speed - 1.0
        normalized_linear = torch.where(
            front_clearance <= self.cfg.teacher_hard_brake_distance,
            torch.full_like(normalized_linear, self.cfg.teacher_stop_linear_action),
            normalized_linear,
        )
        return torch.stack((
            normalized_linear,
            angular / self.cfg.max_angular_speed,
        ), dim=-1).clamp(-1.0, 1.0)

    def _lidar_ranges(self) -> torch.Tensor:
        """Return finite, clipped ranges for all configured horizontal rays."""
        hits = torch.linalg.vector_norm(
            self.lidar.data.ray_hits_w - self.lidar.data.pos_w.unsqueeze(1), dim=-1
        )
        return torch.nan_to_num(
            hits, nan=self.cfg.lidar_max_range, posinf=self.cfg.lidar_max_range, neginf=0.0
        ).clamp(0.0, self.cfg.lidar_max_range)
