import numpy as np
import os
import torch

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym.torch_utils import *

from isaacgymenvs.utils.torch_jit_utils import quat_mul, to_torch, tensor_clamp, quat_axis
from isaacgymenvs.tasks.base.vec_task import VecTask


@torch.jit.script
def axisangle2quat(vec, eps=1e-6):
    """
    Converts scaled axis-angle to quat.
    Args:
        vec (tensor): (..., 3) tensor where final dim is (ax,ay,az) axis-angle exponential coordinates
        eps (float): Stability value below which small values will be mapped to 0

    Returns:
        tensor: (..., 4) tensor where final dim is (x,y,z,w) vec4 float quaternion
    """
    # type: (Tensor, float) -> Tensor
    # store input shape and reshape
    input_shape = vec.shape[:-1]
    vec = vec.reshape(-1, 3)

    # Grab angle
    angle = torch.norm(vec, dim=-1, keepdim=True)

    # Create return array
    quat = torch.zeros(torch.prod(torch.tensor(input_shape)), 4, device=vec.device)
    quat[:, 3] = 1.0

    # Grab indexes where angle is not zero an convert the input to its quaternion form
    idx = angle.reshape(-1) > eps
    quat[idx, :] = torch.cat([
        vec[idx, :] * torch.sin(angle[idx, :] / 2.0) / angle[idx, :],
        torch.cos(angle[idx, :] / 2.0)
    ], dim=-1)

    # Reshape and return output
    quat = quat.reshape(list(input_shape) + [4, ])
    return quat

class Lanjiang(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        self.cfg = cfg

        self.max_episode_length = self.cfg["env"]["episodeLength"]

        self.action_scale = self.cfg["env"]["actionScale"]
        self.start_position_noise = self.cfg["env"]["startPositionNoise"]
        self.start_rotation_noise = self.cfg["env"]["startRotationNoise"]
        self.ur5_dof_noise = self.cfg["env"]["frankaDofNoise"]
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]
        self.act_moving_average = self.cfg["env"]["actionsMovingAverage"]

        # Create dicts to pass to reward function
        self.reward_settings = {
            "r_dist_scale": self.cfg["env"]["distRewardScale"],
            "r_lift_scale": self.cfg["env"]["liftRewardScale"],
            "r_align_scale": self.cfg["env"]["alignRewardScale"],
            "r_stack_scale": self.cfg["env"]["stackRewardScale"],
        }

        # Controller type
        self.control_type = self.cfg["env"]["controlType"]
        assert self.control_type in {"osc", "joint_tor"},\
            "Invalid control type specified. Must be one of: {osc, joint_tor}"

        # dimensions
        # obs include: joint_q (9) + eef_pos (3) + gripper_base_rot (4) + panel_pose (13)
        self.cfg["env"]["numObservations"] = 29
        # actions include: delta arm (j1-j6) + gripper slider
        self.cfg["env"]["numActions"] = 7

        # Values to be filled in at runtime
        self.states = {}                        # will be dict filled with relevant states to use for reward calculation
        self.num_dofs = None                    # Total number of DOFs per env
        self.actions = None                     # Current actions to be deployed
        self._init_panel_state = None
        self._panel_state = None
        self._panel_id = None

        # Tensor placeholders
        self._root_state = None             # State of root body        (n_envs, 13)
        self._dof_state = None  # State of all joints       (n_envs, n_dof)
        self._q = None  # Joint positions           (n_envs, n_dof)
        self._qd = None                     # Joint velocities          (n_envs, n_dof)
        self._rigid_body_state = None  # State of all rigid bodies             (n_envs, n_bodies, 13)
        self._contact_forces = None     # Contact forces in sim
        self._eef_state = None  # end effector state (at grasping point)
        self._eef_lf_state = None  # end effector state (at left fingertip)
        self._eef_rf_state = None  # end effector state (at left fingertip)
        self._j_eef = None  # Jacobian for end effector
        self._mm = None  # Mass matrix
        self._arm_control = None  # Tensor buffer for controlling arm
        self._gripper_control = None  # Tensor buffer for controlling gripper
        self._pos_control = None            # Position actions
        self._effort_control = None         # Torque actions
        self._ur5_effort_limits = None        # Actuator effort limits for ur5
        self._global_indices = None         # Unique indices corresponding to all envs in flattened array

        self.debug_viz = self.cfg["env"]["enableDebugVis"]

        self.up_axis = "z"
        self.up_axis_idx = 2

        super().__init__(config=self.cfg, rl_device=rl_device, sim_device=sim_device, graphics_device_id=graphics_device_id, headless=headless, virtual_screen_capture=virtual_screen_capture, force_render=force_render)

        # Kawasaki BX200x + gripper defaults: j1-j6, j6_to_gripper, slider, slidere-to-suction
        self.ur5_default_dof_pos = to_torch(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0], device=self.device
        )

        # OSC Gains
        self.kp = to_torch([150.] * 6, device=self.device)
        self.kd = 2 * torch.sqrt(self.kp)
        self.kp_null = to_torch([10.] * 6, device=self.device)
        self.kd_null = 2 * torch.sqrt(self.kp_null)
        #self.cmd_limit = None                   # filled in later

        # Reset all environments
        self.reset_idx(torch.arange(self.num_envs, device=self.device))

        # Refresh tensors
        self._refresh()

    def create_sim(self):
        self.sim_params.up_axis = gymapi.UP_AXIS_Z
        self.sim_params.gravity.x = 0
        self.sim_params.gravity.y = 0
        self.sim_params.gravity.z = -9.81
        self.sim = super().create_sim(
            self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self._create_ground_plane()
        self._create_envs(self.num_envs, self.cfg["env"]['envSpacing'], int(np.sqrt(self.num_envs)))

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        self.gym.add_ground(self.sim, plane_params)

    def _create_envs(self, num_envs, spacing, num_per_row):
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
        ur5_asset_file = "kawasaki_bx200x_description/urdf/PV_robot_URDF_0806.urdf"

        if "asset" in self.cfg["env"]:
            asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.cfg["env"]["asset"].get("assetRoot", asset_root))
            ur5_asset_file = self.cfg["env"]["asset"].get("assetFileNameRobot", ur5_asset_file)

        # load Kawasaki BX200x + gripper asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = False
        asset_options.fix_base_link = True
        asset_options.collapse_fixed_joints = True
        asset_options.disable_gravity = True
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        asset_options.use_mesh_materials = True
        ur5_asset = self.gym.load_asset(self.sim, asset_root, ur5_asset_file, asset_options)

        # gripper slider is the only actuated gripper joint
        self.actuated_dof_indices = [self.gym.find_asset_dof_index(ur5_asset, "slider")]
        self.suction_body_idx = self.gym.find_asset_rigid_body_index(ur5_asset, "suction")
        self.gripper_base_body_idx = self.gym.find_asset_rigid_body_index(ur5_asset, "gripper_base")
        self.eef_body_idx = self.gym.find_asset_rigid_body_index(ur5_asset, "kawasaki_j6")


        # Create shelf (bracket) asset
        shelf_asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
        shelf_asset_file = "bracket/bracket/bracket/urdf/bracket.urdf"
        shelf_asset_options = gymapi.AssetOptions()
        shelf_asset_options.fix_base_link = True
        shelf_asset = self.gym.load_asset(self.sim, shelf_asset_root, shelf_asset_file, shelf_asset_options)

        # Create panel asset (操作物体板子)
        panel_asset_file = "bracket/panel/urdf/panel.urdf"
        panel_asset_options = gymapi.AssetOptions()
        panel_asset = self.gym.load_asset(self.sim, shelf_asset_root, panel_asset_file, panel_asset_options)

        self.num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        self.num_ur5_dofs = self.gym.get_asset_dof_count(ur5_asset)

        print("num robot bodies: ", self.num_ur5_bodies)
        print("num robot dofs: ", self.num_ur5_dofs)
        
        # set robot dof properties from URDF
        ur5_dof_props = self.gym.get_asset_dof_properties(ur5_asset)
        self.hand_dof_lower_limits = []
        self.hand_dof_upper_limits = []
        self._ur5_effort_limits = []

        arm_dof_stiffness_list = [400, 400, 400, 400, 400, 400]
        arm_dof_damping_list = [50, 50, 50, 50, 50, 50]
        passive_dof_stiffness_list = [1000, 1000]
        passive_dof_damping_list = [100, 100]
        gripper_dof_stiffness = 800
        gripper_dof_damping = 40

        passive_dof_indices = [
            self.gym.find_asset_dof_index(ur5_asset, "j6_to_gripper"),
            self.gym.find_asset_dof_index(ur5_asset, "slidere-to-suction"),
        ]
        slider_dof_index = self.gym.find_asset_dof_index(ur5_asset, "slider")

        for i in range(self.num_ur5_dofs):
            self.hand_dof_lower_limits.append(ur5_dof_props['lower'][i])
            self.hand_dof_upper_limits.append(ur5_dof_props['upper'][i])
            self._ur5_effort_limits.append(ur5_dof_props['effort'][i])
            ur5_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS

            if i < 6:
                ur5_dof_props['stiffness'][i] = arm_dof_stiffness_list[i]
                ur5_dof_props['damping'][i] = arm_dof_damping_list[i]
            elif i == slider_dof_index:
                ur5_dof_props['stiffness'][i] = gripper_dof_stiffness
                ur5_dof_props['damping'][i] = gripper_dof_damping
            elif i in passive_dof_indices:
                passive_idx = passive_dof_indices.index(i)
                ur5_dof_props['stiffness'][i] = passive_dof_stiffness_list[passive_idx]
                ur5_dof_props['damping'][i] = passive_dof_damping_list[passive_idx]

        self.actuated_dof_indices = to_torch(self.actuated_dof_indices, dtype=torch.long, device=self.device)
        self.hand_dof_lower_limits = to_torch(self.hand_dof_lower_limits, device=self.device)
        self.hand_dof_upper_limits = to_torch(self.hand_dof_upper_limits, device=self.device)
        self._ur5_effort_limits = to_torch(self._ur5_effort_limits, device=self.device)
        self.ur5_dof_speed_scales = torch.ones_like(self.hand_dof_lower_limits)
        
        # Define start pose for Kawasaki robot (URDF already contains base offset)
        #m1
        ur5_start_pose = gymapi.Transform()
        ur5_start_pose.p = gymapi.Vec3(-0.8, 1.0, 1.8)
        ur5_start_pose.r = gymapi.Quat().from_euler_zyx(0.0, 0.0, 0.0)

        # Define start pose for shelf
        shelf_start_pose = gymapi.Transform()
        shelf_start_pose.p = gymapi.Vec3(-0.3, 0.0, 0.0)
        shelf_start_pose.r = gymapi.Quat(0.0, 0.0, 0.707, 0.707)

        # Define start pose for panel
        panel_start_pose = gymapi.Transform()
        panel_start_pose.p = gymapi.Vec3(1.0, 0.0, 0.0)
        panel_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        self.panel_start_height = 1.052

        # compute aggregate size
        num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        num_ur5_shapes = self.gym.get_asset_rigid_shape_count(ur5_asset)
        num_shelf_bodies = self.gym.get_asset_rigid_body_count(shelf_asset)
        num_shelf_shapes = self.gym.get_asset_rigid_shape_count(shelf_asset)
        num_panel_bodies = self.gym.get_asset_rigid_body_count(panel_asset)
        num_panel_shapes = self.gym.get_asset_rigid_shape_count(panel_asset)
        max_agg_bodies = num_ur5_bodies + num_shelf_bodies + num_panel_bodies + 2
        max_agg_shapes = num_ur5_shapes + num_shelf_shapes + num_panel_shapes + 2

        self.ur5s = []
        self.envs = []

        self.ur5_indices = []

        self.hand_rigid_body_indices = []
        self.gripper_base_body_indices = []

        # Create environments
        for i in range(self.num_envs):
            # create env instance
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)

            # Create actors and define aggregate group appropriately depending on setting
            # NOTE: ur5 should ALWAYS be loaded first in sim!
            if self.aggregate_mode >= 3:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create Kawasaki robot
            # Potentially randomize start pose
            # collision_filter=1 disables self-collision within the robot; still collides with other actors in the same group
            ur5_actor = self.gym.create_actor(env_ptr, ur5_asset, ur5_start_pose, "kawasaki", i, 1, 0)
            self.gym.set_actor_dof_properties(env_ptr, ur5_actor, ur5_dof_props)

            hand_rigid_body_idx = self.gym.get_actor_rigid_body_index(
                env_ptr, ur5_actor, self.suction_body_idx, gymapi.DOMAIN_SIM)
            self.hand_rigid_body_indices.append(hand_rigid_body_idx)
            gripper_base_body_idx = self.gym.get_actor_rigid_body_index(
                env_ptr, ur5_actor, self.gripper_base_body_idx, gymapi.DOMAIN_SIM)
            self.gripper_base_body_indices.append(gripper_base_body_idx)

            if self.aggregate_mode == 2:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create shelf (bracket)
            self.gym.create_actor(env_ptr, shelf_asset, shelf_start_pose, "shelf", i, 1, 0)

            if self.aggregate_mode == 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create panel
            self._panel_id = self.gym.create_actor(env_ptr, panel_asset, panel_start_pose, "panel", i, 2, 0)
            panel_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, self._panel_id)
            for shape_prop in panel_shape_props:
                shape_prop.friction = 1.0
            self.gym.set_actor_rigid_shape_properties(env_ptr, self._panel_id, panel_shape_props)

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            # Store the created env pointers
            self.envs.append(env_ptr)
            self.ur5s.append(ur5_actor)

        # Setup init state buffer
        self._init_panel_state = torch.zeros(self.num_envs, 13, device=self.device)
        self.hand_rigid_body_indices = to_torch(self.hand_rigid_body_indices, dtype=torch.long, device=self.device)
        self.gripper_base_body_indices = to_torch(self.gripper_base_body_indices, dtype=torch.long, device=self.device)

        # Setup data
        self.init_data()

    def init_data(self):
        # Setup sim handles
        env_ptr = self.envs[0]
        ur5_handle = 0

        # Get total DOFs
        self.num_dofs = self.gym.get_sim_dof_count(self.sim) // self.num_envs

        self.prev_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)

        # Setup tensor buffers
        _actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        _dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        _rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self._root_state = gymtorch.wrap_tensor(_actor_root_state_tensor).view(self.num_envs, -1, 13)
        self._dof_state = gymtorch.wrap_tensor(_dof_state_tensor).view(self.num_envs, -1, 2)
        self._rigid_body_state = gymtorch.wrap_tensor(_rigid_body_state_tensor)
        self._q = self._dof_state[..., 0]
        self._qd = self._dof_state[..., 1]

        _jacobian = self.gym.acquire_jacobian_tensor(self.sim, "kawasaki")
        jacobian = gymtorch.wrap_tensor(_jacobian)
        # EEF Jacobian at kawasaki_j6, using arm joints j1-j6
        self._j_eef = jacobian[:, self.eef_body_idx, :, :6]
        _massmatrix = self.gym.acquire_mass_matrix_tensor(self.sim, "kawasaki")
        mm = gymtorch.wrap_tensor(_massmatrix)
        self._mm = mm[:, :6, :6]
        self._panel_state = self._root_state[:, self._panel_id, :]

        # Initialize actions
        self._pos_control = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self._effort_control = torch.zeros_like(self._pos_control)

        # Initialize indices: actor 0 = robot, actor 1 = shelf, actor 2 = panel
        self._global_indices = torch.arange(self.num_envs * 3, dtype=torch.int32,
                                           device=self.device).view(self.num_envs, -1)

    def _update_states(self):
        self.eef_pos = self._rigid_body_state[self.hand_rigid_body_indices, 0:3]
        self.hand_base_rot = self._rigid_body_state[self.gripper_base_body_indices, 3:7]

        self.states.update({
            "q": self._q[:, :self.num_ur5_dofs],
            "eef_pos": self.eef_pos[:, :],
            "hand_base_rot": self.hand_base_rot[:, :],
            "panel_pos": self._panel_state[:, :3],
            "panel_quat": self._panel_state[:, 3:7],
            "panel_linvel": self._panel_state[:, 7:10],
            "panel_angvel": self._panel_state[:, 10:13],
        })

    def _refresh(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.gym.refresh_jacobian_tensors(self.sim)
        self.gym.refresh_mass_matrix_tensors(self.sim)

        # Refresh states
        self._update_states()

    def compute_reward(self, actions):
        self.rew_buf[:], self.reset_buf[:] = compute_ur5_reward(
            self.reset_buf, self.progress_buf, self.actions, self.states, self.reward_settings, self.max_episode_length
        )

    def compute_observations(self):
        self._refresh()
        obs = ["q", "eef_pos", "hand_base_rot", "panel_linvel", "panel_angvel", "panel_pos", "panel_quat"]
        self.obs_buf = torch.cat([self.states[ob] for ob in obs], dim=-1)
        maxs = {ob: torch.max(self.states[ob]).item() for ob in obs}
        return self.obs_buf

    def reset_idx(self, env_ids):
        env_ids = env_ids.to(dtype=torch.int32)

        # Reset agent
        reset_noise = torch.rand((len(env_ids), self.num_ur5_dofs), device=self.device)
        pos = tensor_clamp(
            self.ur5_default_dof_pos.unsqueeze(0) +
            self.ur5_dof_noise * 0.5 * (reset_noise - 0.5),
            self.hand_dof_lower_limits.unsqueeze(0), self.hand_dof_upper_limits.unsqueeze(0))

        self.prev_targets[env_ids, :self.num_ur5_dofs] = pos
        self.cur_targets[env_ids, :self.num_ur5_dofs] = pos

        # Overwrite passive / gripper init pos (no noise since these are position controlled)
        pos[:, 6:] = self.ur5_default_dof_pos[6:]

        # Reset the internal obs accordingly
        self._q[env_ids, :self.num_ur5_dofs] = pos
        self._qd[env_ids, :self.num_ur5_dofs] = 0.0

        # Set any position control to the current position, and any vel / effort control to be 0
        # NOTE: Task takes care of actually propagating these controls in sim using the SimActions API
        self._pos_control[env_ids, :self.num_ur5_dofs] = pos
        self._effort_control[env_ids, :self.num_ur5_dofs] = 0.0

        # Deploy updates
        multi_env_ids_int32 = self._global_indices[env_ids, 0].flatten()
        self.gym.set_dof_position_target_tensor_indexed(self.sim,
                                                        gymtorch.unwrap_tensor(self._pos_control),
                                                        gymtorch.unwrap_tensor(multi_env_ids_int32),
                                                        len(multi_env_ids_int32))
        self.gym.set_dof_actuation_force_tensor_indexed(self.sim,
                                                        gymtorch.unwrap_tensor(self._effort_control),
                                                        gymtorch.unwrap_tensor(multi_env_ids_int32),
                                                        len(multi_env_ids_int32))
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self._dof_state),
                                              gymtorch.unwrap_tensor(multi_env_ids_int32),
                                              len(multi_env_ids_int32))

        # Reset panel pose
        rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids), 7), device=self.device)
        self._init_panel_state[env_ids, 0] = rand_floats[:, 0] * 0.015 - 0.27
        self._init_panel_state[env_ids, 1] = rand_floats[:, 1] * 0.15 - 0.2
        self._init_panel_state[env_ids, 2] = self.panel_start_height
        self._init_panel_state[env_ids, 3] = -0.5
        self._init_panel_state[env_ids, 4] = -0.5
        self._init_panel_state[env_ids, 5] = 0.5
        self._init_panel_state[env_ids, 6] = 0.5
        self._init_panel_state[env_ids, 7:10] = 0
        self._init_panel_state[env_ids, 10:13] = 0
        self._panel_state[env_ids] = self._init_panel_state[env_ids].clone()

        multi_env_ids_panel_int32 = self._global_indices[env_ids, 2].flatten()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state),
            gymtorch.unwrap_tensor(multi_env_ids_panel_int32), len(multi_env_ids_panel_int32))

        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.obs_buf[env_ids] = 0

    def _compute_osc_torques(self, dpose):
        # Solve for Operational Space Control # Paper: khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf
        # Helpful resource: studywolf.wordpress.com/2013/09/17/robot-control-4-operation-space-control/
        q, qd = self._q[:, :6], self._qd[:, :6]
        device = self.device
        mm_inv = torch.inverse(self._mm)         # .to('cpu')).to(device)
        m_eef_inv = self._j_eef @ mm_inv @ torch.transpose(self._j_eef, 1, 2)
        m_eef = torch.inverse(m_eef_inv)

        # Transform our cartesian action `dpose` into joint torques `u`
        u = torch.transpose(self._j_eef, 1, 2) @ m_eef @ (
                self.kp * dpose - self.kd * self.states["eef_vel"]).unsqueeze(-1)

        # Nullspace control torques `u_null` prevents large changes in joint configuration
        # They are added into the nullspace of OSC so that the end effector orientation remains constant
        # roboticsproceedings.org/rss07/p31.pdf
        j_eef_inv = m_eef @ self._j_eef @ mm_inv
        u_null = self.kd_null * -qd + self.kp_null * (
                (self.ur5_default_dof_pos[:6] - q + np.pi) % (2 * np.pi) - np.pi)
        u_null = self._mm @ u_null.unsqueeze(-1)
        u += (torch.eye(6, device=self.device).unsqueeze(0) - torch.transpose(self._j_eef, 1, 2) @ j_eef_inv) @ u_null

        # Clip the values to be within valid effort range
        u = tensor_clamp(u.squeeze(-1),
                         -self._ur5_effort_limits[:6].unsqueeze(0), self._ur5_effort_limits[:6].unsqueeze(0))

        return u


    def pre_physics_step(self, actions):
        #m9
        self.actions = actions.clone().to(self.device)
        # arm
        # Split arm and gripper command
        EE_arm, u_gripper = self.actions[:, :6], self.actions[:, 6]

        # Control arm (scale value first)
        # pos_err = (EE_arm[:, :3] - self.hand_base_pos)
        # rot_err = orientation_error(quat_from_euler_xyz(EE_arm[:, 3], EE_arm[:, 4], EE_arm[:, 5]), self.states["hand_base_rot"])
        # dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)

        # u_arm = control_ik(
        #     self._j_eef,
        #     self.device,
        #     dpose,
        #     self.num_envs,
        # )

        dpose = EE_arm.unsqueeze(-1) * self.dt * 4
        u_arm = control_ik(
            self._j_eef,
            self.device,
            dpose,
            self.num_envs,
        )
        self.cur_targets[:, :6] = self._q[:, :6] + u_arm
        
        # hands
        #align_debug################################注掉以下
        self.cur_targets[:, self.actuated_dof_indices] = scale(
            u_gripper,
            self.hand_dof_lower_limits[self.actuated_dof_indices],
            self.hand_dof_upper_limits[self.actuated_dof_indices])
        
        self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
            self.cur_targets[:, self.actuated_dof_indices], 
            self.hand_dof_lower_limits[self.actuated_dof_indices], 
            self.hand_dof_upper_limits[self.actuated_dof_indices])
        
        ###################################################

        self.prev_targets[:, :] = self.cur_targets[:, :].clone()
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.cur_targets))

    def post_physics_step(self):
        self.progress_buf += 1
        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(env_ids) > 0:
            self.reset_idx(env_ids)

        self.compute_observations()
        self.compute_reward(self.actions)

        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)


    def add_debug_lines(self, env, pos, rot, line_width=1):
        posx = (pos + quat_apply(rot, to_torch([1, 0, 0], device=self.device) * 0.2)).cpu().numpy()
        posy = (pos + quat_apply(rot, to_torch([0, 1, 0], device=self.device) * 0.2)).cpu().numpy()
        posz = (pos + quat_apply(rot, to_torch([0, 0, 1], device=self.device) * 0.2)).cpu().numpy()

        p0 = pos.cpu().numpy()
        self.gym.add_lines(
            self.viewer,
            env,
            line_width,
            [p0[0], p0[1], p0[2], posx[0], posx[1], posx[2]],
            [0.85, 0.1, 0.1],
        )
        self.gym.add_lines(
            self.viewer,
            env,
            line_width,
            [p0[0], p0[1], p0[2], posy[0], posy[1], posy[2]],
            [0.1, 0.85, 0.1],
        )
        self.gym.add_lines(
            self.viewer,
            env,
            line_width,
            [p0[0], p0[1], p0[2], posz[0], posz[1], posz[2]],
            [0.1, 0.1, 0.85],
        )

#####################################################################
###=========================jit functions=========================###
#####################################################################


#@torch.jit.script
def compute_ur5_reward(
    reset_buf, progress_buf, actions, states, reward_settings, max_episode_length
):
    fall_penalty = torch.where(states["panel_pos"][:, 2] < 0.6, 1, 0)

    quat_diff = quat_mul(states["hand_base_rot"], quat_conjugate(states["panel_quat"]))
    rot_dist = 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))

    eef_pos = states["eef_pos"]
    grasp_dist = torch.norm(states["panel_pos"] - eef_pos, p=2, dim=-1)
    height_align = torch.abs(eef_pos[:, 2] - states["panel_pos"][:, 2])
    grasp_plate = grasp_dist + height_align

    pregrasp_reward = torch.exp(-0.1 * rot_dist - 2 * grasp_plate)
    lift_flag = torch.where(eef_pos[:, 0] < states["panel_pos"][:, 0], 1, 0)
    lift_reward = torch.exp(-20 * grasp_dist)
    rewards = pregrasp_reward + lift_flag * lift_reward

    reset_buf = torch.where(fall_penalty > 0, torch.ones_like(reset_buf), reset_buf)
    reset_buf = torch.where((progress_buf >= max_episode_length - 1), torch.ones_like(reset_buf), reset_buf)
    return rewards, reset_buf


def compute_distance_features(object_vertices, hand_link_positions):
    # 提取可抓握部分的顶点
    graspable_vertices = object_vertices[:, :, :]  # (B, G, 3)
    
    # 获取 batch size 和 link 数量
    B, L, _ = hand_link_positions.shape
    _, G, _ = graspable_vertices.shape
    
    # 扩展维度以进行广播
    hand_link_positions_expanded = hand_link_positions.unsqueeze(2)  # (B, L, 1, 3)
    graspable_vertices_expanded = graspable_vertices.unsqueeze(1)  # (B, 1, G, 3)
    
    # 计算每个 hand link 到每个 graspable vertex 的距离
    distances = torch.norm(hand_link_positions_expanded - graspable_vertices_expanded, dim=-1)  # (B, L, G)
    
    # 查找最近的 graspable vertex
    min_distances, min_indices = torch.min(distances, dim=-1)  # (B, L)
    
    # 获取最小距离对应的顶点坐标
    closest_vertices = torch.gather(graspable_vertices, 1, min_indices.unsqueeze(-1).expand(-1, -1, 3))  # (B, L, 3)
    # print("closest_vertices: ", closest_vertices[0, 0, :])

    # 计算差向量
    difference_vectors = hand_link_positions - closest_vertices  # (B, L, 3)
    
    return difference_vectors, hand_link_positions, closest_vertices

#@torch.jit.script
def orientation_error(desired, current):
    cc = quat_conjugate(current)
    q_r = quat_mul(desired, cc)
    return q_r[:, 0:3] * torch.sign(q_r[:, 3]).unsqueeze(-1)

def control_ik(j_eef, device: str, dpose, num_envs):
    # Set controller parameters
    # IK params
    damping = 0.05
    # solve damped least squares
    j_eef_T = torch.transpose(j_eef, 1, 2)
    lmbda = torch.eye(6, device=device) * (damping**2)
    u = (j_eef_T @ torch.inverse(j_eef @ j_eef_T + lmbda) @ dpose).view(num_envs, -1)
    return u

def plate_point_dis(n, p0, p):
    # n：法向量 Tensor(batch, 3)；p0：平面上点坐标 Tensor(batch, 3)；p：点坐标 Tensor(batch, 3)
    # 平面方程A(x-x0) + B(y-y0) + C(z-z0) = 0
    A = n[:, 0]
    B = n[:, 1]
    C = n[:, 2]
    # D = - A * p0[:, 0] - B * p0[:, 1] - C * p0[:, 2]
    # 点到平面的距离
    m = A * (p[:, 0] - p0[:, 0]) + B * (p[:, 1] - p0[:, 1]) + C * (p[:, 2] - p0[:, 2])
    return m / C
