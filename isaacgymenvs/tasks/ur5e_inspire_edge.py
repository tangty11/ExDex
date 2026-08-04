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

class Ur5eInspireEdge(VecTask):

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
        #m8
        # obs include: joint_q (18) + fingertip_pos (5*3) + hand_base_rot (4) + object_pose (13)
        self.cfg["env"]["numObservations"] = 50
        # actions include: delta arm(shoulder_link, upper_arm_link, forearm_link, wrist_1_link, wrist_2_link, wrist_3_link) + delta hand (R_index_MCP_joint, R_middle_MCP_joint, R_ring_MCP_joint, R_pinky_MCP_joint, R_thumb_MCP_joint2, R_thumb_MCP_joint1)
        self.cfg["env"]["numActions"] = 12

        # Values to be filled in at runtime
        self.states = {}                        # will be dict filled with relevant states to use for reward calculation
        self.num_dofs = None                    # Total number of DOFs per env
        self.actions = None                     # Current actions to be deployed
        self._init_cubeA_state = None           # Initial state of cubeA for the current env
        self._cubeA_state = None                # Current state of cubeA for the current env
        self._cubeA_id = None                   # Actor ID corresponding to cubeA for a given env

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

        # Franka defaults
        self.ur5_default_dof_pos = to_torch(
            [1.3017, 0.0649, -0.5707, 0.4070, 1.3751, 1.8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], device=self.device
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
        ur5_asset_file = "mjcf/arm_hand/ur5e_inspire_mjmodel.xml"

        if "asset" in self.cfg["env"]:
            asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.cfg["env"]["asset"].get("assetRoot", asset_root))
            # ur5_asset_file = self.cfg["env"]["asset"].get("assetFileNameFranka", ur5_asset_file)

        # load ur5 asset
        asset_options = gymapi.AssetOptions()
        asset_options.flip_visual_attachments = True
        asset_options.fix_base_link = True
        asset_options.collapse_fixed_joints = True
        asset_options.disable_gravity = True
        asset_options.thickness = 0.001
        asset_options.angular_damping = 0.01
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_EFFORT
        asset_options.use_mesh_materials = True
        ur5_asset = self.gym.load_asset(self.sim, asset_root, ur5_asset_file, asset_options)

        self.num_hand_actuators = self.gym.get_asset_actuator_count(ur5_asset)
        self.num_hand_tendons = self.gym.get_asset_tendon_count(ur5_asset)

        # tendon set up
        limit_stiffness = 30
        t_damping = 0.1
        relevant_tendons = ["index_tendon", "middle_tendon", "ring_tendon", "pinky_tendon", "thumb_tendon_1"]
        tendon_props = self.gym.get_asset_tendon_properties(ur5_asset)

        for i in range(self.num_hand_tendons):
            for rt in relevant_tendons:
                if self.gym.get_asset_tendon_name(ur5_asset, i) == rt:
                    tendon_props[i].limit_stiffness = limit_stiffness
                    tendon_props[i].damping = t_damping
        self.gym.set_asset_tendon_properties(ur5_asset, tendon_props)

        actuated_dof_names = [self.gym.get_asset_actuator_joint_name(ur5_asset, i) for i in range(self.num_hand_actuators)]
        # >>> print(actuated_dof_names)
        # R_index_MCP_joint', 'R_middle_MCP_joint', 'R_ring_MCP_joint', 'R_pinky_MCP_joint', 'R_thumb_MCP_joint2', 'R_thumb_MCP_joint1
        self.actuated_dof_indices = [self.gym.find_asset_dof_index(ur5_asset, name) for name in actuated_dof_names]


        # Create table asset
        table_pos = [0.1, 0.7, 1.0]
        table_thickness = 0.05
        table_opts = gymapi.AssetOptions()
        table_opts.fix_base_link = True
        table_asset = self.gym.create_box(self.sim, *[0.8, 2.0, table_thickness], table_opts)

        # Create shelf asset
        shelf_asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
        shelf_asset_file = "urdf/shelf/workspace.urdf"
        shelf_asset_options = gymapi.AssetOptions()
        shelf_asset_options.fix_base_link = True
        shelf_asset = self.gym.load_asset(self.sim, shelf_asset_root, shelf_asset_file, shelf_asset_options)
        
        # Create cubeA asset
        self.is_training_set = True

        cubeA_color = gymapi.Vec3(0.6, 0.1, 0.0)
        self.file_paths = []
        asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
        if self.is_training_set:
            asset_file = "urdf/objects/training_set"
        else:
            asset_file = "urdf/objects/test_set"
        unidexgrasp_directory = os.path.join(asset_root, asset_file)
        # Walk through the directory's direct subdirectories
        for subdir in os.listdir(unidexgrasp_directory):
            subdir_path = os.path.join(unidexgrasp_directory, subdir)
            if os.path.isdir(subdir_path):
                for root, _, files in os.walk(subdir_path):
                    for file in files:
                        if file.endswith('.urdf'):
                            # Construct file path
                            file_path = os.path.join(root, file)                                
                            self.file_paths.append(file_path)

        self.object_asset_list = []
        for i, used_objects_file in enumerate(self.file_paths):
            object_asset_file = used_objects_file.split("assets/")[1]
            object_asset_options = gymapi.AssetOptions()
            self.object_asset = self.gym.load_asset(
                self.sim, asset_root, object_asset_file, object_asset_options
            )

            self.object_asset_list.append(self.object_asset)

        self.num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        self.num_ur5_dofs = self.gym.get_asset_dof_count(ur5_asset)

        print("num ur5 bodies: ", self.num_ur5_bodies)
        print("num ur5 dofs: ", self.num_ur5_dofs)
        
        # set ur5 dof properties
        ur5_dof_props = self.gym.get_asset_dof_properties(ur5_asset)
        self.hand_dof_lower_limits = []
        self.hand_dof_upper_limits = []
        self._ur5_effort_limits = []
        
        hand_dof_lower_limits_list = [-6.28, -6.28, -6.28, -6.28, -6.28, -6.28]
        hand_dof_upper_limits_list = [6.28, 6.28, 6.28, 6.28, 6.28, 6.28]

        ur5_dof_stiffness_list = [400, 400, 400, 400, 400, 400]
        ur5_dof_damping_list = [50, 50, 50, 50, 50, 50]
        ur5_dof_effort_list = [100, 100, 100, 100, 100, 100]
        ur5_dof_velocity_list = [4, 4, 4, 4, 4, 4]

        for i in range(self.num_ur5_dofs):
            if i < 6:
                self.hand_dof_lower_limits.append(hand_dof_lower_limits_list[i])
                self.hand_dof_upper_limits.append(hand_dof_upper_limits_list[i])
            else:
                self.hand_dof_lower_limits.append(ur5_dof_props['lower'][i])
                self.hand_dof_upper_limits.append(ur5_dof_props['upper'][i])
            
            self._ur5_effort_limits.append(ur5_dof_props['effort'][i])
            ur5_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            if i < 6:
                ur5_dof_props['stiffness'][i] = ur5_dof_stiffness_list[i]
                ur5_dof_props['effort'][i] = ur5_dof_effort_list[i]
                ur5_dof_props['damping'][i] = ur5_dof_damping_list[i]
                ur5_dof_props['velocity'][i] = ur5_dof_velocity_list[i]

        self.actuated_dof_indices = to_torch(self.actuated_dof_indices, dtype=torch.long, device=self.device)
        self.hand_dof_lower_limits = to_torch(self.hand_dof_lower_limits, device=self.device)
        self.hand_dof_upper_limits = to_torch(self.hand_dof_upper_limits, device=self.device)
        self._ur5_effort_limits = to_torch(self._ur5_effort_limits, device=self.device)
        self.ur5_dof_speed_scales = torch.ones_like(self.hand_dof_lower_limits)
        
        # Define start pose for ur5
        ur5_start_pose = gymapi.Transform()
        ur5_start_pose.p = gymapi.Vec3(-0.8, -0.18-0.0255+0.5, 1.768-0.0255)
        ur5_start_pose.r = gymapi.Quat().from_euler_zyx(-2.3562, 0.0, 3.1416)

        # Define start pose for table
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(*table_pos)
        table_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        self._table_surface_pos = np.array(table_pos) + np.array([0, 0, table_thickness / 2])
        self.reward_settings["table_height"] = self._table_surface_pos[2]

        # Define start pose for shelf
        shelf_start_pose = gymapi.Transform()
        shelf_start_pose.p = gymapi.Vec3(-0.6, -0.41+0.5, 0.355)
        shelf_start_pose.r = gymapi.Quat(0.0, 0.0, 0.707, 0.707)

        # Define start pose for cubes (doesn't really matter since they're get overridden during reset() anyways)
        cubeA_start_pose = gymapi.Transform()
        cubeA_start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
        cubeA_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # # create box asset
        # box_assets = []
        # box_start_poses = []

        # box_thin = 0.02
        # # box_xyz = [0.343, 0.279, 0.127]
        # box_xyz = [0.8, 0.8, 0.3]
        # box_offset = [0.1, 0.0, 0.2]

        # box_asset_options = gymapi.AssetOptions()
        # box_asset_options.disable_gravity = False
        # box_asset_options.fix_base_link = True
        # box_asset_options.flip_visual_attachments = True
        # box_asset_options.collapse_fixed_joints = True
        # box_asset_options.disable_gravity = True
        # box_asset_options.thickness = 0.001

        # box_left_asset = self.gym.create_box(self.sim, box_xyz[0], box_thin, box_xyz[2], table_opts)
        # box_right_asset = self.gym.create_box(self.sim, box_xyz[0], box_thin, box_xyz[2], table_opts)
        # box_former_asset = self.gym.create_box(self.sim, box_thin, box_xyz[1], box_xyz[2], table_opts)
        # box_after_asset = self.gym.create_box(self.sim, box_thin, box_xyz[1], box_xyz[2], table_opts)

        # box_bottom_start_pose = gymapi.Transform()
        # box_bottom_start_pose.p = gymapi.Vec3(0.0 + box_offset[0], 0.0 + box_offset[1], 0.6 + (box_thin) / 2)
        # box_left_start_pose = gymapi.Transform()
        # box_left_start_pose.p = gymapi.Vec3(0.0 + box_offset[0], (box_xyz[1] - box_thin) / 2 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        # box_right_start_pose = gymapi.Transform()
        # box_right_start_pose.p = gymapi.Vec3(0.0 + box_offset[0], -(box_xyz[1] - box_thin) / 2 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        # box_former_start_pose = gymapi.Transform()
        # box_former_start_pose.p = gymapi.Vec3((box_xyz[0] - box_thin) / 2 + box_offset[0], 0.0 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        # box_after_start_pose = gymapi.Transform()
        # box_after_start_pose.p = gymapi.Vec3(-(box_xyz[0] - box_thin) / 2 + box_offset[0], 0.0 + box_offset[1], 1.0 + (box_xyz[2]) / 2)

        # # box_assets.append(box_bottom_asset)
        # box_assets.append(box_left_asset)
        # box_assets.append(box_right_asset)
        # box_assets.append(box_former_asset)
        # # box_assets.append(box_after_asset)
        # # box_start_poses.append(box_bottom_start_pose)
        # box_start_poses.append(box_left_start_pose)
        # box_start_poses.append(box_right_start_pose)
        # box_start_poses.append(box_former_start_pose)
        # # box_start_poses.append(box_after_start_pose)

        # compute aggregate size
        num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        num_ur5_shapes = self.gym.get_asset_rigid_shape_count(ur5_asset)
        max_agg_bodies = num_ur5_bodies + 6     # 1 for table, table stand, cubeA
        max_agg_shapes = num_ur5_shapes + 6     # 1 for table, table stand, cubeA

        self.ur5s = []
        self.envs = []

        self.ur5_indices = []
        self.object_indices = []

        self.hand_rigid_body_indices = []

        self.obj_start_height_list = []
        self.obj_dic = {"keyboard": 1.034, "scissor": 1.042, "tuna_fish_can": 1.064, "book": 1.049, "ipad": 1.039, "pizza_box": 1.04, "cap": 1.067, "pudding_box": 1.068, "plate": 1.042, "cracker_box": 1.065, "police_cap": 1.06, "bag": 1.053, "salt": 1.045, "haoyou": 1.054, "quduoduo": 1.067, "fishjar": 1.052, "fuluola": 1.049, "milk": 1.065, "doubanjiang": 1.055, "longxufensi": 1.056}
        if self.is_training_set:
            training_set_height = [1.052 for i in range(64)]
            training_set_height.extend([1.037, 1.04, 1.042, 1.045, 1.047, 1.05, 1.037, 1.04, 1.042, 1.045, 1.047, 1.05])
            self.obj_start_height = to_torch(training_set_height, device=self.device)
        else:
            self.obj_start_height = to_torch([self.obj_dic["keyboard"], self.obj_dic["book"], self.obj_dic["ipad"], self.obj_dic["tuna_fish_can"], self.obj_dic["plate"], self.obj_dic["cracker_box"], self.obj_dic["pizza_box"], self.obj_dic["salt"], self.obj_dic["haoyou"], self.obj_dic["quduoduo"], self.obj_dic["fishjar"], self.obj_dic["fuluola"], self.obj_dic["milk"], self.obj_dic["pudding_box"], self.obj_dic["bag"]], device=self.device)

        # Create environments
        for i in range(self.num_envs):
            # create env instance
            env_ptr = self.gym.create_env(self.sim, lower, upper, num_per_row)

            # Create actors and define aggregate group appropriately depending on setting
            # NOTE: ur5 should ALWAYS be loaded first in sim!
            if self.aggregate_mode >= 3:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create ur5
            # Potentially randomize start pose
            ur5_actor = self.gym.create_actor(env_ptr, ur5_asset, ur5_start_pose, "ur5", i, 0, 0)       #align_debug注掉  
            self.gym.set_actor_dof_properties(env_ptr, ur5_actor, ur5_dof_props)

            hand_rigid_body_idx = self.gym.get_actor_rigid_body_index(env_ptr, ur5_actor, 0, gymapi.DOMAIN_SIM)
            self.hand_rigid_body_indices.append(hand_rigid_body_idx)

            if self.aggregate_mode == 2:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create table
            table_actor = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, 1, 0)
            
            # Create shelf
            shelf_actor = self.gym.create_actor(env_ptr, shelf_asset, shelf_start_pose, "shelf", i, 3, 0)
            
            # change friction of table
            table_shape_props = self.gym.get_actor_rigid_shape_properties(
                env_ptr, table_actor)
            for k in range(len(table_shape_props)):
                table_shape_props[k].friction = 0.7
            self.gym.set_actor_rigid_shape_properties(env_ptr, table_actor,
                                                    table_shape_props)


            if self.aggregate_mode == 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create cubes
            obj_i = i % len(self.file_paths)
            self.obj_start_height_list.append(self.obj_start_height[obj_i])

            self._cubeA_id = self.gym.create_actor(env_ptr, self.object_asset_list[obj_i], cubeA_start_pose, "cubeA", i, 2, 0)
            body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
            for body_prop in body_props:
                body_prop.mass *= 1.0
            self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, body_props)

            # change friction of cube
            object_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, self._cubeA_id)
            for object_shape_prop in object_shape_props:
                object_shape_prop.friction = 1.0
            self.gym.set_actor_rigid_shape_properties(env_ptr, self._cubeA_id, object_shape_props)

            # change mass of cube
            if self.is_training_set: 
                object_body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
                for object_body_prop in object_body_props:
                    object_body_prop.mass = 0.4
                self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, object_body_props)
                
                # Set colors
                self.gym.set_rigid_body_color(env_ptr, self._cubeA_id, 0, gymapi.MESH_VISUAL, cubeA_color)
        
            # Create boxes
            # for box_i, box_asset in enumerate(box_assets):
            #     box_handle = self.gym.create_actor(env_ptr, box_asset, box_start_poses[box_i], "box_{}".format(box_i), i, 5+box_i, 0)
            #     self.gym.set_rigid_body_color(env_ptr, box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1., 1., 1))

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            # Store the created env pointers
            self.envs.append(env_ptr)
            self.ur5s.append(ur5_actor)

        # Setup init state buffer
        self._init_cubeA_state = torch.zeros(self.num_envs, 13, device=self.device)
        self.hand_rigid_body_indices = to_torch(self.hand_rigid_body_indices, dtype=torch.long, device=self.device)
        self.obj_start_height_list = to_torch(self.obj_start_height_list, device=self.device)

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

        _jacobian = self.gym.acquire_jacobian_tensor(self.sim, "ur5")
        jacobian = gymtorch.wrap_tensor(_jacobian)
        # >>> print(self.gym.get_actor_joint_names(env_ptr, ur5_handle))
        # ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint', '', '', 'R_thumb_MCP_joint1', 'R_thumb_MCP_joint2', 'R_thumb_PIP_joint', 'R_thumb_DIP_joint', 'R_index_MCP_joint', 'R_index_DIP_joint', 'R_middle_MCP_joint', 'R_middle_DIP_joint', 'R_ring_MCP_joint', 'R_ring_DIP_joint', 'R_pinky_MCP_joint', 'R_pinky_DIP_joint']

        hand_joint_index = self.gym.get_actor_joint_dict(env_ptr, ur5_handle)['wrist_3_joint']
        self._j_eef = jacobian[:, 6, :, :6]     #align_debug
        _massmatrix = self.gym.acquire_mass_matrix_tensor(self.sim, "ur5")
        mm = gymtorch.wrap_tensor(_massmatrix)
        self._mm = mm[:, :6, :6]
        self._cubeA_state = self._root_state[:, self._cubeA_id, :]

        # Initialize actions
        self._pos_control = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self._effort_control = torch.zeros_like(self._pos_control)

        # Initialize indices
        self._global_indices = torch.arange(self.num_envs * 4, dtype=torch.int32,
                                           device=self.device).view(self.num_envs, -1)

    def _update_states(self):
        # fingertip_pos
        self.index_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 14, 0:3]
        self.index_fingertip_pos = self.index_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 14, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.03)
        self.index_fingertip_pos = self.index_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 14, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.008)
        self.index_fingertip_pos = self.index_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 14, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.middle_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 16, 0:3]
        self.middle_fingertip_pos = self.middle_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 16, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.034)
        self.middle_fingertip_pos = self.middle_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 16, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.008)
        self.middle_fingertip_pos = self.middle_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 16, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.ring_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 18, 0:3]
        self.ring_fingertip_pos = self.ring_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 18, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.032)
        self.ring_fingertip_pos = self.ring_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 18, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.008)
        self.ring_fingertip_pos = self.ring_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 18, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.pinky_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 20, 0:3]
        self.pinky_fingertip_pos = self.pinky_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 20, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.028)
        self.pinky_fingertip_pos = self.pinky_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 20, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.008)
        self.pinky_fingertip_pos = self.pinky_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 20, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.thumb_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 12, 0:3]# self.thumb_base_pos = self._rigid_body_state[self.hand_rigid_body_indices + 10, 0:3]
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.002)
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.007)
        self.fingertip_pos = torch.cat([self.index_fingertip_pos, self.middle_fingertip_pos, self.ring_fingertip_pos, self.pinky_fingertip_pos, self.thumb_fingertip_pos], dim=1)

        self.hand_base_rot = self._rigid_body_state[self.hand_rigid_body_indices+8, 3:7]

        self.states.update({
            # Franka
            "q": self._q[:, :],
            "fingertip_pos": self.fingertip_pos[:, :],
            "hand_base_rot": self.hand_base_rot[:, :],
            # Cubes
            "cubeA_pos": self._cubeA_state[:, :3],
            "cubeA_quat": self._cubeA_state[:, 3:7],
            "cubeA_linvel": self._cubeA_state[:, 7:10],
            "cubeA_angvel": self._cubeA_state[:, 10:13],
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
        obs = ["q", "fingertip_pos", "hand_base_rot", "cubeA_linvel", "cubeA_angvel", "cubeA_pos", "cubeA_quat"]
        self.obs_buf = torch.cat([self.states[ob] for ob in obs], dim=-1)
        maxs = {ob: torch.max(self.states[ob]).item() for ob in obs}
        return self.obs_buf

    def reset_idx(self, env_ids):
        env_ids = env_ids.to(dtype=torch.int32)

        # Reset agent
        reset_noise = torch.rand((len(env_ids), 18), device=self.device)
        pos = tensor_clamp(
            self.ur5_default_dof_pos.unsqueeze(0) +
            self.ur5_dof_noise * 0.5 * (reset_noise - 0.5),
            self.hand_dof_lower_limits.unsqueeze(0), self.hand_dof_upper_limits)

        self.prev_targets[env_ids, :self.num_ur5_dofs] = pos
        self.cur_targets[env_ids, :self.num_ur5_dofs] = pos

        # Overwrite gripper init pos (no noise since these are always position controlled)
        pos[:, 6:] = self.ur5_default_dof_pos[6:]

        # Reset the internal obs accordingly
        self._q[env_ids, :] = pos
        self._qd[env_ids, :] = torch.zeros_like(self._qd[env_ids])

        # Set any position control to the current position, and any vel / effort control to be 0
        # NOTE: Task takes care of actually propagating these controls in sim using the SimActions API
        self._pos_control[env_ids, :] = pos
        self._effort_control[env_ids, :] = torch.zeros_like(pos)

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
        # Update cube states
        rand_floats = torch_rand_float(
            -1.0, 1.0, (len(env_ids), 7), device=self.device
        )

        #mobj
        # 初始化物体位置
        quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 5]) * -1.571, rand_floats[:, 4] * 0, rand_floats[:, 5] * 0.785)
        self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.015 - 0.27
        self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.15 - 0.2
        self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]
        self._init_cubeA_state[env_ids, 3] = -0.5    #quat[:, 0]
        self._init_cubeA_state[env_ids, 4] = -0.5   #quat[:, 1]
        self._init_cubeA_state[env_ids, 5] = 0.5   #quat[:, 2]
        self._init_cubeA_state[env_ids, 6] = 0.5    #quat[:, 3]
        self._init_cubeA_state[env_ids, 7:10] = 0
        self._init_cubeA_state[env_ids, 10:13] = 0
        
        self._cubeA_state[env_ids] = self._init_cubeA_state[env_ids].clone()

        multi_env_ids_cubes_int32 = self._global_indices[env_ids, 3].flatten()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state),
            gymtorch.unwrap_tensor(multi_env_ids_cubes_int32), len(multi_env_ids_cubes_int32))
        
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.obs_buf[env_ids] = 0

    def _compute_osc_torques(self, dpose):
        # Solve for Operational Space Control # Paper: khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf
        # Helpful resource: studywolf.wordpress.com/2013/09/17/robot-control-4-operation-space-control/
        q, qd = self._q[:, :7], self._qd[:, :7]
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
                (self.ur5_default_dof_pos[:7] - q + np.pi) % (2 * np.pi) - np.pi)
        u_null[:, 7:] *= 0
        u_null = self._mm @ u_null.unsqueeze(-1)
        u += (torch.eye(7, device=self.device).unsqueeze(0) - torch.transpose(self._j_eef, 1, 2) @ j_eef_inv) @ u_null

        # Clip the values to be within valid effort range
        u = tensor_clamp(u.squeeze(-1),
                         -self._ur5_effort_limits[:7].unsqueeze(0), self._ur5_effort_limits[:7].unsqueeze(0))

        return u


    def pre_physics_step(self, actions):
        #m9
        self.actions = actions.clone().to(self.device)
        # arm
        # Split arm and gripper command
        EE_arm, u_gripper = self.actions[:, :6], self.actions[:, 6:]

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
    print("-----------------------------------------------")
    #m4
    # type: (Tensor, Tensor, Tensor, Dict[str, Tensor], Dict[str, float], float) -> Tuple[Tensor, Tensor]

    # Compute distance from cube to target lift position
    push_penalty = torch.where(states["cubeA_pos"][:, 0] > -0.26, 1, 0)

    # Compute distance from cube to target grasp position
    # grasp_pos_dist = states["cubeA_pos"][:, 2] - 1.3
    fall_penalty = torch.where(states["cubeA_pos"][:, 2] < 0.6, 1, 0)

    # Orientation alignment for the cube in hand and goal cube
    quat_diff = quat_mul(states["hand_base_rot"], quat_conjugate(states["cubeA_quat"]))
    rot_dist = 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 0:3], p=2, dim=-1), max=1.0))

    # Fingerpos
    thumb_fingertip_pos = states["fingertip_pos"][:, 12:]
    index_fingertip_pos = states["fingertip_pos"][:, :3]
    middle_fingertip_pos = states["fingertip_pos"][:, 3:6]
    ring_fingertip_pos = states["fingertip_pos"][:, 6:9]
    pinky_fingertip_pos = states["fingertip_pos"][:, 9:12]

    # 手指距离手心太近惩罚
    # th_q = torch.clamp(states["q"][:, 7] - 0.5, 0, None)
    # imrp_q = torch.clamp(states["q"][:, [10, 12, 14, 16]] - 1, 0, None)
    # penalty = torch.sum(imrp_q, dim=-1) + 2 * torch.sum(th_q, dim=-1)

    # middle point
    th_m_middle_point = (thumb_fingertip_pos + middle_fingertip_pos) / 2
    th_m_target_dist = torch.norm(states["cubeA_pos"] - th_m_middle_point, p=2, dim=-1)

    # 大拇指在上，imrp在下(-5~5)
    # # grasp_reward = torch.exp( - 30 * th_m_target_dist)
    th_up = torch.abs(thumb_fingertip_pos[:, 2] - (states["cubeA_pos"][:, 2] + 0.15))
    i_down = torch.abs(index_fingertip_pos[:, 2] - (states["cubeA_pos"][:, 2] - 0.05))
    m_down = torch.abs(middle_fingertip_pos[:, 2] - (states["cubeA_pos"][:, 2] - 0.05))
    r_down = torch.abs(ring_fingertip_pos[:, 2] - (states["cubeA_pos"][:, 2] - 0.05))
    p_down = torch.abs(pinky_fingertip_pos[:, 2] - (states["cubeA_pos"][:, 2] - 0.05))
    grasp_plate = th_up + i_down + m_down + r_down + p_down

    #REWARD
    # th_m_dist小并不碰掉物体是冲突的，要先有预抓取姿势再去抓，预抓取pregrasp和夹住夹起lift分两个阶段
    pregrasp_reward = torch.exp( - 0.1 * rot_dist - 2 * grasp_plate)# - push_penalty)
    lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["cubeA_pos"][:, 0], 1, 0)
    lift_reward = torch.exp( - 20 * th_m_target_dist)
    # grasp_reward = torch.exp(grasp_pos_dist)
    print("rot_dist:", rot_dist[0])
    print("grasp_plate: ", grasp_plate[0])
    print("push_penalty: ", push_penalty[0])
    print("th_m_target_dist: ", th_m_target_dist[0])
    rewards = pregrasp_reward + lift_flag * lift_reward# - fall_penalty
    print("reward: ", rewards[0].item())


    # Compute resets
    reset_buf = torch.where(fall_penalty > 0, torch.ones_like(reset_buf), reset_buf)
    reset_buf = torch.where((progress_buf >= max_episode_length - 1), torch.ones_like(reset_buf), reset_buf)
    # reset_buf = torch.where(states["eef_pos"][:, 2] - states["cubeA_pos"][:, 2] < -0.04, torch.ones_like(reset_buf), reset_buf)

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


####################################################################################
# push的初始位置为y=0.27
# grasp的初始位置为桌子边y=-0.08

# 先对齐后抓取
# 对齐：
# rw1 : pregrasp_reward = torch.exp( - rot_dist - 2 * grasp_plate) - fall_penalty
# 1：2为试出来的权重，1：1or5都会导致训练效果急剧下降
# 本想接着对齐的模型从正确的手型+合适的高度 训练过去抓物体，但由于容易碰掉物体获得一个-1的大penalty，导致训不出来
# 后去掉fall_penalty，只保留掉落就reset，用rw2：
#   pregrasp_reward = torch.exp( - rot_dist - 2 * grasp_plate)
#   lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["cubeA_pos"][:, 0], 1, 0)
#   lift_reward = torch.exp( - 5 * th_m_target_dist)
#   rewards = pregrasp_reward + lift_flag * lift_reward
# -> Ur5eInspireEdge_rot_plate_thm_125_with_flag_rw2_staticobj

# 再小范围随机化物体(左右0.02)
# -> Ur5eInspireEdge_move0_after_rw2_staticobj_A

# 再左右0.05，前后0.02(-0.27+-0.02以防直接掉落)
# -> Ur5eInspireEdge_move01_after_move0_A

# 再左右0.1，前后0.02(-0.27+-0.02以防直接掉落)
# -> Ur5eInspireEdge_move01_v2_after_move01_72000

# 再左右0.15，前后0.02(-0.27+-0.02以防直接掉落)[copy2_final]
# -> Ur5eInspireEdge_move01_v3_after_v2

# 用v2训003 左右0.05，前后0.02
# 003：
# self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.02 - 0.28
# self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.05 - 0.2
# self._init_cubeA_state[env_ids, 2] = 1.064
# self._init_cubeA_state[env_ids, 3] = 0.5
# self._init_cubeA_state[env_ids, 4] = -0.5
# self._init_cubeA_state[env_ids, 5] = 0.5
# self._init_cubeA_state[env_ids, 6] = 0.5
# self.cubeA_quat = quat_mul(self._cubeA_state[:, 3:7], to_torch([-0.00495031, 0.01165072, -0.06835424, 0.9976119], device=self.device).repeat(self.num_envs, 1))
# self.cubeA_quat = quat_mul(self.cubeA_quat, to_torch([-0.5, 0.5, 0.5, 0.5], device=self.device).repeat(self.num_envs, 1))
# self.cubeA_pos = self._cubeA_state[:, :3]
# urdf：<origin xyz="-0.03 0.01 -0.12"/>
    
# reward_func加上push_penalty = torch.where(states["cubeA_pos"][:, 0] > -0.26, 1, 0)
# pregrasp_reward变为 = torch.exp( - rot_dist - 2 * grasp_plate - push_penalty)
# -> Ur5eInspireEdge_changerw_after_v3

# multi_objs:
# 左右0.15，前后0.015(有些物体有点小，前0.2会掉)
# pregrasp_reward = torch.exp( - 0.1 * rot_dist - 2 * grasp_plate)# - push_penalty)
# lift_flag = torch.where(middle_fingertip_pos[:, 0] < states["cubeA_pos"][:, 0], 1, 0)
# lift_reward = torch.exp( - 20 * th_m_target_dist)
####################################################################################