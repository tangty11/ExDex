# Copyright (c) 2021-2023, NVIDIA Corporation
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import os
import torch

from isaacgym import gymtorch
from isaacgym import gymapi
from isaacgym.torch_utils import *

from isaacgymenvs.utils.torch_jit_utils import quat_mul, to_torch, tensor_clamp, quat_axis
from isaacgymenvs.tasks.base.vec_task import VecTask

from PIL import Image as Im
import matplotlib.pyplot as plt
import open3d as o3d


class CollectPointCloud(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        self.cfg = cfg

        self.max_episode_length = self.cfg["env"]["episodeLength"]

        self.action_scale = self.cfg["env"]["actionScale"]
        self.ur5_position_noise = self.cfg["env"]["startPositionNoise"]
        self.ur5_rotation_noise = self.cfg["env"]["startRotationNoise"]
        self.ur5_dof_noise = self.cfg["env"]["DofNoise"]
        self.aggregate_mode = self.cfg["env"]["aggregateMode"]
        self.act_moving_average = self.cfg["env"]["actionsMovingAverage"]

        # Controller type
        self.control_type = self.cfg["env"]["controlType"]
        assert self.control_type in {"osc", "joint_tor"},\
            "Invalid control type specified. Must be one of: {osc, joint_tor}"

        # dimensions
        # obs include: q (18) + fingertip_pos (5*3) + hand_base_rot (4) + cubeA_pose (7) + push_pos (3) + target_pos (3) 
        self.cfg["env"]["numObservations"] = 50
        # actions include: delta arm(shoulder_link, upper_arm_link, forearm_link, wrist_1_link, wrist_2_link, wrist_3_link) + hand (6, 7, 10, 12, 14, 16)
        self.cfg["env"]["numActions"] = 12

        # Values to be filled in at runtime
        self.states = {}                        # will be dict filled with relevant states to use for reward calculation
        self.num_dofs = None                    # Total number of DOFs per env
        self.actions = None                     # Current actions to be deployed
        self._init_cubeA_state = None           # Initial state of cubeA for the current env
        self._init_table_pos = None             # Initial position of table for the current env
        self._cubeA_state = None                # Current state of cubeA for the current env
        self._cubeA_id = None                   # Actor ID corresponding to cubeA for a given env
        self._table_pos = None                  # Position of table for a given env
        self._table_id = None                   # Actor ID corresponding to table for a given env
        self.target_pos = None                  # Target position for the object to be pushed to

        # Tensor placeholders
        self._root_state = None                 # State of root body        (n_envs, 13)
        self._dof_state = None                  # State of all joints       (n_envs, n_dof)
        self._q = None                          # Joint positions           (n_envs, n_dof)
        self._qd = None                         # Joint velocities          (n_envs, n_dof)
        self._rigid_body_state = None           # State of all rigid bodies (n_envs, n_bodies, 13)
        self._contact_forces = None             # Contact forces in sim
        self._eef_state = None                  # end effector state (at grasping point)
        self._j_eef = None                      # Jacobian for end effector
        self._mm = None                         # Mass matrix
        self._pos_control = None                # Position actions
        self._effort_control = None             # Torque actions
        self._ur5_effort_limits = None          # Actuator effort limits for ur5
        self._global_indices = None             # Unique indices corresponding to all envs in flattened array

        self.debug_viz = self.cfg["env"]["enableDebugVis"]

        self.table_front_edge = None
        self.table_left_edge = None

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
        self.kp_null = to_torch([10.] * 7, device=self.device)
        self.kd_null = 2 * torch.sqrt(self.kp_null)
        #self.cmd_limit = None                   # filled in later

        # Set control limits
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

        self.ctrl = 1
        # 1: edge, 2: wall, 3: left_edge

        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        #####################################################  Load assets #####################################################
        # load ur5e arm + inspire hand asset
        asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
        ur5_asset_file = "mjcf/arm_hand/ur5e_inspire_mjmodel.xml"

        if "asset" in self.cfg["env"]:
            asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.cfg["env"]["asset"].get("assetRoot", asset_root))
        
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

        self.num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        self.num_ur5_dofs = self.gym.get_asset_dof_count(ur5_asset)

        # Create table asset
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
        cubeA_color = gymapi.Vec3(0.6, 0.1, 0.0)
        self.file_paths = []
        obj_asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets/")
        obj_asset_file = "urdf/objects/training_set/meshes"
        obj_finetune_asset_file = "urdf/objects/training_set/meshes_finetune"
        directory_ori = os.path.join(obj_asset_root, obj_asset_file)
        directory_finetune = os.path.join(obj_asset_root, obj_finetune_asset_file)
        # Walk through the directory's direct subdirectories
        for subdir in os.listdir(directory_ori):
            subdir_path = os.path.join(directory_ori, subdir)
            if os.path.isdir(subdir_path):
                for root, _, files in os.walk(subdir_path):
                    for file in files:
                        if file.endswith('.urdf'):
                            # Construct file path
                            file_path = os.path.join(root, file)                                
                            self.file_paths.append(file_path)
        for subdir in os.listdir(directory_finetune):
            subdir_path = os.path.join(directory_finetune, subdir)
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
            object_asset_options.fix_base_link = True
            self.object_asset = self.gym.load_asset(
                self.sim, asset_root, object_asset_file, object_asset_options
            )
            self.object_asset_list.append(self.object_asset)

        # Create wall asset
        box_assets = []

        box_thin = 0.02
        box_xyz = [0.8, 0.8, 0.3]
        box_offset = [0.1, 0.0, 0.2]

        wall_asset_options = gymapi.AssetOptions()
        wall_asset_options.fix_base_link = True

        box_left_asset = self.gym.create_box(self.sim, box_xyz[0], box_thin, box_xyz[2], wall_asset_options)
        box_former_asset = self.gym.create_box(self.sim, box_thin, box_xyz[1], box_xyz[2], wall_asset_options)

        box_assets.append(box_left_asset)
        box_assets.append(box_former_asset)


        #####################################  Set arm (6) + hand (12) dof properties  #########################################
        ur5_dof_props = self.gym.get_asset_dof_properties(ur5_asset)
        self.dof_lower_limits = []
        self.dof_upper_limits = []
        self._ur5_effort_limits = []
        
        arm_dof_lower_limits_list = [-6.28, -6.28, -6.28, -6.28, -6.28, -6.28]
        arm_dof_upper_limits_list = [6.28, 6.28, 6.28, 6.28, 6.28, 6.28]
        arm_dof_stiffness_list = [400, 400, 400, 400, 400, 400]
        arm_dof_damping_list = [50, 50, 50, 50, 50, 50]
        arm_dof_effort_list = [100, 100, 100, 100, 100, 100]
        arm_dof_velocity_list = [4, 4, 4, 4, 4, 4]

        for i in range(self.num_ur5_dofs):
            if i < 6:
                self.dof_lower_limits.append(arm_dof_lower_limits_list[i])
                self.dof_upper_limits.append(arm_dof_upper_limits_list[i])
            else:
                self.dof_lower_limits.append(ur5_dof_props['lower'][i])
                self.dof_upper_limits.append(ur5_dof_props['upper'][i])
            
            self._ur5_effort_limits.append(ur5_dof_props['effort'][i])
            ur5_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            if i < 6:
                ur5_dof_props['stiffness'][i] = arm_dof_stiffness_list[i]
                ur5_dof_props['effort'][i] = arm_dof_damping_list[i]
                ur5_dof_props['damping'][i] = arm_dof_effort_list[i]
                ur5_dof_props['velocity'][i] = arm_dof_velocity_list[i]

        self.actuated_dof_indices = to_torch(self.actuated_dof_indices, dtype=torch.long, device=self.device)
        self.dof_lower_limits = to_torch(self.dof_lower_limits, device=self.device)
        self.dof_upper_limits = to_torch(self.dof_upper_limits, device=self.device)
        self._ur5_effort_limits = to_torch(self._ur5_effort_limits, device=self.device)
        self.ur5_dof_speed_scales = torch.ones_like(self.dof_lower_limits)
        

        #####################################################  Start Pose  #####################################################
        # Define start pose for ur5
        ur5_start_pose = gymapi.Transform()
        ur5_start_pose.p = gymapi.Vec3(-0.8, -0.18-0.0255+0.5, 1.768-0.0255)
        ur5_start_pose.r = gymapi.Quat().from_euler_zyx(-2.3562, 0.0, 3.1416)

        # Define start pose for table
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(0.1, 0.7, 1.0)
        table_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # Define start pose for shelf
        shelf_start_pose = gymapi.Transform()
        shelf_start_pose.p = gymapi.Vec3(-0.6, 0.09, 0.355)
        shelf_start_pose.r = gymapi.Quat(0.0, 0.0, 0.707, 0.707)

        # Define start pose for cubes (doesn't really matter since they're get overridden during reset() anyways)
        cubeA_start_pose = gymapi.Transform()
        cubeA_start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
        cubeA_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # Define start pose for wall
        box_start_poses = []
        box_left_start_pose = gymapi.Transform()
        box_left_start_pose.p = gymapi.Vec3(0.0 + box_offset[0], (box_xyz[1] - box_thin) / 2 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        box_former_start_pose = gymapi.Transform()
        box_former_start_pose.p = gymapi.Vec3((box_xyz[0] - box_thin) / 2 + box_offset[0], 0.0 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        box_start_poses.append(box_left_start_pose)
        box_start_poses.append(box_former_start_pose)


        #####################################################  Create environments  #####################################################
        # Initialize camera
        self.camera_debug = False
        self.point_cloud_debug = False

        self.cameras = []
        self.camera_tensors = []
        self.camera_view_matrixs = []
        self.camera_proj_matrixs = []

        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = 640
        self.camera_props.height = 480
        self.camera_props.enable_tensors = True

        self.env_origin = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float)
        self.pointCloudDownsampleNum = 400     # 768 / (256*256) * 640*480
        self.camera_u = torch.arange(0, self.camera_props.width, device=self.device)
        self.camera_v = torch.arange(0, self.camera_props.height, device=self.device)

        self.camera_v2, self.camera_u2 = torch.meshgrid(self.camera_v, self.camera_u)
        # torch.meshgrid: eg. a=torch.tensor([1,2,3]), b=torch.tensor([4,5]), x,y = torch.meshgrid(a,b) => x=tensor([[1,1],[2,2],[3,3]]), y=tensor([[4,5],[4,5],[4,5]])
        
        if self.point_cloud_debug:
            self.pointCloudVisualizer = PointcloudVisualizer()
            self.pointCloudVisualizerInitialized = False
            self.o3d_pc = o3d.geometry.PointCloud()
        else:
            self.pointCloudVisualizer = None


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

        training_set_height = [1.052 for i in range(64)]
        training_set_height.extend([1.037, 1.04, 1.042, 1.045, 1.047, 1.05, 1.037, 1.04, 1.042, 1.045, 1.047, 1.05])
        self.obj_start_height = to_torch(training_set_height, device=self.device)
        self.obj_start_height_list = []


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
            self._table_id = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, 1, 0)
            
            # change friction of table
            table_shape_props = self.gym.get_actor_rigid_shape_properties(
                env_ptr, self._table_id)
            for k in range(len(table_shape_props)):
                table_shape_props[k].friction = 0.7
            self.gym.set_actor_rigid_shape_properties(env_ptr, self._table_id,
                                                    table_shape_props)

            if self.aggregate_mode == 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create shelf
            shelf_actor = self.gym.create_actor(env_ptr, shelf_asset, shelf_start_pose, "shelf", i, 3, 0)
            
            # Create cubes
            obj_i = i % len(self.file_paths)
            self.obj_start_height_list.append(self.obj_start_height[obj_i])

            self._cubeA_id = self.gym.create_actor(env_ptr, self.object_asset_list[obj_i], cubeA_start_pose, "cubeA", i, 2, 0)
            body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
            for body_prop in body_props:
                body_prop.mass *= 1.0
            self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, body_props)

            # change mass of cube
            object_body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
            for object_body_prop in object_body_props:
                object_body_prop.mass = 0.5
            self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, object_body_props)
            
            # Set colors
            self.gym.set_rigid_body_color(env_ptr, self._cubeA_id, 0, gymapi.MESH_VISUAL, cubeA_color)
            
           
            # Create wall
            for box_i, box_asset in enumerate(box_assets):
                box_handle = self.gym.create_actor(env_ptr, box_asset, box_start_poses[box_i], "box_{}".format(box_i), i, 5+box_i, 0)
                self.gym.set_rigid_body_color(env_ptr, box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1., 1., 1))

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            
            # create camera
            camera_handle = self.gym.create_camera_sensor(env_ptr, self.camera_props)
            self.gym.set_camera_location(camera_handle, env_ptr, gymapi.Vec3(0.3, 0.0, 1.5), gymapi.Vec3(0.05, 0.0, 1.0))      #相机坐标，相机看向的点坐标
            camera_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, env_ptr, camera_handle, gymapi.IMAGE_DEPTH)
            torch_cam_tensor = gymtorch.wrap_tensor(camera_tensor)
            
            cam_vinv = torch.inverse((torch.tensor(self.gym.get_camera_view_matrix(self.sim, env_ptr, camera_handle)))).to(self.device)
            cam_proj = torch.tensor(self.gym.get_camera_proj_matrix(self.sim, env_ptr, camera_handle), device=self.device)

            origin = self.gym.get_env_origin(env_ptr)
            self.env_origin[i][0] = origin.x
            self.env_origin[i][1] = origin.y
            self.env_origin[i][2] = origin.z
            self.camera_tensors.append(torch_cam_tensor)
            self.camera_view_matrixs.append(cam_vinv)
            self.camera_proj_matrixs.append(cam_proj)
            self.cameras.append(camera_handle)

            # Store the created env pointers
            self.envs.append(env_ptr)
            self.ur5s.append(ur5_actor)

        # Setup init state buffer
        self._init_cubeA_state = torch.zeros(self.num_envs, 13, device=self.device)
        self._init_table_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.hand_rigid_body_indices = to_torch(self.hand_rigid_body_indices, dtype=torch.long, device=self.device)
        self.obj_start_height_list = to_torch(self.obj_start_height_list, device=self.device)

        # Setup data
        self.init_data()

    def init_data(self):
        self.id = 0

        # write data to hdf5 file
        self.write = True
        self.f = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../prediction_model_data/front_edge.txt'), 'w')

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
        # >>> print(self.gym.get_actor_joint_names(self.envs[0], ur5_handle))
        # ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint', '', '', 'R_thumb_MCP_joint1', 'R_thumb_MCP_joint2', 'R_thumb_PIP_joint', 'R_thumb_DIP_joint', 'R_index_MCP_joint', 'R_index_DIP_joint', 'R_middle_MCP_joint', 'R_middle_DIP_joint', 'R_ring_MCP_joint', 'R_ring_DIP_joint', 'R_pinky_MCP_joint', 'R_pinky_DIP_joint']

        self._j_eef = jacobian[:, 6, :, :6]     #align_debug
        _massmatrix = self.gym.acquire_mass_matrix_tensor(self.sim, "ur5")
        mm = gymtorch.wrap_tensor(_massmatrix)
        self._mm = mm[:, :7, :7]
        
        self._cubeA_state = self._root_state[:, self._cubeA_id, :]
        self._table_pos = self._root_state[:, self._table_id, :3]
        self.target_pos = to_torch([0.0, 0.0, 1.05], device=self.device).repeat((self.num_envs, 1))

        # Initialize actions
        self._pos_control = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self._effort_control = torch.zeros_like(self._pos_control)

        # Initialize indices
        self._global_indices = torch.arange(self.num_envs * 6, dtype=torch.int32,
                                           device=self.device).view(self.num_envs, -1)

    def _update_states(self):
        # fingertip_pos: move the pose from finger distal base to fingertip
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
        self.thumb_fingertip_pos = self._rigid_body_state[self.hand_rigid_body_indices + 12, 0:3]
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([0, 1, 0], device=self.device).repeat(self.num_envs, 1) * 0.013)
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([1, 0, 0], device=self.device).repeat(self.num_envs, 1) * 0.002)
        self.thumb_fingertip_pos = self.thumb_fingertip_pos + quat_apply(self._rigid_body_state[self.hand_rigid_body_indices + 12, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * 0.007)
        self.fingertip_pos = torch.cat([self.index_fingertip_pos, self.middle_fingertip_pos, self.ring_fingertip_pos, self.pinky_fingertip_pos, self.thumb_fingertip_pos], dim=1)

        self.push_pos = self._cubeA_state[:, :3] + quat_apply(self._cubeA_state[:, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * -0.09)

        self.hand_base_rot = self._rigid_body_state[self.hand_rigid_body_indices+8, 3:7]

        self.states.update({
            # Arm + Hand
            "q": self._q[:, :],
            "fingertip_pos": self.fingertip_pos[:, :],
            "hand_base_rot": self.hand_base_rot[:, :],
            # Cube
            "cubeA_pos": self._cubeA_state[:, :3],
            "cubeA_rot": self._cubeA_state[:, 3:7],
            # Push target
            "push_pos": self.push_pos[:, :],
            # Targets pose
            "target_pos": self.target_pos[:, :],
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
            self.reset_buf, self.progress_buf, self.actions, self.states, self.max_episode_length
        )

    def compute_observations(self):
        self._refresh()
        
        obs = ["q", "fingertip_pos", "hand_base_rot", "cubeA_pos", "cubeA_rot", "push_pos", "target_pos"]
        self.obs_buf = torch.cat([self.states[ob] for ob in obs], dim=-1)
        maxs = {ob: torch.max(self.states[ob]).item() for ob in obs}
        return self.obs_buf

    def reset_idx(self, env_ids):
        env_ids = env_ids.to(dtype=torch.int32)

        #####################################################  Reset agent  #####################################################
        reset_noise = torch.rand((len(env_ids), 18), device=self.device)
        pos = tensor_clamp(
            self.ur5_default_dof_pos.unsqueeze(0) +
            self.ur5_dof_noise * 0.5 * (reset_noise - 0.5),
            self.dof_lower_limits.unsqueeze(0), self.dof_upper_limits)

        self.prev_targets[env_ids, :self.num_ur5_dofs] = pos
        self.cur_targets[env_ids, :self.num_ur5_dofs] = pos

        # Overwrite hand init pos
        pos[:, 6:] = self.ur5_default_dof_pos[6:]

        # Reset the internal obs accordingly
        self._q[env_ids, :] = pos
        self._qd[env_ids, :] = torch.zeros_like(self._qd[env_ids])

        # Set any vel / effort control to be 0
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
        #####################################################  Update cube and tablestates  #####################################################
        # Update cubeA state
        rand_floats = torch_rand_float(
            -1.0, 1.0, (len(env_ids), 7), device=self.device
        )

        if self.ctrl == 1:
            quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, torch.ones_like(rand_floats[:, 5]) * 1.571 + rand_floats[:, 5] * 0.2)
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.1 - 0.1
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.1 - 0.05
            self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]
        elif self.ctrl == 2:
            quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, rand_floats[:, 5] * 0.2)
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.1 + 0.02
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.075 + 0.125
            self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]
        elif self.ctrl == 3:
            quat = quat_from_euler_xyz(torch.ones_like(rand_floats[:, 3]) * -1.571, rand_floats[:, 4] * 0, rand_floats[:, 5] * 0.2)
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.075 - 0.175
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.03 - 0.18
            self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]
        self._init_cubeA_state[env_ids, 3] = quat[:, 0]
        self._init_cubeA_state[env_ids, 4] = quat[:, 1]
        self._init_cubeA_state[env_ids, 5] = quat[:, 2]
        self._init_cubeA_state[env_ids, 6] = quat[:, 3]
        self._init_cubeA_state[env_ids, 7:10] = 0
        self._init_cubeA_state[env_ids, 10:13] = 0
        
        self._cubeA_state[env_ids] = self._init_cubeA_state[env_ids].clone()

        # update table pos
        rand_floats = torch_rand_float(-1.0, 1.0, (len(env_ids), 2), device=self.device)
        self._init_table_pos[env_ids, 0] = 0.1 + rand_floats[:, 0] * 0.05
        self._init_table_pos[env_ids, 1] = 0.7 + rand_floats[:, 1] * 0.05
        self._init_table_pos[env_ids, 2] = 1.0
        self.table_front_edge = self._init_table_pos[env_ids, 0] - 0.4
        self.table_left_edge = self._init_table_pos[env_ids, 1] - 1.0
        self._table_pos[env_ids] = self._init_table_pos[env_ids].clone()

        id_list = [self._table_id, self._cubeA_id]
        multi_env_ids_table_cubeA_int32 = self._global_indices[:, id_list].flatten()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state),
            gymtorch.unwrap_tensor(multi_env_ids_table_cubeA_int32), len(multi_env_ids_table_cubeA_int32))
        

        #####################################################  Update target pos  #####################################################
        if self.ctrl == 1:
            self.target_pos[env_ids, 0] = self.table_front_edge + 0.02
            self.target_pos[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
        elif self.ctrl == 2:
            self.target_pos[env_ids, 0] = self._init_cubeA_state[env_ids, 0]
            self.target_pos[env_ids, 1] = 0.29
        elif self.ctrl == 3:
            self.target_pos[env_ids, 0] = self._init_cubeA_state[env_ids, 0]
            self.target_pos[env_ids, 1] = self.table_left_edge + 0.02
        
        self.target_pos[env_ids, 2] = 1.05
        
        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.obs_buf[env_ids] = 0
        self.id += 1

        if self.id > 4:
            self.f.close()
            exit()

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
        u_null[:, 6:] *= 0
        u_null = self._mm @ u_null.unsqueeze(-1)
        u += (torch.eye(6, device=self.device).unsqueeze(0) - torch.transpose(self._j_eef, 1, 2) @ j_eef_inv) @ u_null

        # Clip the values to be within valid effort range
        u = tensor_clamp(u.squeeze(-1),
                         -self._ur5_effort_limits[:7].unsqueeze(0), self._ur5_effort_limits[:7].unsqueeze(0))

        return u


    def pre_physics_step(self, actions):
        self.actions = actions.clone().to(self.device)

        # Split arm and hand command
        u_arm, u_gripper = self.actions[:, :6], self.actions[:, 6:]
        # Control arm
        u_arm = u_arm * self.dt * 4
        self.cur_targets[:, :6] = self._q[:, :6] + u_arm
        # Control hand
        self.cur_targets[:, self.actuated_dof_indices] = scale(
            u_gripper, 
            self.dof_lower_limits[self.actuated_dof_indices], 
            self.dof_upper_limits[self.actuated_dof_indices])
        
        self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
            self.cur_targets[:, self.actuated_dof_indices], 
            self.dof_lower_limits[self.actuated_dof_indices], 
            self.dof_upper_limits[self.actuated_dof_indices])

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

        # self.add_debug_lines(self.envs[0], self.states["target_pos"][0], self.states["cubeA_rot"][0], line_width=2)
        # self.add_debug_lines(self.envs[0], self.states["cubeA_pos"][0], self.states["cubeA_rot"][0], line_width=2)

        # visualize camera
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        if self.camera_debug:
            self.camera_rgba_debug_fig = plt.figure("CAMERA_RGBD_DEBUG")
            camera_rgba_image = self.camera_visulization(is_depth_image=False)
            plt.imshow(camera_rgba_image)
            plt.pause(1e-9)

        # calculate point cloud
        point_clouds = torch.zeros((self.num_envs, self.pointCloudDownsampleNum, 3), device=self.device)
        
        for i in range(self.num_envs):
            # Here is an example. In practice, it's better not to convert tensor from GPU to CPU
            points = depth_image_to_point_cloud_GPU(self.camera_tensors[i], self.camera_view_matrixs[i], self.camera_proj_matrixs[i], self.camera_u2, self.camera_v2, self.camera_props.width, self.camera_props.height, 10, self.device)
            if points.shape[0] > 0:
                selected_points = self.sample_points(points, sample_num=self.pointCloudDownsampleNum, sample_mathed='random')
            else:
                selected_points = torch.zeros((self.num_envs, self.pointCloudDownsampleNum, 3), device=self.device)
            point_clouds[i] = selected_points

        if self.pointCloudVisualizer != None :
            points = point_clouds[0, :, :3].cpu().numpy()
            self.o3d_pc.points = o3d.utility.Vector3dVector(points)

            if self.pointCloudVisualizerInitialized == False :
                self.pointCloudVisualizer.add_geometry(self.o3d_pc)
                self.pointCloudVisualizerInitialized = True
            else :
                self.pointCloudVisualizer.update(self.o3d_pc)
        
        self.gym.end_access_image_tensors(self.sim)
        point_clouds -= self.env_origin.view(self.num_envs, 1, 3)

        # write point cloud to file
        if self.write:
            if self.id > 2:
                for env_id in range(self.num_envs):
                    if self.ctrl == 1:
                        check_condition = torch.round(self.target_pos[env_id, 1], decimals=4) == torch.round(self._cubeA_state[env_id, 1], decimals=4)
                    elif self.ctrl == 2 or self.ctrl == 3:
                        check_condition = torch.round(self.target_pos[env_id, 0], decimals=4) == torch.round(self._cubeA_state[env_id, 0], decimals=4)
                    if check_condition:
                        self.f.write(format(self.target_pos[env_id, 0].item(), '.4f') + ' ' + format(self.target_pos[env_id, 1].item(), '.4f') + '\n')
                        for i in range(self.pointCloudDownsampleNum):
                            for j in range(3):
                                self.f.write(format(point_clouds[env_id, i, j].item(), '.4f') + ' ')
                            self.f.write('\n')
                        self.f.write(format(self._cubeA_state[env_id, 0].item(), '.4f') + ' ' + format(self._cubeA_state[env_id, 1].item(), '.4f') + '\n')
                        self.f.write('\n')
                    else:
                        if self.progress_buf[0] != 0:
                            print(env_id)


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


    def rand_row(self, tensor, dim_needed):  
        row_total = tensor.shape[0]
        return tensor[torch.randint(low=0, high=row_total, size=(dim_needed,)),:]
    
    def sample_points(self, points, sample_num=1000, sample_mathed='furthest'):
        eff_points = points[points[:, 2]>0.04]
        if eff_points.shape[0] < sample_num :
            eff_points = points
        if sample_mathed == 'random':
            sampled_points = self.rand_row(eff_points, sample_num)
        elif sample_mathed == 'furthest':
            sampled_points_id = pointnet2_utils.furthest_point_sample(eff_points.reshape(1, *eff_points.shape), sample_num)
            sampled_points = eff_points.index_select(0, sampled_points_id[0].long())
        return sampled_points
    
    def camera_visulization(self, is_depth_image=False):
        if is_depth_image:
            camera_depth_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, self.envs[0], self.cameras[0], gymapi.IMAGE_DEPTH)
            torch_depth_tensor = gymtorch.wrap_tensor(camera_depth_tensor)
            torch_depth_tensor = torch.clamp(torch_depth_tensor, -1, 1)
            torch_depth_tensor = scale(torch_depth_tensor, to_torch([0], dtype=torch.float, device=self.device),
                                                            to_torch([256], dtype=torch.float, device=self.device))
            camera_image = torch_depth_tensor.cpu().numpy()
            camera_image = Im.fromarray(camera_image)
        
        else:
            camera_rgba_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, self.envs[0], self.cameras[0], gymapi.IMAGE_COLOR)
            torch_rgba_tensor = gymtorch.wrap_tensor(camera_rgba_tensor)
            camera_image = torch_rgba_tensor.cpu().numpy()
            camera_image = Im.fromarray(camera_image)
        
        return camera_image
    

#####################################################################
###=========================jit functions=========================###
#####################################################################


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


class PointcloudVisualizer() :
	def __init__(self) -> None:
		self.vis = o3d.visualization.VisualizerWithKeyCallback()
		self.vis.create_window()
		# self.vis.register_key_callback(key, your_update_function)
	
	def add_geometry(self, cloud) :
		self.vis.add_geometry(cloud)

	def update(self, cloud):
		#Your update routine
		self.vis.update_geometry(cloud)
		self.vis.update_renderer()
		self.vis.poll_events()


# @torch.jit.script
def compute_ur5_reward(
    reset_buf, progress_buf, actions, states, max_episode_length
):
    rewards = 1

    # Compute resets
    reset_buf = torch.where((progress_buf >= max_episode_length - 1), torch.ones_like(reset_buf), reset_buf)

    return rewards, reset_buf


def control_ik(j_eef, device: str, dpose, num_envs):
    # Set controller parameters
    # IK params
    damping = 0.05
    # solve damped least squares
    j_eef_T = torch.transpose(j_eef, 1, 2)
    lmbda = torch.eye(6, device=device) * (damping**2)
    u = (j_eef_T @ torch.inverse(j_eef @ j_eef_T + lmbda) @ dpose).view(num_envs, -1)
    return u


def depth_image_to_point_cloud_GPU(camera_tensor, camera_view_matrix_inv, camera_proj_matrix, u, v, width:float, height:float, depth_bar:float, device:torch.device):
    # time1 = time.time()
    depth_buffer = camera_tensor.to(device)

    # Get the camera view matrix and invert it to transform points from camera to world space
    vinv = camera_view_matrix_inv

    # Get the camera projection matrix and get the necessary scaling
    # coefficients for deprojection
    
    proj = camera_proj_matrix
    fu = 2/proj[0, 0]
    fv = 2/proj[1, 1]

    centerU = width/2
    centerV = height/2

    Z = depth_buffer
    X = -(u-centerU)/width * Z * fu
    Y = (v-centerV)/height * Z * fv

    Z = Z.view(-1)
    valid = Z > -depth_bar
    X = X.view(-1)
    Y = Y.view(-1)

    position = torch.vstack((X, Y, Z, torch.ones(len(X), device=device)))[:, valid]
    position = position.permute(1, 0)
    position = position@vinv

    points = position[:, 0:3]

    return points

