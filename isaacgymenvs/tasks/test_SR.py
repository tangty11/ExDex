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
import logging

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

class TestSR(VecTask):

    def __init__(self, cfg, rl_device, sim_device, graphics_device_id, headless, virtual_screen_capture, force_render):
        self.cfg = cfg

        self.max_episode_length = self.cfg["env"]["episodeLength"]

        self.action_scale = self.cfg["env"]["actionScale"]
        self.start_position_noise = self.cfg["env"]["startPositionNoise"]
        self.start_rotation_noise = self.cfg["env"]["startRotationNoise"]
        self.ur5_position_noise = self.cfg["env"]["frankaPositionNoise"]
        self.ur5_rotation_noise = self.cfg["env"]["frankaRotationNoise"]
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
        # 18q + 15fingertippos + 4handbaserot + 7cubeApose + 6cubeAvel + ...
        self.push_num_obs = 56
        self.edge_num_obs = 50
        self.wall_num_obs = 53

        self.cfg["env"]["numObservations"] = 56
        self.cfg["env"]["numActions"] = 12

        # Values to be filled in at runtime
        self.states = {}                        # will be dict filled with relevant states to use for reward calculation
        self.handles = {}                       # will be dict mapping names to relevant sim handles
        self.num_dofs = None                    # Total number of DOFs per env
        self.actions = None                     # Current actions to be deployed
        self._init_cubeA_state = None           # Initial state of cubeA for the current env
        self._cubeA_state = None                # Current state of cubeA for the current env
        self._cubeA_id = None                   # Actor ID corresponding to cubeA for a given env
        self.target_pos = None                  # Target position for the object to be pushed to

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


        # load policy
        import copy
        from utils.robot_controller.nn_builder import build_network
        from utils.robot_controller.nn_controller import NNController
        from rl_games.algos_torch import torch_ext
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.torch_utils as TorchUtils


        #m2
        # target_ckpt_path = "/home/admin01/src/IsaacGymEnvs/little_unit_model/test/20241222193949/models/model_epoch_2000.pth"
        # target_ckpt_path = "/home/admin01/src/robomimic-master/bc_trained_models/test/20250210214334/models/model_epoch_4400.pth"     #before joint training
        # target_ckpt_path = "/home/admin01/src/robomimic-master/bc_trained_models/test/20250212224452/models/model_epoch_5200.pth"      #6600
        # target_ckpt_path = "/home/admin01/src/robomimic-master/bc_trained_models/test/little_unit_20250213195014/models/model_epoch_4500.pth"
        # target_ckpt_path = "/home/admin01/src/robomimic-master/bc_trained_models/test/little_unit_normalized_20250213220504/models/model_epoch_5950.pth"  #little_unit
        # target_ckpt_path = "/home/admin01/src/IsaacGymEnvs/little_unit_best/model_epoch_3350.pth"  # joint training  3350  5700
        # target_ckpt_path = "/home/admin01/src/IsaacGymEnvs/little_unit_JT/model_epoch_5950.pth"  # without joint training
        # target_ckpt_path = "/home/admin01/src/IsaacGymEnvs/little_unit_final/model_epoch_45000.pth"  # final little_unit
        target_ckpt_path = "/home/admin01/src/IsaacGymEnvs/little_unit_joint_training/model_epoch_2000.pth"  # final little unit joint training
        self.target_policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=target_ckpt_path, device=self.device, verbose=True)


        frontedge_policy = NNController(num_actors=1, config_path='./utils/robot_controller/edge_network.yaml', obs_dim=self.edge_num_obs)
        frontedge_policy.load(os.getcwd()+'/runs/final_model/Edge_12obj_after_moverot_A_127000_rew_510.27457.pth') 
        frontedge_push_policy = NNController(num_actors=1, config_path='./utils/robot_controller/push_network.yaml', obs_dim=self.push_num_obs)
        frontedge_push_policy.load(os.getcwd()+'/runs/final_model/Push_frontedge_movetp_after_move01_A_119000_rew_207.15948.pth')

        wall_policy = NNController(num_actors=1, config_path='./utils/robot_controller/wall_network.yaml', obs_dim=self.wall_num_obs)
        if self.fixedhand:
            wall_policy.load(os.getcwd()+'/runs/Wall_fixedhand_moverot_after_move01_A_45000_rew_635.18616.pth')
        else:
            wall_policy.load(os.getcwd()+'/runs/final_model/Wall_12obj_after_moverot_A_91000_rew_566.38196.pth')
        wall_push_policy = NNController(num_actors=1, config_path='./utils/robot_controller/push_network.yaml', obs_dim=self.push_num_obs)
        wall_push_policy.load(os.getcwd()+'/runs/final_model/Push_wall_12obj_after_movetp_A_114000_rew_190.21312.pth')

        leftedge_policy = NNController(num_actors=1, config_path='./utils/robot_controller/edge_network.yaml', obs_dim=self.edge_num_obs)
        leftedge_policy.load(os.getcwd()+'/runs/final_model/Leftedge_12obj_after_moverot_A_67000_rew_660.15845.pth')
        leftedge_push_policy = NNController(num_actors=1, config_path='./utils/robot_controller/push_network.yaml', obs_dim=self.push_num_obs)
        leftedge_push_policy.load(os.getcwd()+'/runs/final_model/Push_leftedge_movetp_after_move01_A_115000_rew_180.40771.pth')
        
        self.execute_policy_list = []
        self.execute_policy_list.append(leftedge_policy)
        self.execute_policy_list.append(frontedge_policy)
        self.execute_policy_list.append(wall_policy)
        self.push_policy_list = []
        self.push_policy_list.append(leftedge_push_policy)
        self.push_policy_list.append(frontedge_push_policy)
        self.push_policy_list.append(wall_push_policy)

        self.policy_num = []

        # m0
        self.logger = open('/home/admin01/src/IsaacGymEnvs/success_log_newbaseline/edge.txt', 'w')

        # Franka defaults
        self.ur5_default_dof_pos = to_torch(
            # [-0.42353126, -1.84178567, 2.11180226, -0.26705747, 1.14348366, -3.15073329, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], device=self.device
            # [0.1, 0.4, -0.5, 0.1, 1.65, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], device=self.device
            # [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], device=self.device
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
        #m1
        self.ctrl = 1
        # 1: edge, 2: wall, 3: left_edge
        self.little_unit = 1
        # 0: ground truth, 1: little_unit, 2: random
        self.env_mode = 0
        # 0: ori wall+table, 1: circle table, 2: arc wall, 3: wavy-shaped wall
        self.fixedhand = 0
        self.heuristic = 0
        self.little_unit_jointtraining = 0
        self.push_joint_training = 0
        self.record_demo = 0
        self.multi_dir_push = 0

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
        asset_options.use_mesh_materials = False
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
        # table_pos = [0.0, 0.3, 1.0]
        # table_thickness = 0.05
        # table_opts = gymapi.AssetOptions()
        # table_opts.fix_base_link = True
        # table_asset = self.gym.create_box(self.sim, *[0.8, 0.8, table_thickness], table_opts)
        #mtable

        table_thickness = 0.05
        if self.env_mode == 1:
            circle_table_asset_file = "urdf/circle_table/circle_table.urdf"
            table_opts = gymapi.AssetOptions()
            table_opts.fix_base_link = True
            table_opts.vhacd_enabled = True
            table_opts.vhacd_params = gymapi.VhacdParams()
            table_opts.vhacd_params.resolution = 50000000
            table_opts.vhacd_params.max_convex_hulls = 512
            table_opts.vhacd_params.convex_hull_approximation = False
            table_pos = [0.03, 0.4, 1.0]
            table_asset = self.gym.load_asset(self.sim, asset_root, circle_table_asset_file, table_opts)
                
        else:
            table_pos = [0.1, 0.7, 1.0]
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
        #self.cubeA_size = 0.5
        #m3
        self.is_training_set = False
        if self.is_training_set:
            cubeA_color = gymapi.Vec3(0.6, 0.1, 0.0)
            self.file_paths = []
            asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
            asset_file = "urdf/objects/meshes"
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

            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_0/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_1/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_2/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_3/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_4/object.urdf')            
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_0_5/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_0/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_1/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_2/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_3/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_4/object.urdf')
            self.file_paths.append('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/scaled_0_1_5/object.urdf')

            # self.point_cloud_datas = []
            # for i, file_path in enumerate(self.file_paths):
            #     # Load the mesh
            #     mesh = o3d.io.read_triangle_mesh(self.file_paths[i].split("/object.u")[0] + "/cube.obj")
            #     # Sample points from the mesh surface
            #     self.num_point_downsample = 100
            #     pcd = mesh.sample_points_uniformly(number_of_points=self.num_point_downsample)
                
            #     # Convert Open3D point cloud to numpy array
            #     downsampled_points = np.asarray(pcd.points)

            #     # Convert numpy array to torch tensor
            #     point_cloud_tensor = torch.tensor(downsampled_points, device=self.device, dtype=torch.float32)
            #     self.point_cloud_datas.append(point_cloud_tensor)

            self.object_asset_list = []
            for i, used_objects_file in enumerate(self.file_paths):
                object_asset_file = used_objects_file.split("assets/")[1]
                object_asset_options = gymapi.AssetOptions()
                # object_asset_options.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
                # object_asset_options.override_com = True
                # object_asset_options.override_inertia = Trueurdf
                # object_asset_options.vhacd_params = gymapi.VhacdParams()
                # object_asset_options.vhacd_params.resolution = 100000

                self.object_asset = self.gym.load_asset(
                    self.sim, "/home/admin01/src/IsaacGymEnvs/assets/", object_asset_file, object_asset_options
                )

                self.object_asset_list.append(self.object_asset)

        else:
            # self.file_paths = ['/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/CGTrader_keyboard/keyboard.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_037_scissors/037_scissors.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_007_tuna_fish_can/007_tuna_fish_can.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/Free3D_book/book.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/3dWareHouse_iPad/ipad.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/Free3D_pizza_box/pizza_box.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/PartNet_12003_cap/mobility_vhacd.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_008_pudding_box/008_pudding_box.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/Free3D_paper_plate/plate.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_003_cracker_box/003_cracker_box.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/PartNet_12019_police_cap/mobility_vhacd.urdf', '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/CGTrader_bag/bag.urdf']
            if self.record_demo:
                self.file_paths = ['/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_037_scissors/037_scissors.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/Free3D_book/book.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/3dWareHouse_iPad/ipad.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/PartNet_12003_cap/mobility_vhacd.urdf',  
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/Free3D_paper_plate/plate.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/YCB_003_cracker_box/003_cracker_box.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/multi_objs_turn/PartNet_12019_police_cap/mobility_vhacd.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/salt/salt.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/haoyou_g/C16.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/quduoduo_box_g/A18.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/fish_jar_g/C17.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/fuluola_box_g/A15.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/milk_g/B35.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/doubanjiang_g/C19.urdf',
                                '/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/ori_multi_objs_g/longxumian/object.urdf'
                                ]
            else:
                self.file_paths = ['/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_train/CGTrader_keyboard/keyboard.urdf', #3#'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/spray_bottle/spray_bottle.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn/Free3D_book/book.urdf', #'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/heart_chocolate/heart_chocolate.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn/3dWareHouse_iPad/ipad.urdf', #'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/YCB_021_bleach_cleanser/021_bleach_cleanser.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_train/YCB_007_tuna_fish_can/007_tuna_fish_can.urdf',  #2#'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/uploads_files_6124853_Mask_OBJ/cat_mask.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn/Free3D_paper_plate/plate.urdf', #'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/chess_board/chess_board.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn/YCB_003_cracker_box/003_cracker_box.urdf', #'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/star_box/star_board.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_train/Free3D_pizza_box/pizza_box.urdf', #1#'/home/admin01/src/IsaacGymEnvs/assets/urdf/waiting_list (1)/triangle_plate/triangle_plate.urdf',#
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/salt/salt.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/haoyou_g/C16.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/quduoduo_box_g/A18.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/fish_jar_g/C17.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/fuluola_box_g/A15.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_test/milk_g/B35.urdf', 
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_train/YCB_008_pudding_box/008_pudding_box.urdf',  #5
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/multi_objs_turn_train/CGTrader_bag/bag.urdf',  #4
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/spray_bottle/spray_bottle.urdf',
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/heart_chocolate/heart_chocolate.urdf',
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/YCB_021_bleach_cleanser/021_bleach_cleanser.urdf',
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/uploads_files_6124853_Mask_OBJ/cat_mask.urdf',
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/chess_board/chess_board.urdf',
                                '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/star_box/star_board.urdf']
            # if self.ctrl == 2:
            #     self.file_paths[15] = '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/spray_bottle/spray_bottle_for_wall.urdf'
            #     self.file_paths[17] = '/home/admin01/src/IsaacGymEnvs/assets/urdf/new6objs/YCB_021_bleach_cleanser/021_bleach_cleanser_for_wall.urdf'
                
            # self.file_paths = ['/home/admin01/src/IsaacGymEnvs/isaacgymenvs/tasks/../../assets/urdf/new_objs_turn/longxumian/object.urdf']
            self.object_asset_list   = []
            for i, used_objects_file in enumerate(self.file_paths):
                object_asset_file = used_objects_file.split("assets/")[1]
                object_asset_options = gymapi.AssetOptions()
                # 面具加载的时候改一下凸分解参数
                if (i == 18):
                # if (i == 3):
                    object_asset_options.vhacd_enabled = True
                    object_asset_options.vhacd_params = gymapi.VhacdParams()
                    object_asset_options.vhacd_params.resolution = 1
                    object_asset_options.vhacd_params.max_convex_hulls = 10
                    object_asset_options.vhacd_params.convex_hull_approximation = False

                # if (i == 0) or (i == 2):
                #     object_asset_options.vhacd_enabled = True
                #     object_asset_options.vhacd_params = gymapi.VhacdParams()
                #     object_asset_options.vhacd_params.resolution = 500000
                #     object_asset_options.vhacd_params.max_convex_hulls = 512
                #     object_asset_options.vhacd_params.convex_hull_approximation = False
                # object_asset_options.fix_base_link = True
                self.object_asset = self.gym.load_asset(
                    self.sim, "/home/admin01/src/IsaacGymEnvs/assets", object_asset_file, object_asset_options
                )

                self.object_asset_list.append(self.object_asset)

            #######################################################################################
            #1w
            # file_path = "urdf/multi_objs/CGTrader_keyboard/keyboard.urdf"
            # self.file_paths = [file_path]
            # cubeA_opts = gymapi.AssetOptions()
            # asset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../assets")
            # # cubeA_asset = self.gym.create_box(self.sim, *([self.cubeA_size] * 3), cubeA_opts)
            # cubeA_asset = self.gym.load_asset(self.sim, asset_root, file_path, cubeA_opts)

            # self.object_asset_list = []
            # self.object_asset_list.append(cubeA_asset)

        self.num_ur5_bodies = self.gym.get_asset_rigid_body_count(ur5_asset)
        self.num_ur5_dofs = self.gym.get_asset_dof_count(ur5_asset)

        print("num ur5 bodies: ", self.num_ur5_bodies)
        print("num ur5 dofs: ", self.num_ur5_dofs)
        
        # set ur5 dof properties
        ur5_dof_props = self.gym.get_asset_dof_properties(ur5_asset)
        self.dof_lower_limits = []
        self.dof_upper_limits = []
        self._ur5_effort_limits = []
        
        arm_dof_lower_limits_list = [-6.28, -6.28, -6.28, -6.28, -6.28, -6.28]
        arm_dof_upper_limits_list = [6.28, 6.28, 6.28, 6.28, 6.28, 6.28]

        ur5_dof_stiffness_list = [400, 400, 400, 400, 400, 400]#, 4000, 4000, 0., 0., 0.5, 0., 0.5, 0., 0.5, 0., 0.5, 0.]
        ur5_dof_damping_list = [50, 50, 50, 50, 50, 50]#, 50, 50, 50, 50, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        ur5_dof_effort_list = [100, 100, 100, 100, 100, 100]
        ur5_dof_velocity_list = [4, 4, 4, 4, 4, 4]
        #[400.  400.  400.  400.  400.  400.    0.5   0.5   0.    0.    0.5   0.    0.5   0.    0.5   0.    0.5   0. ]
        #[50.   50.   50.   50.   50.   50.    0.05  0.05  0.05  0.05  0.05  0.05  0.05  0.05  0.05  0.05  0.05  0.05]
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
                ur5_dof_props['effort'][i] = ur5_dof_effort_list[i]
                ur5_dof_props['velocity'][i] = ur5_dof_velocity_list[i]
                ur5_dof_props['stiffness'][i] = ur5_dof_stiffness_list[i]
                ur5_dof_props['damping'][i] = ur5_dof_damping_list[i]

        self.actuated_dof_indices = to_torch(self.actuated_dof_indices, dtype=torch.long, device=self.device)
        self.dof_lower_limits = to_torch(self.dof_lower_limits, device=self.device)
        self.dof_upper_limits = to_torch(self.dof_upper_limits, device=self.device)
        self._ur5_effort_limits = to_torch(self._ur5_effort_limits, device=self.device)
        self.ur5_dof_speed_scales = torch.ones_like(self.dof_lower_limits)
        
        # Define start pose for ur5
        ur5_start_pose = gymapi.Transform()
        ur5_start_pose.p = gymapi.Vec3(-0.8, -0.18-0.0255+0.5, 1.768-0.0255)#2.5456
        # ur5_start_pose.r = gymapi.Quat().from_euler_zyx(0.0, 2.3562, -1.5708)  # grb  左臂：(0.0, -2.3562, -1.5708)
        ur5_start_pose.r = gymapi.Quat().from_euler_zyx(-2.3562, 0.0, 3.1416)  # grb  左臂：(0.0, -2.3562, -1.5708)

        # Define start pose for table
        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(*table_pos)
        table_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        self._table_surface_pos = np.array(table_pos) + np.array([0, 0, table_thickness / 2])
        self.reward_settings["table_height"] = self._table_surface_pos[2]

        # Define start pose for table stand
        # table_stand_start_pose = gymapi.Transform()
        # table_stand_start_pose.p = gymapi.Vec3(*table_stand_pos)
        # table_stand_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # Define start pose for shelf
        shelf_start_pose = gymapi.Transform()
        shelf_start_pose.p = gymapi.Vec3(-0.6, -0.41+0.5, 0.355)
        shelf_start_pose.r = gymapi.Quat(0.0, 0.0, 0.707, 0.707)

        # Define start pose for cubes (doesn't really matter since they're get overridden during reset() anyways)
        cubeA_start_pose = gymapi.Transform()
        cubeA_start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
        cubeA_start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        # create wall asset
        box_assets = []
        box_start_poses = []
        
        box_thin = 0.02
        box_xyz = [0.8, 0.8, 0.3]
        box_offset = [0.1, 0.0, 0.2]

        box_asset_options = gymapi.AssetOptions()
        box_asset_options.fix_base_link = True

        box_left_asset = self.gym.create_box(self.sim, box_xyz[0], box_thin, box_xyz[2], box_asset_options)
        box_former_asset = self.gym.create_box(self.sim, box_thin, box_xyz[1], box_xyz[2], box_asset_options)

        box_left_start_pose = gymapi.Transform()
        box_left_start_pose.p = gymapi.Vec3(0.0 + box_offset[0], (box_xyz[1] - box_thin) / 2 + box_offset[1], 1.0 + (box_xyz[2]) / 2)
        box_former_start_pose = gymapi.Transform()
        box_former_start_pose.p = gymapi.Vec3((box_xyz[0] - box_thin) / 2 + box_offset[0], 0.0 + box_offset[1], 1.0 + (box_xyz[2]) / 2)

        if self.env_mode == 0 or self.env_mode == 1:
            box_assets.append(box_left_asset)
            box_start_poses.append(box_left_start_pose)

        elif self.env_mode == 2:
            arc_wall_asset_file = "urdf/new_walls/arc_wall.urdf"
            arc_wall_pose = box_left_start_pose
            # arc_wall_pose.p.y -= 0.15
            arc_wall_pose.p.z = 1.225

            box_asset_options.vhacd_enabled = True
            box_asset_options.vhacd_params = gymapi.VhacdParams()
            box_asset_options.vhacd_params.resolution = 500000
            box_asset_options.vhacd_params.max_convex_hulls = 512
            box_asset_options.vhacd_params.convex_hull_approximation = False
            arc_wall_asset = self.gym.load_asset(self.sim, asset_root, arc_wall_asset_file, box_asset_options)
            box_assets.append(arc_wall_asset)
            box_start_poses.append(arc_wall_pose)
            
        elif self.env_mode == 3:
            wave_wall_asset_file = "urdf/new_walls/wave_wall.urdf"
            wave_wall_pose = box_left_start_pose
            wave_wall_pose.p.y += 0.01
            wave_wall_pose.p.z = 1.225

            box_asset_options.vhacd_enabled = True
            box_asset_options.vhacd_params = gymapi.VhacdParams()
            box_asset_options.vhacd_params.resolution = 5000000
            box_asset_options.vhacd_params.max_convex_hulls = 512
            box_asset_options.vhacd_params.convex_hull_approximation = False
            wave_wall_asset = self.gym.load_asset(self.sim, asset_root, wave_wall_asset_file, box_asset_options)
            box_assets.append(wave_wall_asset)
            box_start_poses.append(wave_wall_pose)

        box_assets.append(box_former_asset)
        box_start_poses.append(box_former_start_pose)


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
        self.obj_dic = {"keyboard": 1.034, "scissor": 1.042, "tuna_fish_can": 1.064, "book": 1.049, "ipad": 1.039, "pizza_box": 1.04, 
                        "cap": 1.067, "pudding_box": 1.068, "plate": 1.042, "cracker_box": 1.065, "police_cap": 1.06, "bag": 1.053, 
                        "salt": 1.045, "haoyou": 1.054, "quduoduo": 1.067, "fishjar": 1.052, "fuluola": 1.049, "milk": 1.065, 
                        "doubanjiang": 1.055, "longxufensi": 1.056, "spray_bottle": 1.045, "heart_chocolate": 1.026, 
                        "bleach_cleanser": 1.053, "fox_mask": 1.059, "chess_board": 1.041, "star_box": 1.037, "trinagle_box": 1.054}
        if self.is_training_set:
            training_set_height = [1.052 for i in range(64)]
            training_set_height.extend([1.037, 1.04, 1.042, 1.045, 1.047, 1.05, 1.037, 1.04, 1.042, 1.045, 1.047, 1.05])
            self.obj_start_height = to_torch(training_set_height, device=self.device)
        else:
            self.obj_start_height = to_torch([self.obj_dic["keyboard"], self.obj_dic["book"], self.obj_dic["ipad"], 
                                              self.obj_dic["tuna_fish_can"], self.obj_dic["plate"], self.obj_dic["cracker_box"], 
                                              self.obj_dic["pizza_box"], self.obj_dic["salt"], self.obj_dic["haoyou"], 
                                              self.obj_dic["quduoduo"], self.obj_dic["fishjar"], self.obj_dic["fuluola"], 
                                              self.obj_dic["milk"], self.obj_dic["pudding_box"], self.obj_dic["bag"], 
                                              self.obj_dic["spray_bottle"], self.obj_dic["heart_chocolate"], self.obj_dic["bleach_cleanser"], 
                                              self.obj_dic["fox_mask"], self.obj_dic["chess_board"], self.obj_dic["star_box"]], 
                                              device=self.device)
        
        if self.little_unit == 1:
            self.little_unit_data = {"center_point": [], "point_cloud": [], "act": []}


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
            if self.ur5_position_noise > 0:
                rand_xy = self.ur5_position_noise * (-1. + np.random.rand(2) * 2.0)
                ur5_start_pose.p = gymapi.Vec3(-0.45 + rand_xy[0], 0.0 + rand_xy[1],
                                                 1.0 + table_thickness / 2)
            if self.ur5_rotation_noise > 0:
                rand_rot = torch.zeros(1, 3)
                rand_rot[:, -1] = self.ur5_rotation_noise * (-1. + np.random.rand() * 2.0)
                new_quat = axisangle2quat(rand_rot).squeeze().numpy().tolist()
                ur5_start_pose.r = gymapi.Quat(*new_quat)
            #align_debug  ur5_actor = self.gym.create_actor(env_ptr, ur5_asset, ur5_start_pose, "ur5", i+self.num_envs, 0, 0)    # 加一个大数，取消碰撞
            ur5_actor = self.gym.create_actor(env_ptr, ur5_asset, ur5_start_pose, "ur5", i, 0, 0)       #align_debug注掉  
            self.gym.set_actor_dof_properties(env_ptr, ur5_actor, ur5_dof_props)

            hand_rigid_body_idx = self.gym.get_actor_rigid_body_index(env_ptr, ur5_actor, 0, gymapi.DOMAIN_SIM)
            self.hand_rigid_body_indices.append(hand_rigid_body_idx)

            if self.aggregate_mode == 2:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)

            # Create table
            table_actor = self.gym.create_actor(env_ptr, table_asset, table_start_pose, "table", i, 1, 0)
            
            if self.env_mode == 1:
                self.gym.set_rigid_body_color(env_ptr, table_actor, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1., 1., 1))

            # table_stand_actor = self.gym.create_actor(env_ptr, table_stand_asset, table_stand_start_pose, "table_stand",
            #                                           i, 1, 0)
            # Create shelf
            shelf_actor = self.gym.create_actor(env_ptr, shelf_asset, shelf_start_pose, "shelf", i, 0, 0)
            
            # change friction of table
            table_shape_props = self.gym.get_actor_rigid_shape_properties(
                env_ptr, table_actor)
            for k in range(len(table_shape_props)):
                table_shape_props[k].friction = 0.7
            self.gym.set_actor_rigid_shape_properties(env_ptr, table_actor,
                                                    table_shape_props)


            if self.aggregate_mode == 1:
                self.gym.begin_aggregate(env_ptr, max_agg_bodies, max_agg_shapes, True)
            
            obj_i = i % len(self.file_paths)
            
            self.obj_start_height_list.append(self.obj_start_height[obj_i])
            
            # Create cubes

            self._cubeA_id = self.gym.create_actor(env_ptr, self.object_asset_list[obj_i], cubeA_start_pose, "cubeA", i, 2, 0)
            body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
            for body_prop in body_props:
                body_prop.mass *= 1.0
            self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, body_props)

            # change friction of cube
            object_shape_props = self.gym.get_actor_rigid_shape_properties(env_ptr, self._cubeA_id)
            for object_shape_prop in object_shape_props:
                object_shape_prop.friction = 1.5#1.5
            self.gym.set_actor_rigid_shape_properties(env_ptr, self._cubeA_id, object_shape_props)

            # change mass of cube
            if self.is_training_set: 
                object_body_props = self.gym.get_actor_rigid_body_properties(env_ptr, self._cubeA_id)
                for object_body_prop in object_body_props:
                    object_body_prop.mass = 0.4
                self.gym.set_actor_rigid_body_properties(env_ptr, self._cubeA_id, object_body_props)
                
                # Set colors
                if not self.record_demo:
                    self.gym.set_rigid_body_color(env_ptr, self._cubeA_id, 0, gymapi.MESH_VISUAL, cubeA_color)
            
            # Create boxes
            for box_i, box_asset in enumerate(box_assets):
                box_handle = self.gym.create_actor(env_ptr, box_asset, box_start_poses[box_i], "box_{}".format(box_i), i, 5+box_i, 0)
                self.gym.set_rigid_body_color(env_ptr, box_handle, 0, gymapi.MESH_VISUAL, gymapi.Vec3(1., 1., 1))

            if self.aggregate_mode > 0:
                self.gym.end_aggregate(env_ptr)

            if self.little_unit == 1:
                env_ptr_cam = env_ptr
                # if i == 0:
                #     env_ptr_cam = env_ptr
                # else:
                #     env_ptr_cam = self.envs[0]
                #mcamera : 视野范围需要[-0.4, 0.5], [-0.7, 0.3], [1, 1.6]
                camera_handle = self.gym.create_camera_sensor(env_ptr_cam, self.camera_props)
                self.gym.set_camera_location(camera_handle, env_ptr_cam, gymapi.Vec3(0.3, 0.0, 1.5), gymapi.Vec3(0.05, 0.0, 1.0))      #相机坐标，相机看向的点坐标
                camera_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, env_ptr_cam, camera_handle, gymapi.IMAGE_DEPTH)
                torch_cam_tensor = gymtorch.wrap_tensor(camera_tensor)
                
                cam_vinv = torch.inverse((torch.tensor(self.gym.get_camera_view_matrix(self.sim, env_ptr_cam, camera_handle)))).to(self.device)
                cam_proj = torch.tensor(self.gym.get_camera_proj_matrix(self.sim, env_ptr_cam, camera_handle), device=self.device)

                origin = self.gym.get_env_origin(env_ptr_cam)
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
        self.hand_rigid_body_indices = to_torch(self.hand_rigid_body_indices, dtype=torch.long, device=self.device)
        self.obj_start_height_list = to_torch(self.obj_start_height_list, device=self.device)

        # Setup data
        self.init_data()

    def init_data(self):
        # Setup sim handles
        env_ptr = self.envs[0]
        ur5_handle = 0
        #?
        self.handles = {
            # Franka
            "hand": self.gym.find_actor_rigid_body_handle(env_ptr, ur5_handle, "panda_hand"),
            "leftfinger_tip": self.gym.find_actor_rigid_body_handle(env_ptr, ur5_handle, "panda_leftfinger_tip"),
            "rightfinger_tip": self.gym.find_actor_rigid_body_handle(env_ptr, ur5_handle, "panda_rightfinger_tip"),
            "grip_site": self.gym.find_actor_rigid_body_handle(env_ptr, ur5_handle, "panda_grip_site"),
            # Cubes
            "cubeA_body_handle": self.gym.find_actor_rigid_body_handle(self.envs[0], self._cubeA_id, "box"),
        }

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

        self.target_pos = to_torch([0.0, 0.0, 1.05], device=self.device).repeat((self.num_envs, 1))
                        
        # Initialize actions
        self._pos_control = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float, device=self.device)
        self._effort_control = torch.zeros_like(self._pos_control)


        # ground truth target
        self.ground_truth_target = to_torch([0.0, 0.0, 1.052], device=self.device).repeat((self.num_envs, 1))

        # Initialize indices
        if self.ctrl == 1 or self.ctrl == 3:
            self.execute_obs_buf = torch.zeros((self.num_envs, self.edge_num_obs), device=self.device)
        elif self.ctrl == 2:
            self.execute_obs_buf = torch.zeros((self.num_envs, self.wall_num_obs), device=self.device)

        self._global_indices = torch.arange(self.num_envs * 6, dtype=torch.int32, device=self.device).view(self.num_envs, -1)

        self.id = 0
        self.success_buf = torch.zeros(self.num_envs, device=self.device)
        self.little_unit_dis_buf = torch.zeros(self.num_envs, device=self.device)
        self.push_dis_buf = torch.zeros(self.num_envs, device=self.device)
        self.choose_policy_buf = torch.zeros(self.num_envs, device=self.device)
        
        # add another camera for video demo record
        if self.record_demo == 1:
            camera_props = gymapi.CameraProperties()
            camera_props.width = 1080
            camera_props.height = 960
            camera_props.enable_tensors = True

            self.record_cameras = []
            self.record_camera_tensors = []
            self.record_images = []

            for i in range(self.num_envs):
                record_camera_handle = self.gym.create_camera_sensor(env_ptr, camera_props)
                cam_pos = gymapi.Vec3(0.55, -0.6, 1.5)
                cam_target = gymapi.Vec3(-0.25, -0.2, 1.1)
                self.gym.set_camera_location(record_camera_handle, env_ptr, cam_pos, cam_target)      #相机坐标，相机看向的点坐标
                record_camera_tensor = self.gym.get_camera_image_gpu_tensor(self.sim, env_ptr, record_camera_handle, gymapi.IMAGE_COLOR)
                torch_record_cam_tensor = gymtorch.wrap_tensor(record_camera_tensor)

                self.record_camera_tensors.append(torch_record_cam_tensor)
                self.record_cameras.append(record_camera_handle)


    def _update_states(self):
        #m5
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

        self.push_pos = self._cubeA_state[:, :3] + quat_apply(self._cubeA_state[:, 3:7], to_torch([0, 0, 1], device=self.device).repeat(self.num_envs, 1) * -0.09)

        self.hand_base_rot = self._rigid_body_state[self.hand_rigid_body_indices+8, 3:7]
        if self.multi_dir_push:  
            target_pos_relative = self._cubeA_state[:, :3] - self.target_pos
            self.states.update({
                # Franka
                "q": self._q[:, :],
                "fingertip_pos": self.fingertip_pos[:, :],
                "hand_base_rot": self.hand_base_rot[:, :],
                # "eef_vel": self.hand_base_vel[:, :],
                # Cubes
                "cubeA_pos": self._cubeA_state[:, :3],
                "cubeA_rot": self._cubeA_state[:, 3:7],
                "cubeA_linvel": self._cubeA_state[:, 7:10],         # 线速度
                "cubeA_angvel": self._cubeA_state[:, 10:13],        # 角速度
                # Push targets
                "push_pos": self.push_pos[:, :],
                # Targets
                "target_pos": target_pos_relative[:, :],
            })
        else:
            self.states.update({
                # Franka
                "q": self._q[:, :],
                "fingertip_pos": self.fingertip_pos[:, :],
                "hand_base_rot": self.hand_base_rot[:, :],
                # "eef_vel": self.hand_base_vel[:, :],
                # Cubes
                "cubeA_pos": self._cubeA_state[:, :3],
                "cubeA_rot": self._cubeA_state[:, 3:7],
                "cubeA_linvel": self._cubeA_state[:, 7:10],         # 线速度
                "cubeA_angvel": self._cubeA_state[:, 10:13],        # 角速度
                # Push targets
                "push_pos": self.push_pos[:, :],
                # Targets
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
            self.reset_buf, self.progress_buf, self.actions, self.states, self.reward_settings, self.max_episode_length
        )

    def compute_observations(self):
        self._refresh()
        #m6
        if self.ctrl == 1 or self.ctrl == 3:
            if 400 <= self.progress_buf[0] < 850:
                edge_obs = ["q", "fingertip_pos", "hand_base_rot", "cubeA_linvel", "cubeA_angvel", "cubeA_pos", "cubeA_rot"]
                self.execute_obs_buf = torch.cat([self.states[edge_ob] for edge_ob in edge_obs], dim=-1)
        elif self.ctrl == 2:
            if 400 <= self.progress_buf[0] < 1100:
                wall_obs = ["q", "fingertip_pos", "hand_base_rot", "cubeA_pos", "cubeA_rot", "cubeA_linvel", "cubeA_angvel", "push_pos"]
                self.execute_obs_buf = torch.cat([self.states[wall_ob] for wall_ob in wall_obs], dim=-1)
                rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
                hand_base_rot = quat_mul(self.hand_base_rot, rotate_for_align)
                self.execute_obs_buf[:, 33:37] = hand_base_rot

        obs = ["q", "fingertip_pos", "hand_base_rot", "cubeA_pos", "cubeA_rot", "cubeA_linvel", "cubeA_angvel", "push_pos", "target_pos"]
        self.obs_buf = torch.cat([self.states[ob] for ob in obs], dim=-1)
        if self.ctrl == 3:
            rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
            hand_base_rot = quat_mul(self.hand_base_rot, rotate_for_align)
            self.obs_buf[:, 33:37] = hand_base_rot

        maxs = {ob: torch.max(self.states[ob]).item() for ob in obs}

        # refresh cameras
        if self.record_demo == 1:
            self.gym.render_all_camera_sensors(self.sim)
            self.gym.start_access_image_tensors(self.sim)
            
            self.record_images.append(torch.stack(self.record_camera_tensors).clone().cpu().numpy())
            # print(torch.stack(self.record_camera_tensors).shape)
            torch.cuda.empty_cache()

            self.gym.end_access_image_tensors(self.sim)

        return self.obs_buf

    def reset_idx(self, env_ids):
        env_ids_int32 = env_ids.to(dtype=torch.int32)

        # Cal success rate
        if self.id > 0:
            success = torch.where(self.states["cubeA_pos"][env_ids, 2] > 1.15, 1, 0)
            # print(success)
            print(success.sum())
            print(self.id)
            self.success_buf += success

        # save record images
        if (self.record_demo == 1) & (self.id > 0):
            import cv2, time
            self.record_images_np = np.stack(self.record_images, axis=1)[..., :3]
            height, width, _ = self.record_images_np[0, 0].shape
            current_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
            output_path = f"/home/admin01/src/IsaacGymEnvs/isaacgymenvs/recorded_frames/{current_time}"
            if not os.path.exists(output_path):
                os.makedirs(output_path)

            for i in range(self.num_envs):
                # 设置视频写入器
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(os.path.join(output_path, f'{i}.mp4'), fourcc, 30.0, (width, height))

                for j in range(self.record_images_np.shape[1]):
                    out.write(cv2.cvtColor(self.record_images_np[i, j], cv2.COLOR_RGB2BGR))
                out.release()

            self.record_images = []    

        #m4
        test_num = 10
        obj_num = self.obj_start_height.shape[0]
        obj_repeat_num = self.num_envs / obj_num
        if not self.little_unit_jointtraining and not self.push_joint_training:
            if self.id >= test_num:
                for ii in range(self.num_envs):
                    print("obj ", ii)
                    self.logger.write(f"obj {ii}" + "\n")

                    little_unit_dis = self.little_unit_dis_buf[ii] / test_num
                    push_dis = self.push_dis_buf[ii] / test_num
                    whole_success_rate = self.success_buf[ii] / test_num
                    print("little model dis: ", little_unit_dis.item())
                    print("push dis: ", push_dis.item())
                    print("success rate: ", whole_success_rate.item())
                    print('\n')

                    self.logger.write(f"little model dis: {little_unit_dis.item()}" + "\n")
                    self.logger.write(f"push dis: {push_dis.item()}" + "\n")
                    self.logger.write(f"whole success rate: {whole_success_rate.item()}" + "\n")

                TTE = self.little_unit_dis_buf.reshape(-1, obj_num).sum(dim=0) / obj_repeat_num / test_num
                PTE = self.push_dis_buf.reshape(-1, obj_num).sum(dim=0) / obj_repeat_num / test_num
                SR = self.success_buf.reshape(-1, obj_num).sum(dim=0) / obj_repeat_num / test_num

                print('\n')
                print("TTE for each obj:", TTE)
                print("PTE for each obj:", PTE)
                print("SR for each obj:", SR)
                print('\n')
                print("average TTE: ", torch.sum(TTE).item() / obj_num)
                print("average PTE: ", torch.sum(PTE).item() / obj_num)
                print("average SR: ", torch.sum(SR).item() / obj_num)

                self.logger.write('\n')
                self.logger.write(f"TTE for each obj: {TTE}" + "\n")
                self.logger.write(f"PTE for each obj: {PTE}" + "\n")
                self.logger.write(f"SR for each obj: {SR}" + "\n")
                self.logger.write(f"average TTE: {torch.sum(TTE).item() / obj_num}" + "\n")
                self.logger.write(f"average PTE: {torch.sum(PTE).item() / obj_num}" + "\n")
                self.logger.write(f"average SR: {torch.sum(SR).item() / obj_num}" + "\n")
                self.logger.close()
                exit()

        # Reset agent
        reset_noise = torch.rand((len(env_ids), 18), device=self.device)
        pos = tensor_clamp(
            self.ur5_default_dof_pos.unsqueeze(0) +
            self.ur5_dof_noise * 0.5 * (reset_noise - 0.5),
            self.dof_lower_limits.unsqueeze(0), self.dof_upper_limits)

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
        # if self.ctrl == 1:
        #     self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.02 - 0.27
        #     self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.15 - 0.2
        # elif self.ctrl == 2:
        #     self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.1 + 0.02
        #     self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.01 + 0.27
        if self.ctrl == 1:
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 - 0.15
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.05 - 0.1
        elif self.ctrl == 2:
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 + 0.04
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.05 + 0.12
        elif self.ctrl == 3:
            self._init_cubeA_state[env_ids, 0] = rand_floats[:, 0] * 0.05 - 0.18
            self._init_cubeA_state[env_ids, 1] = rand_floats[:, 1] * 0.03 - 0.18

        #2w
        self._init_cubeA_state[env_ids, 2] = self.obj_start_height_list[env_ids]
        if self.ctrl == 1:
            self._init_cubeA_state[env_ids, 3] = -0.5    #quat[:, 0]
            self._init_cubeA_state[env_ids, 4] = -0.5   #quat[:, 1]
            self._init_cubeA_state[env_ids, 5] = 0.5   #quat[:, 2]
            self._init_cubeA_state[env_ids, 6] = 0.5   #quat[:, 3]
        elif self.ctrl == 2:
            self._init_cubeA_state[env_ids, 3] = -0.707 #quat[:, 0]
            self._init_cubeA_state[env_ids, 4] = 0.007 #quat[:, 1]
            self._init_cubeA_state[env_ids, 5] = -0.007 #quat[:, 2]
            self._init_cubeA_state[env_ids, 6] = 0.707 #quat[:, 3]
        elif self.ctrl == 3:
            self._init_cubeA_state[env_ids, 3] = 0.0
            self._init_cubeA_state[env_ids, 4] = -0.707
            self._init_cubeA_state[env_ids, 5] = 0.707
            self._init_cubeA_state[env_ids, 6] = 0.0

        self._init_cubeA_state[env_ids, 7:10] = 0
        self._init_cubeA_state[env_ids, 10:13] = 0
        
        self._cubeA_state[env_ids] = self._init_cubeA_state[env_ids].clone()

        # Update root state
        multi_env_ids_cubes_int32 = self._global_indices[env_ids, 3].flatten()
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state),
            gymtorch.unwrap_tensor(multi_env_ids_cubes_int32), len(multi_env_ids_cubes_int32))

        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.obs_buf[env_ids] = 0
        self.execute_obs_buf[env_ids] = 0


        # reset ground truth target
        if self.ctrl == 1:
            self.ground_truth_target[env_ids, 0] = - 0.28
            self.ground_truth_target[env_ids, 1] = self._init_cubeA_state[env_ids, 1]
        elif self.ctrl == 2:
            self.ground_truth_target[env_ids, 0] = self._init_cubeA_state[env_ids, 0]
            self.ground_truth_target[env_ids, 1] = 0.29
        elif self.ctrl == 3:
            self.ground_truth_target[env_ids, 0] = self._init_cubeA_state[env_ids, 0]
            self.ground_truth_target[env_ids, 1] = - 0.28

        if self.little_unit == 0:
            self.target_pos[env_ids, :] = self.ground_truth_target[env_ids, :]

        elif self.little_unit == 1:
            if self.little_unit_jointtraining:
                if self.id > 0:
                    for env_id in env_ids:
                        if success[env_id] == 1:
                            self.logger.write(str(self.little_unit_data["center_point"][env_id].tolist()) + "\n")
                            self.logger.write(str(self.little_unit_data["point_cloud"][env_id].tolist()) + "\n")
                            self.logger.write(str(self.little_unit_data["act"][env_id].tolist()) + "\n")
                            self.logger.write("\n")
                    self.little_unit_data = {"center_point": [], "point_cloud": [], "act": []}

            if self.push_joint_training:
                if self.id > 0:
                    for env_id in env_ids:
                        self.logger.write(str(self.little_unit_data["center_point"][env_id].tolist()) + "\n")
                        self.logger.write(str(self.little_unit_data["act"][env_id].tolist()) + "\n")
                        self.logger.write("\n")
                    self.little_unit_data = {"center_point": [], "point_cloud": [], "act": []}


            # visualize camera
            self.gym.render_all_camera_sensors(self.sim)
            self.gym.start_access_image_tensors(self.sim)

            point_clouds = torch.zeros((self.num_envs, self.pointCloudDownsampleNum, 3), device=self.device)
            
            if self.camera_debug:
                self.camera_rgba_debug_fig = plt.figure("CAMERA_RGBD_DEBUG")
                camera_rgba_image = self.camera_visulization(is_depth_image=False)
                plt.imshow(camera_rgba_image)
                plt.pause(1e-9)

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
                # colors = plt.get_cmap()(point_clouds[0, :, 3].cpu().numpy())
                self.o3d_pc.points = o3d.utility.Vector3dVector(points)
                # self.o3d_pc.colors = o3d.utility.Vector3dVector(colors[..., :3])

                if self.pointCloudVisualizerInitialized == False :
                    self.pointCloudVisualizer.add_geometry(self.o3d_pc)
                    self.pointCloudVisualizerInitialized = True
                else :
                    self.pointCloudVisualizer.update(self.o3d_pc)
            
            self.gym.end_access_image_tensors(self.sim)
            point_clouds -= self.env_origin.view(self.num_envs, 1, 3)       #?

            act = torch.zeros((self.num_envs, 3), device=self.device)
            for env_id in env_ids:
                center_point = self._init_cubeA_state[env_id, 0:2]#.repeat(10, 1)
                center_point[0] = scale_m(center_point[0], -0.25, 0.2)
                center_point[1] = scale_m(center_point[1], -0.21, 0.2)
                point_cloud = point_clouds[env_id]
                point_cloud[:, 0] = scale_m(point_cloud[:, 0], -1.0, 0.4)
                point_cloud[:, 1] = scale_m(point_cloud[:, 1], -0.4, 0.85)
                point_cloud[:, 2] = scale_m(point_cloud[:, 2], 0.5, 1.5)
                point_cloud = point_cloud.view( -1)#.repeat(10, 1)
                self.target_policy.start_episode()
                target_model_obs = {
                        "center_point": center_point,
                        "point_cloud": point_cloud
                    }
                act[env_id] = torch.tensor(self.target_policy(ob=target_model_obs))
                act[env_id][0] = unscale_m(act[env_id][0], -0.33, 0.2)
                act[env_id][1] = unscale_m(act[env_id][1], -0.33, 0.29)
                #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                self.choose_policy_buf[env_id] = act[env_id][2]
                if env_id != 0:
                    act[env_id] = act[0]
                #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

                # print(act[env_id])

                if self.little_unit_jointtraining or self.push_joint_training:
                    # record data for little unit
                    self.little_unit_data["center_point"].append(center_point.cpu().numpy())
                    self.little_unit_data["point_cloud"].append(point_cloud.cpu().numpy())
                    self.little_unit_data["act"].append(act[env_id].cpu().numpy())

                # choose policy
                if act[env_id][2] <= 0.33:
                    self.policy_num.append(0)
                elif act[env_id][2] > 0.33 and act[env_id][2] <= 0.66:
                    self.policy_num.append(1)
                else:
                    self.policy_num.append(2)

            # Update target pos
            self.target_pos[env_ids, 0] = act[env_ids, 0]
            self.target_pos[env_ids, 1] = act[env_ids, 1]
            self.target_pos[env_ids, 2] = 1.052
            # print(act[env_ids, 2])

            print(self.choose_policy_buf[env_ids])
            self.logger.write(str(self.choose_policy_buf[env_ids].tolist()) + "\n")
            # cal TTE
            little_unit_dis = torch.norm(self.ground_truth_target[env_ids, :2] - self.target_pos[env_ids, :2], dim=-1)
            # print(little_unit_dis)
            self.little_unit_dis_buf[env_ids] += little_unit_dis

        elif self.little_unit == 2:
            rand_floats_target = torch_rand_float(-1.0, 1.0, (len(env_ids), 2), device=self.device)
            if np.random.rand() < 1 / 3: # 1/3的概率在front edge
                self.target_pos[env_ids, 0] = rand_floats_target[:, 0]* 0.015 - 0.27
                self.target_pos[env_ids, 1] = rand_floats_target[:, 1] * 0.27
                self.target_pos[env_ids, 2] = 1.052
            elif np.random.rand() > 2 / 3: # 1/3的概率在wall 
                self.target_pos[env_ids, 0] = rand_floats_target[:, 0] * 0.27
                self.target_pos[env_ids, 1] = rand_floats_target[:, 1]* 0.015 + 0.28
                self.target_pos[env_ids, 2] = 1.052
            else:
                self.target_pos[env_ids, 0] = rand_floats_target[:, 0] * 0.27
                self.target_pos[env_ids, 1] = rand_floats_target[:, 1]* 0.015 - 0.27
                self.target_pos[env_ids, 2] = 1.052

            
            # cal TTE
            little_unit_dis = torch.norm(self.ground_truth_target[env_ids, :2] - self.target_pos[env_ids, :2], dim=-1)
            self.little_unit_dis_buf[env_ids] += little_unit_dis

        if self.id >= test_num:
            exit()

        self.id += 1

    def _compute_osc_torques(self, dpose):
        # NOT USED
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
                         -self._ur5_effort_limits[:6].unsqueeze(0), self._ur5_effort_limits[:6].unsqueeze(0))

        return u


    def pre_physics_step(self, actions):
        # arm/hand分开控制，都是通过action计算新的目标位置cur_targets
        # action是delta动作，前6维arm，后6维hand（10 12 14 16 7 6关节）
        # cur_targets为当前目标位置（目标：对arm/hand的控制算法来说），self._q为当前arm状态
        # arm: 每个step 新的cur_targets变为目前arm位置 + %几*action，当前arm位置!=上一个step的cur_targets即pre_targets，可能是控制算法为开环或来不及运动到目标位置就下一个step了
        # hand: 直接用action更新cur_targets，控制各关节到指定位置
        # print(self.actuated_dof_indices)
        # >>> tensor([10, 12, 14, 16,  7,  6], device='cuda:0')

        self.actions = actions.clone().to(self.device)
        
        if self.ctrl == 1 or self.ctrl == 3:
            if self.progress_buf[0] < 300:
                if self.heuristic:
                    rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
                    hand_base_rot = quat_mul(self.states["hand_base_rot"], rotate_for_align)

                    grasp_pos = self.states["cubeA_pos"].clone()
                    if self.progress_buf[0] < 100:
                        if self.ctrl == 1:
                            grasp_pos[:, 1] += 0.04
                        else:
                            grasp_pos[:, 0] -= 0.04
                        grasp_pos[:, 2] += 0.08
                    elif 100 <= self.progress_buf[0]:
                        grasp_pos = self.states["target_pos"].clone()
                        if self.ctrl == 1:
                            grasp_pos[:, 1] += 0.04
                        else:
                            grasp_pos[:, 0] -= 0.04
                        grasp_pos[:, 2] += 0.08
                    pos_err = (grasp_pos - self.states["fingertip_pos"][:, 12:])
                    rot_err = orientation_error(self.states["cubeA_rot"], hand_base_rot)
                    dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)
                    
                    u_arm = control_ik(
                        self._j_eef,
                        self.device,
                        dpose,
                        self.num_envs,
                    )
                    self.cur_targets[:, :6] = self._q[:, :6] + 0.7*u_arm

                else:
                    push_action = torch.zeros((self.num_envs, 12), device=self.device)
                    for env_id in range(self.num_envs):
                        action = self.push_policy_list[self.policy_num[env_id]].predict(observation=torch.clamp(self.obs_buf, -5, 5).to(self.device), deterministic=True)
                        push_action[env_id] = action[env_id]
                    # arm
                    u_arm = push_action[:, :6]
                    u_arm = u_arm * self.dt * 4
                    self.cur_targets[:, :6] = self._q[:, :6] + u_arm

                    # hand
                    u_hand = push_action[:, 6:]
                    self.cur_targets[:, self.actuated_dof_indices] = scale(
                        u_hand, 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])
                    self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                        self.cur_targets[:, self.actuated_dof_indices], 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])
                
            elif 300 <= self.progress_buf[0] < 400:
                if self.progress_buf[0] == 300:
                    # cal PTE
                    push_dis = torch.norm(self.states["cubeA_pos"][:, :2] - self.target_pos[:, :2], dim=-1)
                    self.push_dis_buf += push_dis
                    # print(push_dis)
                if 300 <= self.progress_buf[0] < 350 and self.ctrl == 3:
                    rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
                    hand_base_rot = quat_mul(self.states["hand_base_rot"], rotate_for_align)
                    grasp_pos = self.states["cubeA_pos"].clone()
                    grasp_pos[:, 1] += 0.07
                    grasp_pos[:, 2] += 0.08
                    pos_err = (grasp_pos - self.states["fingertip_pos"][:, 12:])
                    rot_err = orientation_error(self.states["cubeA_rot"], hand_base_rot)
                    dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)
                    
                    u_arm = control_ik(
                        self._j_eef,
                        self.device,
                        dpose,
                        self.num_envs,
                    )
                    self.cur_targets[:, :6] = self._q[:, :6] + 0.5*u_arm
                else:
                    arm_start_dof = self.ur5_default_dof_pos[:].repeat(self.num_envs, 1)
                    self.cur_targets[:, :] = self._q[:, :] + 0.25 * (arm_start_dof - self._q[:, :])



            elif 400 <= self.progress_buf[0] < 850:
                if self.heuristic:
                    grasp_pos = self.states["cubeA_pos"].clone()
                    if 400 <= self.progress_buf[0] < 600:
                        grasp_pos[:, 2] += 0.25
                    elif 600 <= self.progress_buf[0] < 750:
                        if self.ctrl == 1:
                            grasp_pos[:, 0] -= 0.15
                        else:
                            grasp_pos[:, 1] -= 0.15
                        grasp_pos[:, 2] += 0.05
                    elif 750 <= self.progress_buf[0] < 850:
                        grasp_pos[:, 2] += 0.04
                    pos_err = (grasp_pos - self.states["fingertip_pos"][:, 12:])
                    rot_err = orientation_error(self.states["cubeA_rot"], self.states["hand_base_rot"])
                    dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)
                    
                    u_arm = control_ik(
                        self._j_eef,
                        self.device,
                        dpose,
                        self.num_envs,
                    )
                    self.cur_targets[:, :6] = self._q[:, :6] + 0.5*u_arm

                else:
                    edge_action = torch.zeros((self.num_envs, 12), device=self.device)
                    for env_id in range(self.num_envs):
                        action = self.execute_policy_list[self.policy_num[env_id]].predict(observation=torch.clamp(self.execute_obs_buf, -5, 5).to(self.device), deterministic=True)
                        edge_action[env_id] = action[env_id]

                    # arm
                    u_arm = edge_action[:, :6]
                    u_arm = u_arm * self.dt * 4
                    self.cur_targets[:, :6] = self._q[:, :6] + u_arm

                    # hand
                    if self.fixedhand:
                        self.cur_targets[:, self.actuated_dof_indices] = torch.tensor([0.3, 0.3, 0.3, 0.3, 0.0, 0.5], device=self.device).repeat(self.num_envs, 1)
                    else:
                        u_hand = edge_action[:, 6:]
                        self.cur_targets[:, self.actuated_dof_indices] = scale(
                            u_hand, 
                            self.dof_lower_limits[self.actuated_dof_indices], 
                            self.dof_upper_limits[self.actuated_dof_indices])
                        
                    self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                        self.cur_targets[:, self.actuated_dof_indices], 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])

            elif 850 <= self.progress_buf[0] < 950:
                # hand
                u_hand = torch.tensor([1.7, 1.7, 1.7, 1.7, 0.5, 1.3], device=self.device).repeat(self.num_envs, 1)
                # self.cur_targets[:, self.actuated_dof_indices] = scale(
                #     u_hand, 
                #     self.dof_lower_limits[self.actuated_dof_indices], 
                #     self.dof_upper_limits[self.actuated_dof_indices])
                self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                    u_hand, 
                    self.dof_lower_limits[self.actuated_dof_indices], 
                    self.dof_upper_limits[self.actuated_dof_indices])

            else:
                if self.ctrl == 1:
                    arm_target_dof = torch.tensor([1.6700, 0.1878, -1.9580, 0.1007, 2.3513, 3.0006], device=self.device).repeat(self.num_envs, 1)
                elif self.ctrl == 3:
                    arm_target_dof = torch.tensor([1.9184, -0.0355, -0.9706, -0.8788, 2.3011, 1.1051], device=self.device).repeat(self.num_envs, 1)
                self.cur_targets[:, :6] = self._q[:, :6] + 0.1 * (arm_target_dof[:, :] - self._q[:, :6])
                
                u_hand = torch.tensor([1.7, 1.7, 1.7, 1.7, 0.5, 1.3], device=self.device).repeat(self.num_envs, 1)
                # self.cur_targets[:, self.actuated_dof_indices] = scale(
                #     u_hand, 
                #     self.dof_lower_limits[self.actuated_dof_indices], 
                #     self.dof_upper_limits[self.actuated_dof_indices])
                self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                    u_hand, 
                    self.dof_lower_limits[self.actuated_dof_indices], 
                    self.dof_upper_limits[self.actuated_dof_indices])
        elif self.ctrl == 2:
            if self.progress_buf[0] < 300:
                if self.heuristic:
                    rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
                    hand_base_rot = quat_mul(self.states["hand_base_rot"], rotate_for_align)

                    grasp_pos = self.states["cubeA_pos"].clone()
                    if self.progress_buf[0] < 100:
                        grasp_pos[:, 0] += 0.04
                        grasp_pos[:, 2] += 0.08
                    elif 100 <= self.progress_buf[0]:
                        grasp_pos = self.states["target_pos"].clone()
                        grasp_pos[:, 0] += 0.04
                        grasp_pos[:, 2] += 0.08
                    pos_err = (grasp_pos - self.states["fingertip_pos"][:, 12:])
                    rot_err = orientation_error(self.states["cubeA_rot"], hand_base_rot)
                    dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)
                    
                    u_arm = control_ik(
                        self._j_eef,
                        self.device,
                        dpose,
                        self.num_envs,
                    )
                    self.cur_targets[:, :6] = self._q[:, :6] + 0.7*u_arm

                else:
                    push_action = torch.zeros((self.num_envs, 12), device=self.device)
                    for env_id in range(self.num_envs):
                        action = self.push_policy_list[self.policy_num[env_id]].predict(observation=torch.clamp(self.obs_buf, -5, 5).to(self.device), deterministic=True)
                        push_action[env_id] = action[env_id]

                    # arm
                    u_arm = push_action[:, :6]
                    u_arm = u_arm * self.dt * 4
                    self.cur_targets[:, :6] = self._q[:, :6] + u_arm

                    # hand
                    u_hand = push_action[:, 6:]
                    self.cur_targets[:, self.actuated_dof_indices] = scale(
                        u_hand, 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])
                    self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                        self.cur_targets[:, self.actuated_dof_indices], 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])
                
            elif 300 <= self.progress_buf[0] < 400:
                if self.progress_buf[0] == 300:
                    # cal PTE
                    push_dis = torch.norm(self.states["cubeA_pos"][:, :2] - self.target_pos[:, :2], dim=-1)
                    self.push_dis_buf += push_dis
                    # print(push_dis)
                arm_start_dof = self.ur5_default_dof_pos[:].repeat(self.num_envs, 1)
                self.cur_targets[:, :] = self._q[:, :] + 0.25 * (arm_start_dof - self._q[:, :])

            elif 400 <= self.progress_buf[0] < 1100:
                if self.heuristic:
                    rotate_for_align = to_torch([0, 1, 0, 0], device=self.device).repeat(self.num_envs, 1)
                    hand_base_rot = quat_mul(self.states["hand_base_rot"], rotate_for_align)

                    grasp_pos = self.states["cubeA_pos"].clone()
                    if 400 <= self.progress_buf[0] < 550:
                        grasp_pos[:, 1] -= 0.1
                        # grasp_pos[:, 2] -= 0.01
                        u_hand = torch.tensor([1.5, 1.5, 1.5, 1.5, 0.1, 1.3], device=self.device).repeat(self.num_envs, 1)
                    elif 550 <= self.progress_buf[0] <= 650:
                        grasp_pos[:, 1] -= 0.04
                        grasp_pos[:, 2] += 0.05
                        u_hand = torch.tensor([1.3, 1.3, 1.3, 1.3, 0.1, 1.3], device=self.device).repeat(self.num_envs, 1)
                    else:
                        rotate_for_align = to_torch([0, 0.9238795, 0.3826834, 0], device=self.device).repeat(self.num_envs, 1)
                        hand_base_rot = quat_mul(self.states["hand_base_rot"], rotate_for_align)
                        grasp_pos[:, 1] -= 0.06
                        grasp_pos[:, 2] += 0.07
                        # lifted = torch.where(self.states["cubeA_pos"][:, 2] > 1.08, True, False)
                        u_hand = torch.tensor([0.6, 0.6, 0.6, 0.6, 0.0, 1.3], device=self.device).repeat(self.num_envs, 1)
                        
                    
                    # elif 750 <= self.progress_buf[0] < 850:
                    #     grasp_pos[:, 2] += 0.04
                    pos_err = (grasp_pos - self.states["fingertip_pos"][:, 12:])
                    rot_err = orientation_error(self.states["cubeA_rot"], hand_base_rot)
                    dpose = torch.cat([pos_err, rot_err], -1).unsqueeze(-1)
                    
                    u_arm = control_ik(
                        self._j_eef,
                        self.device,
                        dpose,
                        self.num_envs,
                    )
                    self.cur_targets[:, :6] = self._q[:, :6] + 0.5*u_arm

                    self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                        u_hand, 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])
                    
                else:
                    wall_action = torch.zeros((self.num_envs, 12), device=self.device)
                    for env_id in range(self.num_envs):
                        action = self.execute_policy_list[self.policy_num[env_id]].predict(observation=torch.clamp(self.execute_obs_buf, -5, 5).to(self.device), deterministic=True)
                        wall_action[env_id] = action[env_id]

                    # arm
                    u_arm = wall_action[:, :6]
                    u_arm = u_arm * self.dt * 4
                    self.cur_targets[:, :6] = self._q[:, :6] + u_arm

                    # hand
                    if self.fixedhand:
                        self.cur_targets[:, self.actuated_dof_indices] = torch.tensor([0.3, 0.3, 0.3, 0.3, 0.0, 0.5], device=self.device).repeat(self.num_envs, 1)
                    else:
                        u_hand = wall_action[:, 6:]
                        self.cur_targets[:, self.actuated_dof_indices] = scale(
                            u_hand, 
                            self.dof_lower_limits[self.actuated_dof_indices], 
                            self.dof_upper_limits[self.actuated_dof_indices])
                        
                    self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                        self.cur_targets[:, self.actuated_dof_indices], 
                        self.dof_lower_limits[self.actuated_dof_indices], 
                        self.dof_upper_limits[self.actuated_dof_indices])

            elif 1100 <= self.progress_buf[0] < 1200:
                # hand
                u_hand = torch.tensor([1.7, 1.7, 1.7, 1.7, 0.5, 1.3], device=self.device).repeat(self.num_envs, 1)
                # self.cur_targets[:, self.actuated_dof_indices] = scale(
                #     u_hand, 
                #     self.dof_lower_limits[self.actuated_dof_indices], 
                #     self.dof_upper_limits[self.actuated_dof_indices])
                self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                    u_hand, 
                    self.dof_lower_limits[self.actuated_dof_indices], 
                    self.dof_upper_limits[self.actuated_dof_indices])

            else:
                arm_target_dof = torch.tensor([1.4284, 0.1458, -0.3429, -1.2326, 2.3461, 1.8], device=self.device).repeat(self.num_envs, 1)
                self.cur_targets[:, :6] = self._q[:, :6] + 0.1 * (arm_target_dof[:, :] - self._q[:, :6])
                
                u_hand = torch.tensor([1.7, 1.7, 1.7, 1.7, 0.5, 1.3], device=self.device).repeat(self.num_envs, 1)
                # self.cur_targets[:, self.actuated_dof_indices] = scale(
                #     u_hand, 
                #     self.dof_lower_limits[self.actuated_dof_indices], 
                #     self.dof_upper_limits[self.actuated_dof_indices])
                self.cur_targets[:, self.actuated_dof_indices] = tensor_clamp(
                    u_hand, 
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

        #m7
        #self.add_debug_lines(self.envs[0], self.states["lift_targets_pos"][0], self.states["cubeA_rot"][0], line_width=2)
        # self.add_debug_lines(self.envs[0], self.states["cubeA_pos"][0], self.states["cubeA_rot"][0], line_width=2)
        # middle = (self.middle_fingertip_pos[0] + self.thumb_fingertip_pos[0]) / 2
        # self.add_debug_lines(self.envs[0], middle, self.states["cubeA_rot"][0], line_width=2)
        # self.add_debug_lines(self.envs[0], self.thumb_fingertip_pos[0], self.states["hand_base_rot"][0], line_width=2)
        self.add_debug_lines(self.envs[0], self.states["target_pos"][0], self.states["cubeA_rot"][0], line_width=2)
        # self.add_debug_lines(self.envs[0], self.states["push_pos"][0], self.states["cubeA_rot"][0], line_width=2)
        # self.add_debug_lines(self.envs[0], self.states["target_pos"][0], self.states["cubeA_rot"][0], line_width=5)
        self.add_debug_lines(self.envs[0], self.states["cubeA_pos"][0], self.states["cubeA_rot"][0], line_width=2)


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


#@torch.jit.script
def compute_ur5_reward(
    reset_buf, progress_buf, actions, states, reward_settings, max_episode_length
):
    #m6
    # type: (Tensor, Tensor, Tensor, Dict[str, Tensor], Dict[str, float], float) -> Tuple[Tensor, Tensor]
    # Compute distance from cube to target lift position
    push_pos_dist = torch.norm(states["cubeA_pos"][:, 0:2] - states["target_pos"][:, 0:2], p=2, dim=-1)
    push_pos_dist = torch.clamp(push_pos_dist - 0.01, 0, None)

    # Compute distance from cube to target grasp position
    # grasp_pos_dist = states["cubeA_pos"][:, 2] - 1.3
    fall_penalty = torch.where(states["cubeA_pos"][:, 2] < 1.0, 1, 0)

    # Fingerpos
    # thumb_fingertip_pos = states["fingertip_pos"][:, 12:]
    # index_fingertip_pos = states["fingertip_pos"][:, :3]
    middle_fingertip_pos = states["fingertip_pos"][:, 3:6]
    # ring_fingertip_pos = states["fingertip_pos"][:, 6:9]
    # pinky_fingertip_pos = states["fingertip_pos"][:, 9:12]

    # 手指距离手心太近惩罚
    th_q = torch.clamp(states["q"][:, 7] - 0.5, 0, None)
    imrp_q = torch.clamp(states["q"][:, [10, 12, 14, 16]] - 1, 0, None)
    penalty = torch.sum(imrp_q, dim=-1) + 2 * torch.sum(th_q, dim=-1)

    push_finger_dis = torch.norm(middle_fingertip_pos - states["push_pos"], p=2, dim=-1)
    push_flag = torch.where(push_pos_dist < 0.01, -1, 1)
    touch_flag = torch.where(push_finger_dis < 0.03, 1, 0)

    # REWARD
    # push_reward = touch_flag * (- 10 * push_pos_dist) - 5 * push_finger_dis * push_flag - 10 * penalty
    push_reward = torch.exp( - 10 * push_pos_dist - 5 * push_finger_dis  - 10 * penalty)
    # print("-----------------------------------------------")
    # print("obj pos: ", states["cubeA_pos"][0, 0:2])
    # print("target pos: ", states["target_pos"][0, :2])
    # #print(fall_penalty[0])
    # print(push_pos_dist[0])
    # print(push_finger_dis[0])
    # print(penalty[0])
    rewards = push_reward - fall_penalty
    # print("reward: ", rewards[0].item())

    # Compute resets
    # reset_buf = torch.where(fall_penalty > 0, torch.ones_like(reset_buf), reset_buf)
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

def scale_m(data_list, min_val, max_val):   
    return (data_list - min_val) / (max_val - min_val)

def unscale_m(normalized_data, min_val, max_val):
    return normalized_data * (max_val - min_val) + min_val

####################################################################################
# 两个模型连起来（写死）Ur5eCombine
# 在/home/admin01/anaconda3/envs/prefetch/lib/python3.8/site-packages/rl_games/algos_torch/running_mean_std.py
# def forward(self, input, denorm=False, mask=None):
#         self.training = False######################################
#         if self.training:
#             if mask is not None:
#                 mean, var = torch_ext.get_mean_std_with_masks(input, mask)
#             else:
#                 mean = input.mean(self.axis) # along channel axis
#                 var = input.var(self.axis)
#             self.running_mean, self.running_var, self.count = self._update_mean_var_count_from_moments(self.running_mean, self.running_var, self.count, 
#                                                     mean, var, input.size()[0] )
# 中强制让self.training=False
# 不知道为什么自己load模型会变成True

# 全*18
# success rate:  tensor(0.0367, device='cuda:0')
# success rate:  tensor(0.0139, device='cuda:0')
# success rate:  tensor(0.0283, device='cuda:0')
# success rate:  tensor(0.0317, device='cuda:0')
# success rate:  tensor(0.0194, device='cuda:0')
# success rate:  tensor(0.0339, device='cuda:0')
# success rate:  tensor(0.0322, device='cuda:0')
# success rate:  tensor(0.0039, device='cuda:0')
# success rate:  tensor(0.0011, device='cuda:0')
# success rate:  tensor(0.0372, device='cuda:0')
# success rate:  tensor(0.0111, device='cuda:0')
# success rate:  tensor(0.0289, device='cuda:0')
# success rate:  tensor(0.0289, device='cuda:0')
# success rate:  tensor(0.0161, device='cuda:0')
# success rate:  tensor(0.0306, device='cuda:0')
# success rate:  tensor(0.0250, device='cuda:0')
# success rate:  tensor(0.0028, device='cuda:0')
# success rate:  tensor(0.0006, device='cuda:0')