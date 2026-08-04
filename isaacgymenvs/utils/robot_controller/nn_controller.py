import torch
import copy
import numpy as np
from .nn_builder import build_network
# from nn_builder import build_network
from rl_games.algos_torch import torch_ext

class NNController:
	def __init__(self, num_actors=1, config_path='./robot_controller/network.yaml', obs_dim=50, device="cuda:0"):
		self.model = build_network(config_path, obs_dim=obs_dim)
		self.one_step_obs_dim = obs_dim

		self.states = None
		self.device = device
		self.time_step = 0

	def _preproc_obs(self, obs_batch):
		if type(obs_batch) is dict:
			obs_batch = copy.copy(obs_batch)
			for k, v in obs_batch.items():
				if v.dtype == torch.uint8:
					obs_batch[k] = v.float() / 255.0
				else:
					obs_batch[k] = v
		else:
			if obs_batch.dtype == torch.uint8:
				obs_batch = obs_batch.float() / 255.0
		return obs_batch

	def predict(self, observation, deterministic=False):
		if type(observation) != torch.Tensor:
			observation = torch.from_numpy(observation).float()
		observation = observation.to(self.device)
		obs = self._preproc_obs(observation)
		input_dict = {
			'is_train': False,
			'prev_actions': None,
			'obs': obs,
			'rnn_states': self.states
		}
		with torch.no_grad():
			res_dict = self.model(input_dict)
		mu = res_dict['mus']
		action = res_dict['actions']
		self.states = res_dict['rnn_states']
		if deterministic:
			current_action = mu
		else:
			current_action = action

		self.last_action = current_action

		current_action = torch.clip(current_action, -1.0, 1.0)
		return current_action.detach()

	def load(self, fn):
		checkpoint = torch_ext.load_checkpoint(fn)
		# self.model.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
		self.model.load_state_dict(checkpoint['model'])
		self.model.to(self.device)
		


if __name__ == '__main__':
	policy = NNController(num_actors=1,
						  config_path='/home/admin01/src/IsaacGymEnvs/isaacgymenvs/utils/robot_controller/test_network.yaml', obs_dim=50)

	policy.load('./runs/Ur5eInspireEdge_move01_v3_after_v2/nn/A_97000_rew_524.90894.pth')

	for i in range(20):
		obs = torch.rand(2, 50)
		# obs = torch.tensor([[1.3471, 0.0690, -0.5135, 0.3641, 1.3284, 1.7487, 1.1424, 0.2578, 0.5153, 0.2871, 0.8149, 0.4716, 0.8127, 0.4701, 0.8626, 0.5050, 0.8842, 0.5201, 0.2662, 0.2266, 1.5448, 0.2668, 0.2186, 1.5280, 0.2606, 0.2056, 1.5109, 0.2566, 0.1915, 1.4968, 0.2447, 0.2318, 1.5412, 0.3195, 0.3234, -0.6575, 0.6008, 0., 0., 0., 0., 0., 0., -0.1000, -0.2000, 1.0520, -0.5000, -0.5000, 0.5000, 0.5000]])
		
		''' 
			Observation description: 
			
			DIMENSION |	DESCRIPTION	 |	PROGRAMMING HINT
			-------------------------------------------------------------------------------------------
			[0:17]:   |	current_qpos |	(SET BY USER. 			Set it by the previous protocol)
			[18:32]:  |	fingertip_pos
			[33:36]:  |	hand_base_rot
			[37:39]:  |	cubeA_linvel
			[40:42]:  |	cubeA_angle
			[43:45]:  |	grasp_targets_pos
			[46:49]:  |	grasp_targets_rot
		'''

		action = policy.predict(observation=np.clip(obs, -5, 5))[0]
		'''
			Action description: The network outputs a [-1, 1]^action_dim vector. 
		'''

		print(action)
