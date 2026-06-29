"""
RLlib-compatible CityLearn environment wrapper for MAPPO.

Unlike `envs/rllib_env.py` (used by IPPO/IPPO-SP), each agent's
observation here is a Dict with two keys:
  "obs"   - the agent's own local observation (consumed by the actor)
  "state" - the concatenation of ALL agents' local observations
            (consumed by the centralized critic, see
            `algos/mappo.py::MAPPOTorchRLModule`)

This is what makes MAPPO a CTDE (Centralized Training, Decentralized
Execution) method: the critic sees everyone's observations during
training, but at execution time only the actor (which only ever sees
"obs") is actually deployed.

See `envs/rllib_env.py` for the note on why `CustomReward_MA` is now
imported from `common.rewards` rather than written out via `%%writefile`
to a standalone module — the same reasoning applies here.
"""
import numpy as np
from gymnasium.spaces import Dict as GymDict, Box
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper

from common.rewards import CustomReward_MA


class RllibCityLearnEnv(MultiAgentEnv):
    """
    RLlib-compatible wrapper for CityLearn (Ray 2.x / MAPPO).
    Each agent observation is a Dict with:
      "obs"   - local observation (for the actor)
      "state" - concatenation of all agents' observations (for the centralized critic)
    """

    def __init__(self, config: dict):
        schema_path = config["schema"]
        buildings = config.get("buildings")
        episode_limit = config.get("episode_limit", 1440)
        start_timestep = config.get("simulation_start_time_step")
        end_timestep = config.get("simulation_end_time_step")

        base_env = CityLearnEnv(
            schema=schema_path,
            reward_function=CustomReward_MA,
            central_agent=False,
            buildings=buildings,
            simulation_start_time_step=start_timestep,
            simulation_end_time_step=end_timestep,
        )
        self.env = NormalizedObservationWrapper(base_env)

        building_names = [b.name for b in self.env.unwrapped.buildings]
        num_agents = len(building_names)
        self._agent_ids = set(building_names)
        self.possible_agents = list(building_names)

        super().__init__()

        self._num_agents = num_agents
        self._episode_limit = episode_limit
        self._obs_space_in_preferred_format = True
        self._action_space_in_preferred_format = True

        self.env.reset()

        # Local obs dims per agent (needed to build the global state space)
        local_spaces = [
            Box(
                low=self.env.observation_space[i].low,
                high=self.env.observation_space[i].high,
                shape=self.env.observation_space[i].shape,
                dtype=np.float32,
            )
            for i in range(num_agents)
        ]
        local_obs_dim = local_spaces[0].shape[0]  # homogeneous agents
        global_obs_dim = local_obs_dim * num_agents

        # Each agent sees: its own local obs + the full global state
        self.observation_space = GymDict({
            building: GymDict({
                "obs": local_spaces[i],
                "state": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(global_obs_dim,),
                    dtype=np.float32,
                ),
            })
            for i, building in enumerate(building_names)
        })

        self.action_space = GymDict({
            building: self.env.action_space[i]
            for i, building in enumerate(building_names)
        })

    def _build_obs_dict(self, obs_list):
        """Convert CityLearn obs_list into per-agent {obs, state} dicts."""
        building_names = [b.name for b in self.env.unwrapped.buildings]
        local_obs = [np.array(obs_list[i], dtype=np.float32) for i in range(self._num_agents)]
        global_state = np.concatenate(local_obs)  # shape: (global_obs_dim,)
        return {
            building: {
                "obs": local_obs[i],
                "state": global_state,
            }
            for i, building in enumerate(building_names)
        }

    def reset(self, *, seed=None, options=None):
        obs_list, _ = self.env.reset()
        obs_dict = self._build_obs_dict(obs_list)
        building_names = [b.name for b in self.env.unwrapped.buildings]
        info_dict = {building: {} for building in building_names}
        return obs_dict, info_dict

    def step(self, action_dict):
        building_names = [b.name for b in self.env.unwrapped.buildings]

        action_list = [
            [action_dict[building]]
            for building in building_names
        ]

        obs_list, reward_list, terminated, truncated, _ = self.env.step(action_list)

        done = terminated or truncated
        obs_dict = self._build_obs_dict(obs_list)
        reward_dict = {building: reward_list[i] for i, building in enumerate(building_names)}

        terminated_dict = {building: done for building in building_names}
        terminated_dict["__all__"] = done

        truncated_dict = {building: False for building in building_names}
        truncated_dict["__all__"] = False

        info_dict = {building: {} for building in building_names}

        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict
