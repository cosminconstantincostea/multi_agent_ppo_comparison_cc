"""
RLlib-compatible CityLearn environment wrapper used by both IPPO and
IPPO-SP. (MAPPO needs a different wrapper that also exposes a
centralized-critic "state" — see `envs/rllib_env_mappo.py`.)

In the original notebooks, the reward class this wrapper depends on
(`CustomReward_MA`) was written out via a Jupyter `%%writefile` magic to
`/content/custom_reward.py` specifically so Ray's worker processes could
import it as a real module (Ray workers can't see classes defined inline
in a notebook's `__main__` namespace). Since this repo already puts
`CustomReward_MA` in a proper importable module (`common/rewards.py`),
that workaround is no longer needed — just import it normally, and it
will be importable by Ray workers as long as the `common` package is on
the path of every worker (true by default for local/single-node Ray; for
multi-node Ray clusters, make sure this package is installed/synced to
all nodes).
"""
import numpy as np
from gymnasium.spaces import Dict as GymDict, Box
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper

from common.rewards import CustomReward_MA


class RllibCityLearnEnv(MultiAgentEnv):
    """
    RLlib-compatible wrapper for CityLearn (Ray 2.x compatible).
    Uses building names as agent IDs.
    """

    def __init__(self, config: dict):
        # CRITICAL: Initialize _agent_ids BEFORE calling super().__init__()
        schema_path = config["schema"]
        buildings = config.get("buildings")  # Can be None (use all) or list of building names
        episode_limit = config.get("episode_limit", 1440)
        start_timestep = config.get("simulation_start_time_step")
        end_timestep = config.get("simulation_end_time_step")

        # Create base CityLearn environment
        base_env = CityLearnEnv(
            schema=schema_path,
            reward_function=CustomReward_MA,
            central_agent=False,  # IPPO/IPPO-SP: decentralized
            buildings=buildings,
            simulation_start_time_step=start_timestep,
            simulation_end_time_step=end_timestep,
        )

        # Apply normalization wrapper
        self.env = NormalizedObservationWrapper(base_env)

        # Get actual building names from environment
        building_names = [b.name for b in self.env.unwrapped.buildings]
        num_agents = len(building_names)
        self._agent_ids = set(building_names)
        self.possible_agents = list(building_names)

        super().__init__()

        self._num_agents = num_agents
        self._episode_limit = episode_limit

        # Tell RLlib our spaces are already in the preferred format
        self._obs_space_in_preferred_format = True
        self._action_space_in_preferred_format = True

        # Initialize environment to populate spaces
        self.env.reset()

        # Create observation and action spaces using building names
        self.observation_space = GymDict({
            building: Box(
                low=self.env.observation_space[i].low,
                high=self.env.observation_space[i].high,
                shape=self.env.observation_space[i].shape,
                dtype=np.float32,
            )
            for i, building in enumerate(building_names)
        })

        self.action_space = GymDict({
            building: self.env.action_space[i]
            for i, building in enumerate(building_names)
        })

    def reset(self, *, seed=None, options=None):
        """
        Reset the environment (Gymnasium API: returns obs, info).
        """
        obs_list, _ = self.env.reset()

        building_names = [b.name for b in self.env.unwrapped.buildings]
        obs_dict = {
            building: np.array(obs_list[i], dtype=np.float32)
            for i, building in enumerate(building_names)
        }

        info_dict = {building: {} for building in building_names}

        return obs_dict, info_dict

    def step(self, action_dict):
        """
        Step the environment (Gymnasium API: returns 5 values).
        """
        building_names = [b.name for b in self.env.unwrapped.buildings]

        # Convert action dict to list (maintain building order)
        action_list = [
            [action_dict[building]]  # Wrap in list for CityLearn
            for building in building_names
        ]

        # Step environment (Gymnasium returns 5 values)
        obs_list, reward_list, terminated, truncated, info = self.env.step(action_list)

        # Combine terminated and truncated
        done = terminated or truncated

        obs_dict = {building: np.array(obs_list[i], dtype=np.float32) for i, building in enumerate(building_names)}
        reward_dict = {building: reward_list[i] for i, building in enumerate(building_names)}

        terminated_dict = {building: done for building in building_names}
        terminated_dict["__all__"] = done

        truncated_dict = {building: False for building in building_names}
        truncated_dict["__all__"] = False

        info_dict = {building: {} for building in building_names}

        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict
