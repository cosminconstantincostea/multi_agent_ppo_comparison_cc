"""
Cross-algorithm results comparison: loads the trained Baseline, RBC,
PPO, IPPO, IPPO-SP, and MAPPO models/policies, runs each through a
deterministic rollout on the test window, and produces the comparison
KPI tables, load/SoC plots, and flatness-improvement tables used in the
thesis (e.g. Table 5.3, Figures 5.9-5.11).

Usage:
    python scripts/run_results_comparison.py --season winter --ppo-model-path /path/to/best_model.zip

This consolidates the genuinely unique content of the original
`wResults.ipynb` / `sResults.ipynb` notebooks. Those notebooks also
re-pasted the ENTIRE training pipeline for all four algorithms inline
(every cell from the individual PPO/IPPO/IPPO-SP/MAPPO notebooks,
verbatim) before getting to the comparison logic below — that
duplication has been removed here since this repo already has each
algorithm's real implementation in `algos/` and `envs/`. Only the
load-trained-model-and-evaluate logic that was actually unique to the
Results notebooks is kept.

NOTE on a real latent bug found and fixed here: in the original
notebook, the IPPO-SP rollout's `agent_ids = list(test_env_ippo.get_agent_ids())`
referenced the *previous* cell's IPPO environment variable instead of
its own `test_env_ippo_shared` — harmless in practice only because both
environments happen to have the same building set / agent IDs, but a
real stale-reference bug nonetheless. Fixed below to reference the
correct environment.
"""
import argparse
import time

import numpy as np
import torch
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPO as RLlibPPO
from ray.rllib.core.columns import Columns
from stable_baselines3 import PPO as SB3PPO

from citylearn.citylearn import CityLearnEnv
from citylearn.agents.base import BaselineAgent
from citylearn.agents.rbc import HourRBC
from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper

import configs.base as base_cfg
from common.env_utils import select_buildings
from common.rewards import CustomReward
from common.kpis import compute_flatness_building_and_district
from common.plotting import plot_simulation_summary
from envs.rllib_env import RllibCityLearnEnv
from envs.rllib_env_mappo import RllibCityLearnEnv as RllibCityLearnEnvMAPPO


# Action map used for the rule-based control (RBC) baseline.
RBC_ACTION_MAP = {
    1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0,
    8: 0.10, 9: 0.10, 10: 0.10, 11: 0.10, 12: 0.10,
    13: 0.15, 14: 0.15, 15: 0.15,
    16: 0.05, 17: 0.0,
    18: -0.10, 19: -0.20, 20: -0.20, 21: -0.10, 22: -0.10, 23: -0.10, 24: -0.10,
}


def run_baseline(buildings_test, schema, test_start, test_end):
    """Runs the do-nothing BaselineAgent for reference."""
    baseline_env = CityLearnEnv(
        schema,
        central_agent=True,
        buildings=buildings_test,
        active_observations=base_cfg.ACTIVE_OBSERVATIONS,
        simulation_start_time_step=test_start,
        simulation_end_time_step=test_end,
    )
    baseline_model = BaselineAgent(baseline_env)

    observations, _ = baseline_env.reset()
    start = time.perf_counter()
    while not baseline_env.terminated:
        actions = baseline_model.predict(observations)
        observations, _, _, _, _ = baseline_env.step(actions)
    print(f"Baseline rollout: {time.perf_counter() - start:.2f}s")

    return baseline_env


def run_rbc(buildings_test, schema, test_start, test_end):
    """Runs the rule-based control (RBC) baseline."""
    rbc_env = CityLearnEnv(
        schema,
        central_agent=False,
        buildings=buildings_test,
        active_observations=base_cfg.ACTIVE_OBSERVATIONS,
        simulation_start_time_step=test_start,
        simulation_end_time_step=test_end,
    )
    rbc_model = HourRBC(rbc_env, action_map=RBC_ACTION_MAP)
    observations, _ = rbc_env.reset()

    while not rbc_env.terminated:
        actions = rbc_model.predict(observations)
        observations, _, _, _, _ = rbc_env.step(actions)

    print("RBC rollout complete")
    return rbc_env


def run_ppo(model_path, buildings_test, schema, test_start, test_end, random_seed):
    """Loads a trained single-agent PPO (SB3) model and runs the test rollout."""
    test_env = CityLearnEnv(
        buildings=buildings_test,
        schema=schema,
        active_observations=base_cfg.ACTIVE_OBSERVATIONS,
        simulation_start_time_step=test_start,
        simulation_end_time_step=test_end,
        central_agent=True,
        reward_function=CustomReward,
        random_seed=random_seed,
    )
    test_env = NormalizedObservationWrapper(test_env)
    test_env = StableBaselines3Wrapper(test_env)

    model = SB3PPO.load(model_path)

    observations, _ = test_env.reset()
    action_list = []
    reward_list = []

    while not test_env.unwrapped.terminated:
        actions, _ = model.predict(observations, deterministic=True)
        observations, reward, _, _, _ = test_env.step(actions)
        action_list.append(actions)
        reward_list.append(reward)

    print(f"PPO test rollout: mean action={np.mean(action_list):.4f}, "
          f"reward std={np.std(reward_list):.4f}")

    return test_env, action_list


def _rollout_rllib_independent(algo, env, agent_ids):
    """Deterministic rollout for IPPO / IPPO-SP (flat obs tensor per agent).

    For IPPO, each agent_id has its own module key. For IPPO-SP, every
    agent maps to the single "shared_policy" module key — handled below
    by falling back to "shared_policy" when agent_id isn't itself a
    module key.
    """
    obs, _ = env.reset()
    terminated = {"__all__": False}
    truncated = {"__all__": False}
    step_count = 0

    per_agent_rewards = {agent_id: [] for agent_id in agent_ids}
    combined_rewards = []

    while not (terminated["__all__"] or truncated["__all__"]):
        actions = {}
        for agent_id in obs.keys():
            obs_tensor = {Columns.OBS: torch.FloatTensor(obs[agent_id]).unsqueeze(0)}
            module_key = agent_id if agent_id in algo.env_runner.module else "shared_policy"
            with torch.no_grad():
                out = algo.env_runner.module[module_key].forward_inference(obs_tensor)
            dist_inputs = out[Columns.ACTION_DIST_INPUTS]
            action = dist_inputs[..., :dist_inputs.shape[-1] // 2].squeeze(0).numpy()
            actions[agent_id] = action

        obs, rewards, terminated, truncated, _ = env.step(actions)

        for agent_id in agent_ids:
            per_agent_rewards[agent_id].append(rewards.get(agent_id, 0.0))
        combined_rewards.append(sum(rewards.values()))
        step_count += 1

    _print_rollout_summary(step_count, combined_rewards, per_agent_rewards, agent_ids)
    return env


def _rollout_mappo(algo, env, agent_ids):
    """Deterministic rollout for MAPPO ({"obs", "state"} dict per agent,
    single shared_policy module with a centralized critic)."""
    obs, _ = env.reset()
    terminated = {"__all__": False}
    truncated = {"__all__": False}
    step_count = 0

    per_agent_rewards = {agent_id: [] for agent_id in agent_ids}
    combined_rewards = []

    while not (terminated["__all__"] or truncated["__all__"]):
        actions = {}
        for agent_id in obs.keys():
            agent_obs = obs[agent_id]  # {"obs": np.array, "state": np.array}
            obs_tensor = {
                Columns.OBS: {
                    "obs": torch.FloatTensor(agent_obs["obs"]).unsqueeze(0),
                    "state": torch.FloatTensor(agent_obs["state"]).unsqueeze(0),
                }
            }
            with torch.no_grad():
                out = algo.env_runner.module["shared_policy"].forward_inference(obs_tensor)
            dist_inputs = out[Columns.ACTION_DIST_INPUTS]
            action = dist_inputs[..., :dist_inputs.shape[-1] // 2].squeeze(0).numpy()
            actions[agent_id] = action

        obs, rewards, terminated, truncated, _ = env.step(actions)

        for agent_id in agent_ids:
            per_agent_rewards[agent_id].append(rewards.get(agent_id, 0.0))
        combined_rewards.append(sum(rewards.values()))
        step_count += 1

    _print_rollout_summary(step_count, combined_rewards, per_agent_rewards, agent_ids)
    return env


def _print_rollout_summary(step_count, combined_rewards, per_agent_rewards, agent_ids):
    print(f"\nEpisode length:          {step_count} steps")
    print(f"Combined total reward:   {sum(combined_rewards):.4f}")
    print(f"Combined mean reward:    {np.mean(combined_rewards):.4f}")
    print("\nPer-agent rewards:")
    for agent_id in agent_ids:
        total = sum(per_agent_rewards[agent_id])
        mean = np.mean(per_agent_rewards[agent_id])
        std = np.std(per_agent_rewards[agent_id])
        print(f"  {agent_id}: total={total:.4f}  mean/step={mean:.4f}  std={std:.4f}")


def run_ippo_family(exp_root, checkpoint_subdir, buildings_test, schema,
                     test_start, test_end, env_name="CityLearnIPPO-v0"):
    """Loads a trained IPPO or IPPO-SP checkpoint and runs the test rollout."""
    if ray.is_initialized():
        ray.shutdown()
    ray.init(ignore_reinit_error=True, num_cpus=2, num_gpus=0)

    def env_creator(config):
        return RllibCityLearnEnv(config)

    register_env(env_name, env_creator)

    checkpoint_dir = f"{exp_root}/{checkpoint_subdir}"
    print(checkpoint_dir)
    algo = RLlibPPO.from_checkpoint(checkpoint_dir)
    print("Algo restored successfully")

    test_env_config = {
        "schema": schema,
        "buildings": buildings_test,
        "simulation_start_time_step": test_start,
        "simulation_end_time_step": test_end,
        "episode_limit": test_end - test_start + 1,
    }
    test_env = env_creator(test_env_config)
    agent_ids = list(test_env.get_agent_ids())

    _rollout_rllib_independent(algo, test_env, agent_ids)

    return test_env


def run_mappo(exp_root, checkpoint_subdir, buildings_test, schema,
              test_start, test_end, env_name="CityLearnMAPPO-v0"):
    """Loads a trained MAPPO checkpoint and runs the test rollout."""
    if ray.is_initialized():
        ray.shutdown()
    ray.init(ignore_reinit_error=True, num_cpus=2, num_gpus=0)

    def env_creator(config):
        return RllibCityLearnEnvMAPPO(config)

    register_env(env_name, env_creator)

    checkpoint_dir = f"{exp_root}/{checkpoint_subdir}"
    print(checkpoint_dir)
    algo = RLlibPPO.from_checkpoint(checkpoint_dir)
    print("Algo restored successfully")

    test_env_config = {
        "schema": schema,
        "buildings": buildings_test,
        "simulation_start_time_step": test_start,
        "simulation_end_time_step": test_end,
        "episode_limit": test_end - test_start + 1,
    }
    test_env = env_creator(test_env_config)
    agent_ids = list(test_env.get_agent_ids())

    _rollout_mappo(algo, test_env, agent_ids)

    return test_env


def main():
    parser = argparse.ArgumentParser(description="Run cross-algorithm results comparison.")
    parser.add_argument('--season', choices=['summer', 'winter'], required=True)
    parser.add_argument('--ppo-model-path', required=True,
                         help='Path to the trained single-agent PPO best_model.zip')
    parser.add_argument('--ippo-checkpoint-subdir', default='ippo_best_checkpoint')
    parser.add_argument('--ippo-sp-checkpoint-subdir', default='ippo_best_checkpoint')
    parser.add_argument('--mappo-checkpoint-subdir', default='mappo_best_checkpoint')
    args = parser.parse_args()

    if args.season == 'winter':
        import configs.winter as season_cfg
    else:
        import configs.summer as season_cfg

    BUILDINGS_TEST = sorted(select_buildings(
        base_cfg.TEST_DATASET, base_cfg.BUILDING_COUNT, base_cfg.RANDOM_SEED,
    ))

    TEST_START = season_cfg.TEST_START_TIME_STEP
    TEST_END = season_cfg.TEST_END_TIME_STEP

    print("Running Baseline...")
    baseline_env = run_baseline(BUILDINGS_TEST, base_cfg.TEST_DATASET, TEST_START, TEST_END)

    print("\nRunning RBC...")
    rbc_env = run_rbc(BUILDINGS_TEST, base_cfg.TEST_DATASET, TEST_START, TEST_END)

    print("\nRunning PPO...")
    ppo_env, ppo_action_list = run_ppo(
        args.ppo_model_path, BUILDINGS_TEST, base_cfg.TEST_DATASET,
        TEST_START, TEST_END, base_cfg.RANDOM_SEED,
    )

    print("\nRunning MAPPO...")
    mappo_env = run_mappo(
        season_cfg.exp_root('MAPPO'), args.mappo_checkpoint_subdir,
        BUILDINGS_TEST, base_cfg.SCHEMA_PATH, TEST_START, TEST_END + 1,
    )

    print("\nRunning IPPO...")
    ippo_env = run_ippo_family(
        season_cfg.exp_root('IPPO'), args.ippo_checkpoint_subdir,
        BUILDINGS_TEST, base_cfg.SCHEMA_PATH, TEST_START, TEST_END,
        env_name="CityLearnIPPO-v0",
    )

    print("\nRunning IPPO-SP...")
    ippo_sp_env = run_ippo_family(
        season_cfg.exp_root('IPPO_SP'), args.ippo_sp_checkpoint_subdir,
        BUILDINGS_TEST, base_cfg.SCHEMA_PATH, TEST_START, TEST_END,
        env_name="CityLearnIPPOSP-v0",
    )
    # NOTE: agent_ids for the flatness/KPI comparison below are taken from
    # ippo_sp_env itself (fixed from the original notebook's stale
    # `test_env_ippo` reference — see module docstring).

    envs = {
        'Baseline': baseline_env,
        'RBC': rbc_env,
        'PPO': ppo_env,
        'MAPPO': mappo_env.env.unwrapped,
        'IPPO': ippo_env.env.unwrapped,
        'IPPO - SP': ippo_sp_env.env.unwrapped,
    }

    print("\nComputing flatness comparison...")
    building_df, district_df = compute_flatness_building_and_district(
        envs, baseline_name="Baseline", daily_average=True,
    )

    print("\nBuilding-level:")
    print(building_df)
    print("\nDistrict-level:")
    print(district_df)

    print("\nGenerating summary plots...")
    plot_simulation_summary(envs)


if __name__ == "__main__":
    main()
