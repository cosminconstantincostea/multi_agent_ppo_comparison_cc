"""
Run entrypoint for IPPO (Independent PPO, RLlib) Optuna+ASHA optimization.

Usage:
    python scripts/run_ippo.py --season winter

This mirrors the original notebook's setup + Tuner-launch cells
(`wIPPO_Implementation_Optuna_2_1_Stable.ipynb`, cells ~44-48, ~87-94),
wired up to the parameterized `algos/ippo.py` instead of relying on
module-level globals.

NOTE on a real discrepancy found in the original notebook, preserved
faithfully here as a flag rather than silently fixed: the notebook calls
`auto_configure_resources_with_trials(...)` to *compute* a hardware-based
config, but then in the "full optimization" branch it overrides those
values with hardcoded constants (NUM_ENV_RUNNERS=2, NUM_CPUS=40,
MAX_CONCURRENT_TRIALS=10) instead of using the computed result. This
script reproduces that same hardcoded behavior by default
(`use_auto_config=False`); pass `--use-auto-config` to actually use the
auto-detected values instead.

NOTE on Ray + custom reward packaging: the original notebook wrote
`CustomReward_MA` out to a standalone `/content/custom_reward.py` via a
`%%writefile` cell, specifically so Ray worker processes (which run in
separate processes/containers) could import it as a real module. Since
this repo's `common.rewards.CustomReward_MA` is already a proper
importable module, that workaround isn't needed *as long as this
package is installed (e.g. `pip install -e .`) in the environment every
Ray worker runs in* — for local/single-machine Ray (the typical case on
a single Colab/VM GPU instance) this is automatic. If you move to a
multi-node Ray cluster, make sure the package is installed on every node.
"""
import argparse
import os
import subprocess

import ray
from ray.tune import Tuner, TuneConfig
from ray.tune.search.optuna import OptunaSearch
from ray.tune.schedulers import ASHAScheduler
from ray.air import RunConfig, FailureConfig
from ray.tune import with_resources
from ray.tune.execution.placement_groups import PlacementGroupFactory

import configs.base as base_cfg
from common.env_utils import select_buildings
from common.resources import auto_configure_resources_with_trials
from common.callbacks import DriveSync
from envs.rllib_env import RllibCityLearnEnv
from algos.ippo import make_train_ippo, define_search_space


def build_static_config(season: str, use_auto_config: bool) -> dict:
    if season == 'winter':
        import configs.winter as season_cfg
    elif season == 'summer':
        import configs.summer as season_cfg
    else:
        raise ValueError(f"Unknown season: {season!r}")

    BUILDINGS_TRAIN = sorted(select_buildings(
        base_cfg.TRAIN_DATASET, base_cfg.BUILDING_COUNT, base_cfg.RANDOM_SEED,
    ))
    BUILDINGS_TEST = sorted(select_buildings(
        base_cfg.TEST_DATASET, base_cfg.BUILDING_COUNT, base_cfg.RANDOM_SEED,
    ))

    # NOTE the "+1": this matches the original notebook exactly. RLlib's
    # env wrapper treats the end timestep as exclusive in a way that
    # needed a +1 offset relative to PPO/SB3's CityLearn wrapper — this
    # was consistent (not a typo) across all three RLlib-based notebooks
    # (IPPO, IPPO-SP, MAPPO).
    TRAIN_START_TIMESTEP = season_cfg.TRAIN_START_TIME_STEP
    TRAIN_END_TIMESTEP = season_cfg.TRAIN_END_TIME_STEP + 1
    EVAL_START_TIMESTEP = season_cfg.TEST_START_TIME_STEP
    EVAL_END_TIMESTEP = season_cfg.TEST_END_TIME_STEP + 1

    TOTAL_TIMESTEPS = TRAIN_END_TIMESTEP - TRAIN_START_TIMESTEP

    EXP_ROOT = season_cfg.exp_root('IPPO')
    LOCAL_ROOT = season_cfg.local_root('IPPO')
    os.makedirs(LOCAL_ROOT, exist_ok=True)

    N_EPOCHS = 100  # "full optimization" branch value from the original notebook
    GRACE_PERIOD = int(N_EPOCHS / 20)
    MIN_TRIALS_BEFORE_STOP = 54

    if use_auto_config:
        auto_cfg = auto_configure_resources_with_trials(
            num_trials=MIN_TRIALS_BEFORE_STOP,
            min_workers_per_trial=2,
            max_workers_per_trial=12,
            asha_reduction_factor=3,
            grace_period_fraction=0.25,
            verbose=True,
        )
        NUM_ENV_RUNNERS = auto_cfg['NUM_ENV_RUNNERS']
        NUM_CPUS = auto_cfg['num_cpus']
        MAX_CONCURRENT_TRIALS = auto_cfg['max_concurrent_trials']
    else:
        # Hardcoded values actually used in the original "full optimization"
        # branch (the auto-config result was computed but not applied there).
        NUM_ENV_RUNNERS = 2
        NUM_CPUS = 40
        MAX_CONCURRENT_TRIALS = 10

    # Determine AGENT_IDS by spinning up one throwaway env instance.
    temp_env = RllibCityLearnEnv({
        "schema": base_cfg.SCHEMA_PATH,
        "buildings": BUILDINGS_TRAIN,
        "simulation_start_time_step": TRAIN_START_TIMESTEP,
        "simulation_end_time_step": TRAIN_END_TIMESTEP,
        "episode_limit": TRAIN_END_TIMESTEP - TRAIN_START_TIMESTEP,
    })
    temp_env.reset()
    AGENT_IDS = list(temp_env.possible_agents)

    return {
        'SCHEMA_PATH': base_cfg.SCHEMA_PATH,
        'BUILDINGS_TRAIN': BUILDINGS_TRAIN,
        'BUILDINGS_TEST': BUILDINGS_TEST,
        'TRAIN_START_TIMESTEP': TRAIN_START_TIMESTEP,
        'TRAIN_END_TIMESTEP': TRAIN_END_TIMESTEP,
        'EVAL_START_TIMESTEP': EVAL_START_TIMESTEP,
        'EVAL_END_TIMESTEP': EVAL_END_TIMESTEP,
        'AGENT_IDS': AGENT_IDS,
        'NUM_CPUS': NUM_CPUS,
        'NUM_ENV_RUNNERS': NUM_ENV_RUNNERS,
        'MAX_CONCURRENT_TRIALS': MAX_CONCURRENT_TRIALS,
        'N_EPOCHS': N_EPOCHS,
        'GRACE_PERIOD': GRACE_PERIOD,
        'TOTAL_TIMESTEPS': TOTAL_TIMESTEPS,
        'MIN_TRIALS_BEFORE_STOP': MIN_TRIALS_BEFORE_STOP,
        'EXP_ROOT': EXP_ROOT,
        'LOCAL_ROOT': LOCAL_ROOT,
        'env_name': 'CityLearnIPPO-v0',
        'hidden_sizes': base_cfg.RLLIB_HIDDEN_SIZES,
        'activation': base_cfg.RLLIB_ACTIVATION,
    }


def main():
    parser = argparse.ArgumentParser(description="Run IPPO Optuna+ASHA optimization.")
    parser.add_argument('--season', choices=['summer', 'winter'], required=True)
    parser.add_argument('--use-auto-config', action='store_true',
                         help='Use auto_configure_resources_with_trials() output '
                              'instead of the hardcoded NUM_ENV_RUNNERS/NUM_CPUS/'
                              'MAX_CONCURRENT_TRIALS from the original notebook.')
    args = parser.parse_args()

    cfg = build_static_config(args.season, args.use_auto_config)

    train_ippo = make_train_ippo(cfg)

    optuna_search = OptunaSearch(
        space=lambda trial: define_search_space(trial, cfg['NUM_ENV_RUNNERS']),
        metric="episode_return_mean",
        mode="max",
    )

    asha_scheduler = ASHAScheduler(
        time_attr="timesteps_total",
        max_t=cfg['N_EPOCHS'] * cfg['TOTAL_TIMESTEPS'],
        grace_period=cfg['GRACE_PERIOD'] * cfg['TOTAL_TIMESTEPS'],
        reduction_factor=3,
    )

    os.makedirs(cfg['EXP_ROOT'], exist_ok=True)
    LOCAL_RESULTS = cfg['LOCAL_ROOT']

    drive_sync_callback = DriveSync(local_dir=LOCAL_RESULTS, drive_dir=cfg['EXP_ROOT'])

    if ray.is_initialized():
        ray.shutdown()

    ray.init(
        ignore_reinit_error=True,
        num_cpus=cfg['NUM_CPUS'],
        num_gpus=0,
    )

    print("STARTING HYPERPARAMETER OPTIMIZATION")
    print(f"Total trials:        {cfg['MIN_TRIALS_BEFORE_STOP']}")
    print(f"Concurrent trials:   {cfg['MAX_CONCURRENT_TRIALS']}")
    print(f"Timesteps/trial:     {cfg['N_EPOCHS'] * cfg['TOTAL_TIMESTEPS']:,}")
    print(f"Search algorithm:    Optuna TPE")
    print(f"Scheduler:           ASHA")
    print(f"Local storage:       {LOCAL_RESULTS}")
    print(f"Drive backup:        {cfg['EXP_ROOT']}")

    tuner = Tuner(
        with_resources(
            train_ippo,
            PlacementGroupFactory([
                {"CPU": 2},  # driver + learner
                *[{"CPU": 1} for _ in range(cfg['NUM_ENV_RUNNERS'])]  # one bundle per env runner
            ])
        ),
        param_space={},
        tune_config=TuneConfig(
            search_alg=optuna_search,
            scheduler=asha_scheduler,
            num_samples=cfg['MIN_TRIALS_BEFORE_STOP'],
            max_concurrent_trials=cfg['MAX_CONCURRENT_TRIALS'],
            metric="episode_return_mean",
            mode="max",
        ),
        run_config=RunConfig(
            name="ippo_citylearn_optimization",
            storage_path=LOCAL_RESULTS,
            stop={"timesteps_total": cfg['N_EPOCHS'] * cfg['TOTAL_TIMESTEPS']},
            callbacks=[drive_sync_callback],
            verbose=1,
            failure_config=FailureConfig(fail_fast=True),
        ),
    )

    results = tuner.fit()

    print("OPTIMIZATION COMPLETE!")

    print("\nPerforming final sync to Drive...")
    subprocess.run(['rsync', '-av', LOCAL_RESULTS + '/', cfg['EXP_ROOT'] + '/'])
    print("Final sync complete - all results backed up to Drive")

    results_df = results.get_dataframe()
    best_result = results.get_best_result(metric="episode_return_mean", mode="max")
    best_config = best_result.config

    print("BEST CONFIGURATION")
    for key, value in best_config.items():
        print(f"  {key:20s}: {value}")
    print(f"  Best reward: {best_result.metrics['episode_return_mean']:.4f}")
    print(f"  Timesteps:   {best_result.metrics['timesteps_total']:,}")
    print(f"  Iterations:  {best_result.metrics['iteration']}")

    results_df.to_csv("/content/ippo_optimization_results.csv", index=False)
    results_df.to_csv(f"{cfg['EXP_ROOT']}/ippo_optimization_results.csv", index=False)
    print("\nResults saved to:")
    print(f"   Local: /content/ippo_optimization_results.csv")
    print(f"   Drive: {cfg['EXP_ROOT']}/ippo_optimization_results.csv")


if __name__ == "__main__":
    main()
