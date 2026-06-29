"""
Run entrypoint for single-agent PPO (Stable-Baselines3) Optuna optimization.

Usage:
    python scripts/run_ppo.py --season winter
    python scripts/run_ppo.py --season summer --test-mode

This mirrors the original notebook's control-parameter cell + Optuna
launch cell (cells ~39, ~42, ~52 in `wPPO_Implementation_Optuna_2_0.ipynb`),
wired up to the parameterized `algos/ppo.py` instead of relying on
module-level globals.
"""
import argparse
import os
import shutil
import time

import optuna

import configs.base as base_cfg
from common.env_utils import select_buildings
from common.rewards import CustomReward
from algos.ppo import (
    make_objective,
    OptunaStopStudyCallback,
)


def build_run_config(season: str, test_mode: bool) -> dict:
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

    TRAIN_START_TIMESTEP = season_cfg.TRAIN_START_TIME_STEP
    TRAIN_END_TIMESTEP = season_cfg.TRAIN_END_TIME_STEP
    TOTAL_TIMESTEPS = TRAIN_END_TIMESTEP - TRAIN_START_TIMESTEP + 1

    EXP_ROOT = season_cfg.exp_root('PPO')
    LOCAL_ROOT = season_cfg.local_root('PPO')
    os.makedirs(LOCAL_ROOT, exist_ok=True)

    if test_mode:
        N_EPOCHS = 200
        MAX_NO_IMPROVEMENT = 2
        MIN_EVALUATIONS = 1
        N_EVAL_EPISODES = 1
        START_AFTER_EPISODES = 40
        EVAL_FREQUENCY = TOTAL_TIMESTEPS * 10
        N_TRIALS = 1
        MIN_TRIALS_BEFORE_STOP = 1
        TRIAL_PATIENCE_WINDOW = 1
    else:
        N_EPOCHS = 200
        MAX_NO_IMPROVEMENT = 10
        MIN_EVALUATIONS = 10
        N_EVAL_EPISODES = 1
        START_AFTER_EPISODES = 50
        EVAL_FREQUENCY = (TOTAL_TIMESTEPS - 1) * 10
        N_TRIALS = None
        MIN_TRIALS_BEFORE_STOP = 60
        TRIAL_PATIENCE_WINDOW = 3

    run_config = {
        'LOCAL_ROOT': LOCAL_ROOT,
        'EXP_ROOT': EXP_ROOT,
        'BUILDINGS_TRAIN_LIST': BUILDINGS_TRAIN,
        'TRAIN_SCHEMA': base_cfg.TRAIN_DATASET,
        'TRAIN_START_TIMESTEP': TRAIN_START_TIMESTEP,
        'TRAIN_END_TIMESTEP': TRAIN_END_TIMESTEP,
        'SEED_TRAIN': base_cfg.RANDOM_SEED,
        'BUILDINGS_EVAL_LIST': BUILDINGS_TEST,
        'EVAL_SCHEMA': base_cfg.TEST_DATASET,
        'EVAL_START_TIMESTEP': season_cfg.TEST_START_TIME_STEP,
        'EVAL_END_TIMESTEP': season_cfg.TEST_END_TIME_STEP,
        'SEED_EVAL': base_cfg.RANDOM_SEED,
        'active_observations': base_cfg.ACTIVE_OBSERVATIONS,
        'central_agent': base_cfg.CENTRAL_AGENT_PPO,
        'reward_class': CustomReward,
        'N_TRAIN_EPOCHS': N_EPOCHS,
        'TOTAL_TIMESTEPS': TOTAL_TIMESTEPS,
        'EVAL_FREQUENCY': EVAL_FREQUENCY,
        'N_EVALUATION_EPISODES': N_EVAL_EPISODES,
        'START_AFTER_EPISODES': START_AFTER_EPISODES,
        'MAX_NO_IMPROVEMENT': MAX_NO_IMPROVEMENT,
        'MIN_EVALUATIONS': MIN_EVALUATIONS,
        # study-level (not used inside objective, but useful to keep together)
        'N_TRIALS': N_TRIALS,
        'MIN_TRIALS_BEFORE_STOP': MIN_TRIALS_BEFORE_STOP,
        'TRIAL_PATIENCE_WINDOW': TRIAL_PATIENCE_WINDOW,
    }
    return run_config


def main():
    parser = argparse.ArgumentParser(description="Run PPO Optuna optimization.")
    parser.add_argument('--season', choices=['summer', 'winter'], required=True)
    parser.add_argument('--test-mode', action='store_true',
                         help='Single fast trial for sanity-checking the pipeline.')
    args = parser.parse_args()

    run_config = build_run_config(args.season, args.test_mode)

    objective = make_objective(run_config)

    optuna_saves_dir = os.path.join(run_config['LOCAL_ROOT'], "Optuna_params")
    os.makedirs(optuna_saves_dir, exist_ok=True)
    storage_path = os.path.join(optuna_saves_dir, "optuna_study.db")
    storage_url = f"sqlite:///{storage_path}"

    study = optuna.create_study(
        study_name="PPO_Optimization",
        direction="maximize",
        storage=storage_url,
        load_if_exists=True,
    )

    trial_stop_cb = OptunaStopStudyCallback(
        min_trials=run_config['MIN_TRIALS_BEFORE_STOP'],
        patience_window=run_config['TRIAL_PATIENCE_WINDOW'],
        verbose=True,
    )

    print(f"Starting optimization with {len(study.trials)} existing trials")
    training_time = time.perf_counter()

    study.optimize(
        objective,
        n_trials=run_config['N_TRIALS'],
        callbacks=[trial_stop_cb],
    )

    elapsed_training_time = time.perf_counter() - training_time
    print(f"Training completed in {elapsed_training_time/3600:.2f} hours")

    print("Saving Optuna database to Drive...")
    drive_optuna_dir = os.path.join(run_config['EXP_ROOT'], "Optuna_params")
    os.makedirs(drive_optuna_dir, exist_ok=True)
    shutil.copy2(storage_path, os.path.join(drive_optuna_dir, "optuna_study.db"))
    print(f"Database saved to Drive: {drive_optuna_dir}")

    best_trial = study.best_trial
    best_trial_dir_drive = os.path.join(run_config['EXP_ROOT'], f"trial_{best_trial.number}")
    best_model_path_drive = os.path.join(best_trial_dir_drive, "best_model.zip")

    save_file = os.path.join(drive_optuna_dir, "best_trial.txt")
    with open(save_file, "w") as f:
        f.write(f"best_trial_number: {best_trial.number}\n")
        f.write(f"best_value: {best_trial.value}\n")
        f.write(f"best_model_path: {best_model_path_drive}\n")
        f.write(f"training_time: {elapsed_training_time}\n")
        f.write("best_params:\n")
        for k, v in best_trial.params.items():
            f.write(f"  {k}: {v}\n")

    print(f"Best trial info saved to: {save_file}")
    print(f"Best trial: {best_trial.number}")
    print(f"Best reward: {best_trial.value:.4f}")


if __name__ == "__main__":
    main()
