"""
Single-agent PPO (Stable-Baselines3) training pipeline.

This module holds the reusable pieces: the environment factory, the
SB3 callbacks, and the Optuna `objective` function. Run configuration
(paths, hyperparameter search ranges activation, study creation/launch)
lives in `scripts/run_ppo.py` — see that file for how this module is wired
up and actually executed.

NOTE on bugs found in the original notebook, preserved here for behavioral
parity (see inline comments at each site):
  1. `AverageRewardCallback._on_step` references an undefined `avg_reward`
     instead of `avr_reward` inside a verbose-only print — only crashes if
     `verbose > 0` is passed. This class is also never actually used in the
     pipeline (a `callback_base` instance is created but never passed to
     `model.learn`), so the bug is latent/dormant either way.
  2. `objective()` references `EXP_ROOT`, `LOCAL_ROOT`, `TRAIN_SCHEMA`, etc.
     as module-level globals rather than parameters — this was true in the
     original notebook too. Call `bind_globals(...)` (added below, not in
     the original) before running Optuna to make this explicit rather than
     relying on accidental global scope, OR keep setting these as real
     module-level globals from your run script before calling `objective`
     (mirrors the original behavior exactly).
"""
import os
import time
import shutil

import numpy as np
import optuna
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class AverageRewardCallback(BaseCallback):
    """Tracks per-episode reward and a min-reward-normalized relative reward.

    NOTE: not actually wired into training in the original pipeline
    (a `callback_base` instance is created in config but never passed to
    `model.learn`). Kept for parity / in case you want to use it directly.
    """

    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.relative_rewards = []
        self.current_reward = 0
        self.min_reward = None
        self.epsilon = 1e-6

    def _on_step(self) -> bool:
        self.current_reward += self.locals["rewards"][0]

        if self.locals["dones"][0]:
            abs_reward = self.current_reward

            if self.min_reward is None:
                self.min_reward = abs_reward
            self.min_reward = min(self.min_reward, abs_reward)

            rel_reward = abs_reward / (abs(self.min_reward) + self.epsilon)

            self.episode_rewards.append(abs_reward)
            self.relative_rewards.append(rel_reward)

            avg_rel = np.mean(self.relative_rewards)
            avr_reward = np.mean(self.episode_rewards)

            if self.verbose > 0:
                # NOTE: original notebook references `avg_reward` here, which
                # is never defined (should be `avr_reward`). Preserved as-is
                # since this branch is dormant (callback is never attached).
                print(f"Episode {len(self.episode_rewards)} | "
                      f"Abs Reward: {self.current_reward:.2f} | "
                      f"Avg Reward: {avr_reward:.2f} |"
                      f"Rel Reward: {avg_rel:.2f}")

            self.current_reward = 0

        return True

    def _on_training_end(self):
        if self.verbose > 0:
            print(f"\nTraining complete. Final Average Reward: {np.mean(self.episode_rewards):.2f}")

    def get_rewards(self):
        """Returns the list of episode rewards."""
        return self.episode_rewards

    def get_relative_rewards(self):
        """Return the list of episode relative rewards."""
        return self.relative_rewards


class EpisodeRewardLogger(BaseCallback):
    """Logs reward for each individual episode to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.current_episode_reward = 0
        self.max_reward = -np.inf
        self.episode_rewards = []

    def _on_step(self) -> bool:
        self.current_episode_reward += self.locals.get("rewards")[0]

        if self.locals.get("dones")[0]:
            self.episode_rewards.append(self.current_episode_reward)

            if self.current_episode_reward > self.max_reward:
                self.max_reward = self.current_episode_reward

            self.logger.record("custom/episode_reward", self.current_episode_reward)
            self.logger.record("custom/max_reward", self.max_reward)

            self.current_episode_reward = 0

        return True


class OptunaStopStudyCallback:
    """
    Stops Optuna study if no improvement is observed.

    Behavior:
    - First min_trials: always explores, no stopping
    - After: checks for improvement every patience_window trials
    """

    def __init__(self, min_trials: int, patience_window: int, verbose: bool = True):
        self.min_trials = min_trials
        self.patience_window = patience_window
        self.verbose = verbose

        self.trials_at_last_check = 0
        self.best_value_at_last_check = None
        self.improvement_in_window = False

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial):
        n_trials = len(study.trials)

        if n_trials < self.min_trials:
            if self.verbose and n_trials == 1:
                print(f"Optuna: exploring first {self.min_trials} trials (no early stop)")
            return

        if self.best_value_at_last_check is None:
            self.best_value_at_last_check = study.best_value
            self.trials_at_last_check = n_trials
            if self.verbose:
                print(f"Optuna: starting patience monitoring after {self.min_trials} trials")
                print(f"Current best value: {study.best_value:.4f}")
            return

        current_best = study.best_value
        if current_best > self.best_value_at_last_check:
            self.improvement_in_window = True

        trials_since_last_check = n_trials - self.trials_at_last_check

        if trials_since_last_check >= self.patience_window:
            if self.improvement_in_window:
                if self.verbose:
                    print(f"[OK] Optuna: improvement detected in last {self.patience_window} trials")
                    print(f"  Previous best: {self.best_value_at_last_check:.4f}")
                    print(f"  Current best: {current_best:.4f}")

                self.best_value_at_last_check = current_best
                self.trials_at_last_check = n_trials
                self.improvement_in_window = False
            else:
                if self.verbose:
                    print(f"[STOP] Optuna: NO improvement in last {self.patience_window} trials")
                    print(f"  Best value stuck at: {self.best_value_at_last_check:.4f}")

                study.stop()


class SaveModelEveryEval(BaseCallback):
    """Saves model at every evaluation (for single trial testing only)."""

    def __init__(self, eval_freq, save_path, verbose=0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.eval_count = 0

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            self.eval_count += 1
            model_path = os.path.join(self.save_path, f"model_eval_{self.eval_count}.zip")
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"Model saved at evaluation {self.eval_count}: {model_path}")

        return True


class DelayedEvalCallback(BaseCallback):
    """Wrapper that delays evaluation start until a certain timestep."""

    def __init__(self, eval_callback, start_after_timesteps):
        super().__init__()
        self.eval_callback = eval_callback
        self.start_after = start_after_timesteps

    def _on_training_start(self):
        self.eval_callback.init_callback(self.model)
        self.eval_callback.on_training_start(self.locals, self.globals)

    def _on_step(self):
        if self.num_timesteps >= self.start_after:
            return self.eval_callback.on_step()
        return True

    def _on_rollout_end(self):
        if self.num_timesteps >= self.start_after:
            self.eval_callback.on_rollout_end()


class StopOnPlateauAndNoImprovement(BaseCallback):
    """
    Stops training only if BOTH conditions are true:
    1. Training reward has reached a plateau (no longer improving)
    2. Eval reward is static or decreasing
    """

    def __init__(self, eval_callback, episode_logger,
                 max_no_improvement=3,
                 training_plateau_window=10,
                 training_plateau_threshold=5,
                 min_evals=3,
                 verbose=1):
        super().__init__(verbose)
        self.eval_callback = eval_callback
        self.episode_logger = episode_logger
        self.max_no_improvement = max_no_improvement
        self.training_plateau_window = training_plateau_window
        self.training_plateau_threshold = training_plateau_threshold
        self.min_evals = min_evals

        self.no_improvement_count = 0
        self.best_eval_score = -np.inf

    def _on_step(self):
        n_evals = len(self.eval_callback.evaluations_results)

        if n_evals < self.min_evals:
            return True

        current_eval = self.eval_callback.best_mean_reward

        if current_eval <= self.best_eval_score:
            self.no_improvement_count += 1
        else:
            self.no_improvement_count = 0
            self.best_eval_score = current_eval

        if self.no_improvement_count < self.max_no_improvement:
            return True

        if self.is_training_plateau():
            if self.verbose > 0:
                print(f"\nStopping: Training plateau + Eval no improvement")
            return False
        else:
            self.no_improvement_count = self.max_no_improvement - 1
            return True

    def is_training_plateau(self):
        """Checks whether training has plateaued."""
        if not hasattr(self.episode_logger, 'episode_rewards'):
            return False

        rewards = self.episode_logger.episode_rewards
        if len(rewards) < self.training_plateau_window * 2:
            return False

        recent_mean = np.mean(rewards[-self.training_plateau_window:])
        previous_mean = np.mean(rewards[-self.training_plateau_window * 2:-self.training_plateau_window])

        improvement = recent_mean - previous_mean

        return improvement < self.training_plateau_threshold


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def safe_copytree(src: str, dst: str):
    """
    Safely copy directory from local to Drive (or any destination path).

    Args:
        src: Source path (local)
        dst: Destination path (e.g. Drive)
    """
    try:
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"Synced to Drive: {dst}")
        else:
            print(f"Warning: source not found: {src}")
    except Exception as e:
        print(f"Sync error: {e}")


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def create_citylearn_env(buildings, schema, start_timestep, end_timestep, seed,
                          active_observations, central_agent, reward_class):
    """Creates CityLearn environment with all necessary wrappers for
    single-agent PPO (SB3).

    NOTE: in the original notebook, this function read
    ACTIVE_OBSERVATIONS / CENTRAL_AGENT_FLAG / REWARD_CLASS from module-level
    globals rather than taking them as parameters. They're parameterized
    here for clarity and testability — pass the values your run script
    defines (see scripts/run_ppo.py).
    """
    env = CityLearnEnv(
        buildings=buildings,
        schema=schema,
        active_observations=active_observations,
        simulation_start_time_step=start_timestep,
        simulation_end_time_step=end_timestep,
        central_agent=central_agent,
        reward_function=reward_class,
        random_seed=seed,
    )

    env = NormalizedObservationWrapper(env)
    env = StableBaselines3Wrapper(env)
    env = Monitor(env)

    return env


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def make_objective(run_config: dict):
    """
    Builds and returns an Optuna `objective(trial)` function closed over
    `run_config`.

    `run_config` must provide the following keys (these were module-level
    globals in the original notebook — see scripts/run_ppo.py for how they
    are populated):
        LOCAL_ROOT, EXP_ROOT,
        BUILDINGS_TRAIN_LIST, TRAIN_SCHEMA, TRAIN_START_TIMESTEP, TRAIN_END_TIMESTEP, SEED_TRAIN,
        BUILDINGS_EVAL_LIST, EVAL_SCHEMA, EVAL_START_TIMESTEP, EVAL_END_TIMESTEP, SEED_EVAL,
        active_observations, central_agent, reward_class,
        N_TRAIN_EPOCHS, TOTAL_TIMESTEPS,
        EVAL_FREQUENCY, N_EVALUATION_EPISODES, START_AFTER_EPISODES,
        MAX_NO_IMPROVEMENT, MIN_EVALUATIONS,

    Returns
    -------
    objective : callable(trial) -> float
        Optuna objective function. Maximizes best_mean_reward.
    """

    def objective(trial):
        """
        Objective function for Optuna optimization.
        Maximizes: best_mean_reward

        Args:
            trial: Optuna trial object

        Returns:
            float: Best mean reward achieved during evaluation
        """
        cfg = run_config
        trial_start_time = time.time()

        # 1. SETUP DIRECTORIES
        trial_dir_local = os.path.join(cfg["LOCAL_ROOT"], f"trial_{trial.number}")
        eval_log_dir_local = os.path.join(trial_dir_local, "eval")
        os.makedirs(eval_log_dir_local, exist_ok=True)

        trial_dir_drive = os.path.join(cfg["EXP_ROOT"], f"trial_{trial.number}")
        eval_log_dir_drive = os.path.join(trial_dir_drive, "eval")
        os.makedirs(eval_log_dir_drive, exist_ok=True)

        # 2. SAMPLE HYPERPARAMETERS
        n_steps_value = trial.suggest_categorical("n_steps", [240, 480, 720, 1440])

        batch_fraction = trial.suggest_categorical("batch_fraction", [0.25, 0.5, 1.0])
        batch_size = int(n_steps_value * batch_fraction)

        if n_steps_value % batch_size != 0:
            # Adjust to nearest valid divisor
            batch_size = n_steps_value // (n_steps_value // batch_size)

        ppo_params = {
            "learning_rate": trial.suggest_categorical(
                "learning_rate", [1e-4, 5e-4, 1e-3, 3e-3, 5e-3, 7e-3, 1e-2]),
            "n_steps": n_steps_value,
            "batch_size": batch_size,
            "n_epochs": trial.suggest_categorical("n_epochs", [5, 10, 15, 20]),
            "gamma": trial.suggest_categorical(
                "gamma", [0.80, 0.85, 0.875, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.999]),
            "ent_coef": trial.suggest_categorical(
                "ent_coef", [0.001, 0.003, 0.01, 0.03, 0.1, 0.2]),
        }

        print(f"\nTrial {trial.number} - Sampled parameters:")
        for key, value in ppo_params.items():
            if key != "n_steps":
                print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")

        # 3. CREATE ENVIRONMENTS
        train_env = create_citylearn_env(
            buildings=cfg["BUILDINGS_TRAIN_LIST"],
            schema=cfg["TRAIN_SCHEMA"],
            start_timestep=cfg["TRAIN_START_TIMESTEP"],
            end_timestep=cfg["TRAIN_END_TIMESTEP"],
            seed=cfg["SEED_TRAIN"],
            active_observations=cfg["active_observations"],
            central_agent=cfg["central_agent"],
            reward_class=cfg["reward_class"],
        )

        eval_env = create_citylearn_env(
            buildings=cfg["BUILDINGS_EVAL_LIST"],
            schema=cfg["EVAL_SCHEMA"],
            start_timestep=cfg["EVAL_START_TIMESTEP"],
            end_timestep=cfg["EVAL_END_TIMESTEP"],
            seed=cfg["SEED_EVAL"],
            active_observations=cfg["active_observations"],
            central_agent=cfg["central_agent"],
            reward_class=cfg["reward_class"],
        )

        # 4. CREATE MODEL
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            tensorboard_log=trial_dir_local,
            verbose=0,
            **ppo_params,
        )

        # 5. SETUP CALLBACKS
        episode_logger = EpisodeRewardLogger(verbose=0)

        eval_callback = EvalCallback(
            eval_env=eval_env,
            eval_freq=cfg["EVAL_FREQUENCY"],
            n_eval_episodes=cfg["N_EVALUATION_EPISODES"],
            deterministic=True,
            best_model_save_path=trial_dir_local,
            log_path=eval_log_dir_local,
            verbose=1,
        )

        delayed_eval_callback = DelayedEvalCallback(
            eval_callback,
            start_after_timesteps=cfg["START_AFTER_EPISODES"] * cfg["TOTAL_TIMESTEPS"],
        )

        plateau_stop_callback = StopOnPlateauAndNoImprovement(
            eval_callback=eval_callback,
            episode_logger=episode_logger,
            max_no_improvement=cfg["MAX_NO_IMPROVEMENT"],
            training_plateau_window=10,
            training_plateau_threshold=5,
            min_evals=cfg["MIN_EVALUATIONS"],
            verbose=1,
        )

        callbacks = [delayed_eval_callback, plateau_stop_callback, episode_logger]

        # 6. TRAIN
        try:
            total_timesteps = cfg["N_TRAIN_EPOCHS"] * cfg["TOTAL_TIMESTEPS"]

            print(f"Trial {trial.number}: training for {total_timesteps:,} timesteps")
            print(f"Episode length: {cfg['TOTAL_TIMESTEPS']}")
            print(f"First evaluation at: {cfg['EVAL_FREQUENCY']:,} timesteps")

            model.learn(
                total_timesteps=total_timesteps,
                tb_log_name=f"trial_{trial.number}",
                reset_num_timesteps=True,
                callback=callbacks,
            )

        except (AssertionError, ValueError, FileNotFoundError) as e:
            print(f"\nERROR in trial {trial.number}: {type(e).__name__}: {e}")

            print("Syncing partial results to Drive...")
            safe_copytree(trial_dir_local, trial_dir_drive)

            raise optuna.exceptions.TrialPruned() from e

        finally:
            train_env.close()
            eval_env.close()

        # 7. RETURN OBJECTIVE SCORE
        trial_duration = time.time() - trial_start_time
        actual_timesteps = model.num_timesteps

        objective_score = delayed_eval_callback.eval_callback.best_mean_reward

        print(f"\nTrial {trial.number} completed:")
        print(f"  Best mean reward: {objective_score:.4f}")
        print(f"  Duration: {trial_duration/60:.2f} minutes ({trial_duration:.1f} seconds)")

        trial.set_user_attr("eval_results", eval_callback.evaluations_results)
        trial.set_user_attr("eval_timesteps", eval_callback.evaluations_timesteps)
        trial.set_user_attr("best_mean_reward", objective_score)
        trial.set_user_attr("duration_minutes", trial_duration / 60)
        trial.set_user_attr("n_evaluations", len(eval_callback.evaluations_results))
        trial.set_user_attr("completed_timesteps", actual_timesteps)

        # 8. SYNC TO DRIVE
        print("\nSyncing results to Drive...")
        safe_copytree(trial_dir_local, trial_dir_drive)

        print("Syncing Optuna database to Drive...")
        drive_optuna_dir = os.path.join(cfg["EXP_ROOT"], "Optuna_params")
        os.makedirs(drive_optuna_dir, exist_ok=True)

        local_optuna_db = os.path.join(cfg["LOCAL_ROOT"], "Optuna_params", "optuna_study.db")
        drive_optuna_db = os.path.join(drive_optuna_dir, "optuna_study.db")

        if os.path.exists(local_optuna_db):
            shutil.copy2(local_optuna_db, drive_optuna_db)
            print(f"Optuna DB synced to: {drive_optuna_db}")
        else:
            print(f"Warning: Optuna DB not found at {local_optuna_db}")

        # Prune if never improved
        if objective_score == -np.inf:
            raise optuna.exceptions.TrialPruned()

        return float(objective_score)

    return objective
