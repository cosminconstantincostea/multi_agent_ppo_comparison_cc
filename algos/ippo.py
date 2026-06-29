"""
IPPO (Independent PPO, RLlib) training pipeline.

IPPO gives every building its own independent policy and independent
critic (no parameter sharing, no centralized critic) — see
`envs/rllib_env.py` for the environment wrapper shared with IPPO-SP.
IPPO-SP (`algos/ippo_sp.py`) is nearly identical to this file; the only
real difference is the policy_mapping_fn / RLModule spec (shared policy
vs. one policy per agent) — see that module's docstring for the diff.

Ray Tune calls the trainable function as `train_ippo(config)` — `config`
is only the Optuna-sampled hyperparameters, so everything else
(schema path, building list, timestep window, agent ids, hardware
sizing, epoch budget) has to come from somewhere other than that single
argument. The original notebook used bare module-level globals for this.
Here, `make_train_ippo(static_config)` returns a closure over a
`static_config` dict instead — same effect, but explicit about what the
trainable actually depends on. See `scripts/run_ippo.py` for how
`static_config` is built and how the closure is registered with Ray Tune.
"""
import numpy as np
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.policy.policy import PolicySpec

from envs.rllib_env import RllibCityLearnEnv


def make_train_ippo(static_config: dict):
    """
    Builds and returns the Ray Tune trainable function for IPPO, closed
    over `static_config`.

    `static_config` must provide:
        SCHEMA_PATH, BUILDINGS_TRAIN,
        TRAIN_START_TIMESTEP, TRAIN_END_TIMESTEP,
        AGENT_IDS, NUM_CPUS, NUM_ENV_RUNNERS,
        N_EPOCHS, TOTAL_TIMESTEPS,
        hidden_sizes (default [64, 64]), activation (default "tanh"),
        env_name (default "CityLearnIPPO-v0")

    Returns
    -------
    train_ippo : callable(config) -> None
        Ray Tune trainable. `config` is the dict of Optuna-sampled
        hyperparameters (learning_rate, gamma, entropy_coeff,
        rollout_fragment_length, train_batch_size, minibatch_size,
        num_epochs).
    """
    cfg = static_config
    env_name = cfg.get('env_name', "CityLearnIPPO-v0")
    hidden_sizes = cfg.get('hidden_sizes', [64, 64])
    activation = cfg.get('activation', "tanh")

    def env_creator(env_config):
        return RllibCityLearnEnv(env_config)

    register_env(env_name, env_creator)

    def train_ippo(config):
        """
        Trainable function for Ray Tune.
        Each trial calls this with different hyperparameters from Optuna.
        """
        env_config = {
            "schema": cfg["SCHEMA_PATH"],
            "buildings": cfg["BUILDINGS_TRAIN"],
            "simulation_start_time_step": cfg["TRAIN_START_TIMESTEP"],
            "simulation_end_time_step": cfg["TRAIN_END_TIMESTEP"],
            "episode_limit": cfg["TRAIN_END_TIMESTEP"] - cfg["TRAIN_START_TIMESTEP"],
        }

        agent_ids = cfg["AGENT_IDS"]

        # Build PPO config with trial hyperparameters
        # Configure PPO for IPPO (Independent PPO)
        ppo_config = (
            PPOConfig()
            .environment(
                env=env_name,
                env_config=env_config,
            )
            .learners(
                num_gpus_per_learner=0,
                num_cpus_per_learner=cfg["NUM_CPUS"],
            )
            .env_runners(
                num_env_runners=cfg["NUM_ENV_RUNNERS"],
                num_envs_per_env_runner=1,
                rollout_fragment_length=config["rollout_fragment_length"],
            )
            .training(
                # HYPERPARAMETERS FROM OPTUNA
                train_batch_size=config["train_batch_size"],
                minibatch_size=config["minibatch_size"],
                num_epochs=config["num_epochs"],
                lr=config["learning_rate"],
                gamma=config["gamma"],
                entropy_coeff=config["entropy_coeff"],

                # FIXED HYPERPARAMETERS (from IPPO paper)
                lambda_=0.95,
                clip_param=0.2,
                vf_clip_param=10.0,
                vf_loss_coeff=0.5,
                grad_clip=0.5,
            )
            .multi_agent(
                policies={agent_id: PolicySpec() for agent_id in agent_ids},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: agent_id,
            )
            .rl_module(
                rl_module_spec=MultiRLModuleSpec(
                    rl_module_specs={agent_id: RLModuleSpec() for agent_id in agent_ids},
                ),
                model_config=DefaultModelConfig(
                    fcnet_hiddens=hidden_sizes,
                    fcnet_activation=activation,
                    vf_share_layers=False,  # IPPO: independent value function per agent
                ),
            )
            .debugging(
                log_level="WARN",
            )
        )

        algo = ppo_config.build()

        # Training loop with REAL-TIME reporting to Tune
        # This creates detailed learning curves within each trial for TensorBoard
        timesteps_total = 0
        target_timesteps = cfg["N_EPOCHS"] * cfg["TOTAL_TIMESTEPS"]
        iteration_count = 0

        last_valid_reward = 0.0  # to pass to ASHA to make it able to compare trials
        last_valid_episode_len = 0.0

        while timesteps_total < target_timesteps:
            result = algo.train()
            iteration_count += 1

            timesteps_total = result.get("num_env_steps_sampled_lifetime", 0)
            episode_return_mean = result.get("env_runners", {}).get("episode_return_mean", 0)
            episode_len_mean = result.get("env_runners", {}).get("episode_len_mean", 0)
            episodes_this_iter = result.get("env_runners", {}).get("num_episodes", 0)

            if episode_len_mean is not None and not np.isnan(float(episode_len_mean)):
                last_valid_episode_len = float(episode_len_mean)

            # Calculate and keep track of the single agent returns.
            agent_returns = result.get("env_runners", {}).get("agent_episode_returns_mean", {})
            last_valid_agent_rewards = getattr(train_ippo, '_last_agent_rewards', {a: 0.0 for a in agent_ids})
            for agent_id in agent_ids:
                val = agent_returns.get(agent_id, float("nan"))
                if val is not None and not np.isnan(float(val)):
                    last_valid_agent_rewards[agent_id] = float(val)
            train_ippo._last_agent_rewards = last_valid_agent_rewards

            # carry forward last valid reward if this iteration returned nan
            if episode_return_mean is not None and not np.isnan(float(episode_return_mean)):
                last_valid_reward = float(episode_return_mean)

            # Extract loss metrics from new API stack path, averaged across agents
            policy_losses = []
            vf_losses = []
            entropies = []

            for agent_id in agent_ids:
                learner_stats = result.get("learners", {}).get(agent_id, {})
                if learner_stats:
                    policy_losses.append(learner_stats.get("policy_loss", 0))
                    vf_losses.append(learner_stats.get("vf_loss", 0))
                    entropies.append(learner_stats.get("entropy", 0))

            policy_loss = np.mean(policy_losses) if policy_losses else 0
            vf_loss = np.mean(vf_losses) if vf_losses else 0
            entropy = np.mean(entropies) if entropies else 0

            # Report to Tune for ASHA early stopping and learning curves
            tune.report({
                "episode_return_mean": last_valid_reward,
                "timesteps_total": timesteps_total,
                "iteration": iteration_count,
                "episodes_total": episodes_this_iter,
                "episode_len_mean": episode_len_mean,
                "policy_loss": policy_loss,
                "vf_loss": vf_loss,
                **{f"reward_{agent_id}": last_valid_agent_rewards[agent_id] for agent_id in agent_ids},
            })

            # Save checkpoint at end of training
            if timesteps_total >= target_timesteps:
                checkpoint_dir = tune.get_trial_dir()
                checkpoint_path = algo.save(checkpoint_dir)
                print(f"Final checkpoint saved: {checkpoint_path}")

        algo.stop()

    return train_ippo


def define_search_space(trial, num_env_runners: int):
    """
    Define hyperparameter search space using Optuna's native API.
    This allows conditional/dependent hyperparameters.

    RLlib PPO Parameters:
    - rollout_fragment_length: Steps collected per environment before returning data
    - train_batch_size: Total samples before training starts
    - minibatch_size: SGD batch size for gradient updates
    - num_sgd_iter: Number of SGD epochs per training iteration

    Parameters
    ----------
    trial : optuna.Trial
    num_env_runners : int
        Must match the `.env_runners()` config used in `train_ippo`
        (originally read from a `NUM_ENV_RUNNERS` global; passed
        explicitly here).
    """
    rollout_fragment_length = trial.suggest_categorical(
        "rollout_fragment_length", [240, 480, 720, 1440]
    )

    # Calculate samples collected per cycle
    samples_per_cycle = num_env_runners * rollout_fragment_length

    batch_multiplier = trial.suggest_categorical("batch_multiplier", [1, 2])
    train_batch_size = samples_per_cycle * batch_multiplier

    # Minibatch splitting (following MAPPO paper: 1 or 2 minibatches)
    num_minibatches = trial.suggest_categorical("num_minibatches", [1, 2])
    minibatch_size = train_batch_size // num_minibatches

    return {
        "learning_rate": trial.suggest_categorical(
            "learning_rate", [1e-4, 5e-4, 1e-3, 3e-3, 5e-3, 7e-3, 1e-2]
        ),
        "rollout_fragment_length": rollout_fragment_length,
        "train_batch_size": train_batch_size,
        "minibatch_size": minibatch_size,
        "num_epochs": trial.suggest_categorical("num_epochs", [5, 10, 15, 20]),
        "gamma": trial.suggest_categorical(
            "gamma", [0.80, 0.85, 0.875, 0.90, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.999]
        ),
        "entropy_coeff": trial.suggest_categorical(
            "entropy_coeff", [0.001, 0.003, 0.01, 0.03, 0.1, 0.2]
        ),
    }


def simple_trial_name(trial):
    return f"trial_{trial.trial_id}"
