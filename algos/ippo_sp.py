"""
IPPO-SP (Independent PPO with Parameter Sharing, RLlib) training pipeline.

IPPO-SP is architecturally identical to IPPO (`algos/ippo.py`) — same
environment wrapper (`envs/rllib_env.py`), same hyperparameter search
space, same training loop — with exactly one real difference: instead of
giving every building its own independent policy, all buildings share a
single policy ("shared_policy"). This is the parameter-sharing variant
that the thesis identifies as architecturally equivalent to what
Yang et al. (2023) call "MAPPO" (no centralized critic, local
observations only, shared weights) — see thesis discussion on taxonomy.

The diff against `algos/ippo.py`'s `train_ippo` is exactly:
  - `.multi_agent(policies=..., policy_mapping_fn=...)`: one shared
    policy key instead of one policy per agent_id
  - `.rl_module(rl_module_spec=...)`: one shared RLModule spec instead of
    one per agent_id
  - a comment string (no behavioral difference)

Kept as a separate file (rather than a `shared_policy: bool` flag on a
single module) per your preference, since the two represent genuinely
different DTDE/CTDE-adjacent paradigms worth keeping visually distinct.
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


def make_train_ippo_sp(static_config: dict):
    """
    Builds and returns the Ray Tune trainable function for IPPO-SP, closed
    over `static_config`. See `algos.ippo.make_train_ippo` for the full
    parameter contract — identical here.
    """
    cfg = static_config
    env_name = cfg.get('env_name', "CityLearnIPPOSP-v0")
    hidden_sizes = cfg.get('hidden_sizes', [64, 64])
    activation = cfg.get('activation', "tanh")

    def env_creator(env_config):
        return RllibCityLearnEnv(env_config)

    register_env(env_name, env_creator)

    def train_ippo_sp(config):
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
        # Configure PPO for IPPO-SP (shared policy across all agents)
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
                # IPPO-SP: every agent maps to the SAME shared policy
                policies={"shared_policy": PolicySpec()},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
            )
            .rl_module(
                rl_module_spec=MultiRLModuleSpec(
                    rl_module_specs={"shared_policy": RLModuleSpec()},
                ),
                model_config=DefaultModelConfig(
                    fcnet_hiddens=hidden_sizes,
                    fcnet_activation=activation,
                    vf_share_layers=False,  # Actor and Critic use separate MLP trunks
                ),
            )
            .debugging(
                log_level="WARN",
            )
        )

        algo = ppo_config.build()

        # Training loop with REAL-TIME reporting to Tune
        timesteps_total = 0
        target_timesteps = cfg["N_EPOCHS"] * cfg["TOTAL_TIMESTEPS"]
        iteration_count = 0

        last_valid_reward = 0.0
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

            agent_returns = result.get("env_runners", {}).get("agent_episode_returns_mean", {})
            last_valid_agent_rewards = getattr(train_ippo_sp, '_last_agent_rewards', {a: 0.0 for a in agent_ids})
            for agent_id in agent_ids:
                val = agent_returns.get(agent_id, float("nan"))
                if val is not None and not np.isnan(float(val)):
                    last_valid_agent_rewards[agent_id] = float(val)
            train_ippo_sp._last_agent_rewards = last_valid_agent_rewards

            if episode_return_mean is not None and not np.isnan(float(episode_return_mean)):
                last_valid_reward = float(episode_return_mean)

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

            if timesteps_total >= target_timesteps:
                checkpoint_dir = tune.get_trial_dir()
                checkpoint_path = algo.save(checkpoint_dir)
                print(f"Final checkpoint saved: {checkpoint_path}")

        algo.stop()

    return train_ippo_sp


def define_search_space(trial, num_env_runners: int):
    """
    Identical search space to IPPO — see `algos.ippo.define_search_space`.
    Kept as a separate (byte-identical) copy here so this module is fully
    self-contained; you may instead import IPPO's `define_search_space`
    directly if you'd rather not maintain the duplicate.
    """
    rollout_fragment_length = trial.suggest_categorical(
        "rollout_fragment_length", [240, 480, 720, 1440]
    )

    samples_per_cycle = num_env_runners * rollout_fragment_length

    batch_multiplier = trial.suggest_categorical("batch_multiplier", [1, 2])
    train_batch_size = samples_per_cycle * batch_multiplier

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
