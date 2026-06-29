"""
MAPPO (Multi-Agent PPO with a centralized critic, RLlib) training pipeline.

MAPPO shares a single policy across all agents (like IPPO-SP) but gives
the critic access to the *global* state (the concatenation of every
agent's local observation) rather than just its own — this is the
defining CTDE (Centralized Training, Decentralized Execution) property.
That requires a custom RLModule (`MAPPOTorchRLModule` below) since
RLlib's default PPO module doesn't know how to split an "obs"/"state"
dict between actor and critic.

See `envs/rllib_env_mappo.py` for the environment wrapper that produces
the {"obs", "state"} observation dict this module expects.

Architecturally, this is the THESIS's MAPPO — note the taxonomy
discussion that Yang et al. (2023)'s "MAPPO" is actually equivalent to
this thesis's IPPO-SP (no centralized critic). This module is the
thesis's genuine centralized-critic implementation.
"""
import numpy as np
import torch
import torch.nn as nn

from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.policy.policy import PolicySpec
from ray.rllib.core.rl_module.torch.torch_rl_module import TorchRLModule
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.columns import Columns

from envs.rllib_env_mappo import RllibCityLearnEnv


# ---------------------------------------------------------------------------
# Custom RLModule with centralized critic
# ---------------------------------------------------------------------------

_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
}


def _build_mlp(input_dim, hidden_sizes, output_dim, activation):
    act_cls = _ACTIVATIONS.get(activation, nn.Tanh)
    layers = []
    in_dim = input_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(in_dim, h))
        layers.append(act_cls())
        in_dim = h
    layers.append(nn.Linear(in_dim, output_dim))
    return nn.Sequential(*layers)


class MAPPOTorchRLModule(TorchRLModule, ValueFunctionAPI):
    """
    MAPPO RLModule with centralized critic.
    Actor  : obs["obs"]   -> action distribution inputs
    Critic : obs["state"] -> scalar value estimate
    Implements ValueFunctionAPI so RLlib's GAE connector can call compute_values().
    """

    def __init__(self, *args, **kwargs):
        if args and not kwargs and hasattr(args[0], 'observation_space'):
            cfg = args[0]
            TorchRLModule.__init__(
                self,
                observation_space=cfg.observation_space,
                action_space=cfg.action_space,
                inference_only=getattr(cfg, 'inference_only', False),
                learner_only=getattr(cfg, 'learner_only', False),
                model_config=getattr(cfg, 'model_config', {}),
            )
        else:
            TorchRLModule.__init__(self, *args, **kwargs)

    def setup(self):
        local_obs_dim = self.observation_space["obs"].shape[0]
        global_state_dim = self.observation_space["state"].shape[0]
        action_dim = self.action_space.shape[0]

        cfg = self.model_config
        if hasattr(cfg, 'fcnet_hiddens'):
            hiddens = list(cfg.fcnet_hiddens)
            activation = cfg.fcnet_activation
        else:
            hiddens = list(cfg.get('fcnet_hiddens', [64, 64]))
            activation = cfg.get('fcnet_activation', 'tanh')

        self.actor = _build_mlp(local_obs_dim, hiddens, action_dim * 2, activation)
        self.critic = _build_mlp(global_state_dim, hiddens, 1, activation)

    def compute_values(self, batch, embeddings=None):
        """
        Called by GeneralAdvantageEstimation connector to bootstrap values.
        Must return a tensor of shape [B].
        """
        obs = batch[Columns.OBS]
        # obs may arrive as a plain tensor if the connector flattens it —
        # handle both dict and flat tensor defensively
        if isinstance(obs, dict):
            global_state = obs["state"]
        else:
            # fallback: treat full obs as state (should not happen with correct wrapper)
            global_state = obs
        return self.critic(global_state).squeeze(-1)

    def _forward_inference(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.actor(batch[Columns.OBS]["obs"])}

    def _forward_exploration(self, batch, **kwargs):
        obs = batch[Columns.OBS]
        return {
            Columns.ACTION_DIST_INPUTS: self.actor(obs["obs"]),
            Columns.VF_PREDS: self.critic(obs["state"]).squeeze(-1),
        }

    def _forward_train(self, batch, **kwargs):
        obs = batch[Columns.OBS]
        return {
            Columns.ACTION_DIST_INPUTS: self.actor(obs["obs"]),
            Columns.VF_PREDS: self.critic(obs["state"]).squeeze(-1),
        }


# ---------------------------------------------------------------------------
# Trainable + search space
# ---------------------------------------------------------------------------

def make_train_mappo(static_config: dict):
    """
    Builds and returns the Ray Tune trainable function for MAPPO, closed
    over `static_config`. Same parameter contract as
    `algos.ippo.make_train_ippo` — see that docstring.
    """
    cfg = static_config
    env_name = cfg.get('env_name', "CityLearnMAPPO-v0")
    hidden_sizes = cfg.get('hidden_sizes', [64, 64])
    activation = cfg.get('activation', "tanh")

    def env_creator(env_config):
        return RllibCityLearnEnv(env_config)

    register_env(env_name, env_creator)

    def train_mappo(config):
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
        # Configure PPO for MAPPO (shared policy + centralized critic)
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

                # FIXED HYPERPARAMETERS (from MAPPO paper)
                lambda_=0.95,
                clip_param=0.2,
                vf_clip_param=10.0,
                vf_loss_coeff=0.5,
                grad_clip=0.5,
            )
            .multi_agent(
                policies={"shared_policy": PolicySpec()},
                policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
            )
            .rl_module(
                rl_module_spec=MultiRLModuleSpec(
                    rl_module_specs={
                        "shared_policy": RLModuleSpec(
                            module_class=MAPPOTorchRLModule,
                        )
                    },
                ),
                model_config=DefaultModelConfig(
                    fcnet_hiddens=hidden_sizes,
                    fcnet_activation=activation,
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
            last_valid_agent_rewards = getattr(train_mappo, '_last_agent_rewards', {a: 0.0 for a in agent_ids})
            for agent_id in agent_ids:
                val = agent_returns.get(agent_id, float("nan"))
                if val is not None and not np.isnan(float(val)):
                    last_valid_agent_rewards[agent_id] = float(val)
            train_mappo._last_agent_rewards = last_valid_agent_rewards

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

    return train_mappo


def define_search_space(trial, num_env_runners: int):
    """
    Identical search space to IPPO/IPPO-SP — see
    `algos.ippo.define_search_space`.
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
