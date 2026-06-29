"""
Centralized third-party imports used across the project.

This mirrors the big "kitchen-sink" import cell that was copy-pasted into
all 10 original notebooks. Having it in one place means:
  - every module imports what it needs explicitly (no `from common.imports import *`
    magic — see note below)
  - if a dependency version changes, there's one place to check

NOTE: this file is intentionally NOT meant to be star-imported. Treat it as
documentation of "the full dependency surface" and copy only what a given
module actually needs into that module's own import block. Keeping explicit
imports per-file makes it obvious what each module actually depends on,
which is the whole point of splitting this codebase up.
"""

# --- core / stdlib ---
import os
import re
import math
import time
import json as simplejson  # original notebooks used `simplejson as json`
import shutil
import inspect
import uuid
import warnings
import datetime
import subprocess
from typing import Any

# --- numerical / data ---
import numpy as np
import pandas as pd

# --- plotting ---
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# --- gymnasium ---
import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces import Dict as GymDict, Box

# --- CityLearn ---
from citylearn.agents.base import BaselineAgent, Agent as RandomAgent
from citylearn.agents.rbc import HourRBC
from citylearn.agents.q_learning import TabularQLearning
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.reward_function import RewardFunction
from citylearn.wrappers import (
    NormalizedObservationWrapper,
    StableBaselines3Wrapper,
    TabularQLearningWrapper,
    DiscreteObservationWrapper,
    DiscreteActionWrapper,
)

# --- Stable-Baselines3 (used by PPO single-agent) ---
from stable_baselines3 import PPO, SAC, DQN, DDPG
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnRewardThreshold,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.monitor import Monitor

# --- Ray / RLlib (used by IPPO, IPPO-SP, MAPPO) ---
import ray
from ray import tune
from ray.tune import Callback, Tuner, TuneConfig
from ray.tune.registry import register_env
from ray.tune.search.optuna import OptunaSearch
from ray.tune.schedulers import ASHAScheduler
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env.multi_agent_env import MultiAgentEnv, MultiAgentDict
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.policy.policy import PolicySpec

# --- Optuna ---
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.visualization.matplotlib import (
    plot_contour,
    plot_edf,
    plot_intermediate_values,
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_rank,
    plot_slice,
    plot_timeline,
)

# --- misc ---
from tqdm import tqdm
