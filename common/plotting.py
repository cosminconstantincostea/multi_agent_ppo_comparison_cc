"""
Shared plotting utilities for KPIs, load/SoC profiles, actions, and
training reward curves.

Byte-for-byte identical across all 10 original notebooks, with two fixes
applied (documented at each site):

  1. `plot_aer` calls `average_epoch_reward`, which in the originals was
     only ever defined in the PPO notebook (and only by accident of
     execution order even there — see module docstring detail below).
     It's included here so `plot_aer` actually works everywhere.
  2. There were two competing definitions of `plot_simulation_summary` in
     every original notebook (an earlier one without `save_dir` support,
     immediately shadowed by a second, more complete one). Only the
     second/complete version is kept here.
"""
import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from citylearn.citylearn import CityLearnEnv

from common.kpis import get_kpis, normalize_kpis_to_reference


def plot_building_kpis(envs: dict[str, CityLearnEnv]) -> plt.Figure:
    """Plots electricity consumption, cost and carbon emissions
    at the building-level for different control agents in bar charts.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments
        the agents have been used to control.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    kpis_list = []

    for k, v in envs.items():
        kpis = get_kpis(v)
        kpis = kpis[kpis['level'] == 'building'].copy()
        kpis['building_id'] = kpis['name'].str.split('_', expand=True)[1]
        kpis['building_id'] = kpis['building_id'].astype(int).astype(str)
        kpis['env_id'] = k
        kpis_list.append(kpis)

    kpis = pd.concat(kpis_list, ignore_index=True, sort=False)

    reference_env_id = list(envs.keys())[0]  # first env as baseline
    kpis = normalize_kpis_to_reference(kpis, reference_env_id)

    kpi_names = kpis['kpi'].unique()
    column_count_limit = 3
    row_count = math.ceil(len(kpi_names) / column_count_limit)
    column_count = min(column_count_limit, len(kpi_names))
    building_count = len(kpis['name'].unique())
    env_count = len(envs)
    figsize = (3.0 * column_count, 0.3 * env_count * building_count * row_count)
    fig, _ = plt.subplots(row_count, column_count, figsize=figsize, sharey=True)

    for i, (ax, (k, k_data)) in enumerate(zip(fig.axes, kpis.groupby('kpi'))):
        sns.barplot(x='value', y='name', data=k_data, hue='env_id', ax=ax)
        ax.set_xlabel(None)
        ax.set_ylabel(None)
        ax.set_title(k)

        for j, _ in enumerate(envs):
            ax.bar_label(ax.containers[j], fmt='%.2f')

        if i == len(kpi_names) - 1:
            ax.legend(loc='upper left', bbox_to_anchor=(1.3, 1.0), framealpha=0.0)
        else:
            ax.legend().set_visible(False)

        for s in ['right', 'top']:
            ax.spines[s].set_visible(False)

    return fig


def plot_district_kpis(envs: dict[str, CityLearnEnv]) -> plt.Figure:
    """Plots electricity consumption, cost, carbon emissions,
    average daily peak, ramping and (1 - load factor) at the
    district-level for different control agents in a bar chart.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments
        the agents have been used to control.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    kpis_list = []

    for k, v in envs.items():
        kpis = get_kpis(v)
        kpis = kpis[kpis['level'] == 'district'].copy()
        kpis['env_id'] = k
        kpis_list.append(kpis)

    kpis = pd.concat(kpis_list, ignore_index=True, sort=False)

    reference_env_id = list(envs.keys())[0]
    kpis = normalize_kpis_to_reference(kpis, reference_env_id)

    row_count = 1
    column_count = 1
    env_count = len(envs)
    kpi_count = len(kpis['kpi'].unique())
    figsize = (6.0 * column_count, 0.225 * env_count * kpi_count * row_count)
    fig, ax = plt.subplots(row_count, column_count, figsize=figsize)
    sns.barplot(x='value', y='kpi', data=kpis, hue='env_id', ax=ax)
    ax.set_xlabel(None)
    ax.set_ylabel(None)

    for j, _ in enumerate(envs):
        ax.bar_label(ax.containers[j], fmt='%.2f')

    for s in ['right', 'top']:
        ax.spines[s].set_visible(False)

    ax.legend(loc='upper left', bbox_to_anchor=(1.3, 1.0), framealpha=0.0)
    plt.tight_layout()

    return fig


def plot_building_load_profiles(
    envs: dict[str, CityLearnEnv], daily_average: bool = None
) -> plt.Figure:
    """Plots building-level net electricty consumption profile
    for different control agents.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments
        the agents have been used to control.
    daily_average: bool, default: False
        Whether to plot the daily average load profile.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    daily_average = False if daily_average is None else daily_average
    building_count = len(list(envs.values())[0].buildings)
    column_count_limit = 4
    row_count = math.ceil(building_count / column_count_limit)
    column_count = min(column_count_limit, building_count)
    figsize = (4.0 * column_count, 3 * row_count)
    fig, _ = plt.subplots(row_count, column_count, figsize=figsize)

    for i, ax in enumerate(fig.axes):
        for k, v in envs.items():
            y = v.unwrapped.buildings[i].net_electricity_consumption
            y = np.reshape(y, (-1, 24)).mean(axis=0) if daily_average else y
            x = range(len(y))
            ax.plot(x, y, label=k)

        ax.set_title(v.unwrapped.buildings[i].name)
        ax.set_ylabel('kWh')

        if daily_average:
            ax.set_xlabel('Hour')
            ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
        else:
            ax.set_xlabel('Time step')
            ax.xaxis.set_major_locator(ticker.MultipleLocator(24 * 7))

        if i == building_count - 1:
            ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
        else:
            ax.legend().set_visible(False)

    plt.tight_layout()

    return fig


def plot_average_building_load_profiles(
    envs: dict[str, CityLearnEnv], mode: str = "raw"
) -> plt.Figure:
    """
    Plot building-level net electricity consumption profiles.

    For 'weekly' or 'monthly' mode:
    - Compute average profile for each week/month sequentially
      and plot their evolution across the year.
    """
    building_count = len(list(envs.values())[0].buildings)
    column_count_limit = 4
    row_count = math.ceil(building_count / column_count_limit)
    column_count = min(column_count_limit, building_count)
    figsize = (4.0 * column_count, 3 * row_count)
    fig, _ = plt.subplots(row_count, column_count, figsize=figsize)

    for i, ax in enumerate(fig.axes):
        for k, v in envs.items():
            if i >= len(v.buildings):
                continue

            y = np.array(v.buildings[i].net_electricity_consumption)

            if mode == "daily":
                period = 24
                y_trim = y[: (len(y) // period) * period]
                y = np.reshape(y_trim, (-1, period)).mean(axis=0)
                x = np.arange(24)
                ax.set_xlabel("Hour of Day")

            elif mode == "weekly":
                period = 24 * 7
                y_trim = y[: (len(y) // period) * period]
                y_weeks = np.reshape(y_trim, (-1, period))
                weekly_means = np.mean(y_weeks, axis=1)
                y = weekly_means
                x = np.arange(len(y))
                ax.set_xlabel("Week of Year")

            elif mode == "monthly":
                period = 24 * 30
                y_trim = y[: (len(y) // period) * period]
                y_months = np.reshape(y_trim, (-1, period))
                monthly_means = np.mean(y_months, axis=1)
                y = monthly_means
                x = np.arange(len(y))
                ax.set_xlabel("Month of Year")

            else:  # raw
                x = np.arange(len(y))
                ax.set_xlabel("Time step")

            ax.plot(x, y, label=k)

        ax.set_title(v.buildings[i].name)
        ax.set_ylabel("kWh")

        if i == building_count - 1:
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
        else:
            ax.legend().set_visible(False)

    plt.tight_layout()
    return fig


def plot_district_load_profiles(
    envs: dict[str, CityLearnEnv], daily_average: bool = None
) -> plt.Figure:
    """Plots district-level net electricty consumption profile
    for different control agents.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments
        the agents have been used to control.
    daily_average: bool, default: False
        Whether to plot the daily average load profile.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    daily_average = False if daily_average is None else daily_average
    figsize = (10, 3)
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    for k, v in envs.items():
        y = v.unwrapped.net_electricity_consumption
        y = np.reshape(y, (-1, 24)).mean(axis=0) if daily_average else y
        x = range(len(y))
        ax.plot(x, y, label=k)

    ax.set_ylabel('kWh')

    if daily_average:
        ax.set_xlabel('Hour')
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    else:
        ax.set_xlabel('Time step')
        ax.xaxis.set_major_locator(ticker.MultipleLocator(24 * 7))

    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), framealpha=0.0)

    plt.tight_layout()
    return fig


def plot_average_district_load_profiles(
    envs: dict[str, CityLearnEnv], mode: str = "raw"
) -> plt.Figure:
    """
    Plot district-level net electricity consumption profiles.

    For 'weekly' or 'monthly' mode:
    - Compute average district load for each week/month sequentially
      and plot its evolution across the year.

    Parameters
    ----------
    envs : dict[str, CityLearnEnv]
        Mapping of agent names to CityLearn environments.
    mode : str, default "raw"
        One of {"raw", "daily", "weekly", "monthly"}:
        - "raw": full time series
        - "daily": average daily profile (24 hours)
        - "weekly": sequential weekly averages
        - "monthly": sequential monthly averages

    Returns
    -------
    fig : plt.Figure
        Figure containing plotted axes.
    """
    figsize = (10, 3)
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    for k, v in envs.items():
        y = np.array(v.net_electricity_consumption)

        if mode == "daily":
            period = 24
            y_trim = y[: (len(y) // period) * period]
            y = np.reshape(y_trim, (-1, period)).mean(axis=0)
            x = np.arange(24)
            ax.set_xlabel("Hour of Day")

        elif mode == "weekly":
            period = 24 * 7
            y_trim = y[: (len(y) // period) * period]
            y_weeks = np.reshape(y_trim, (-1, period))
            weekly_means = np.mean(y_weeks, axis=1)
            y = weekly_means
            x = np.arange(len(y))
            ax.set_xlabel("Week of Year")

        elif mode == "monthly":
            period = 24 * 30
            y_trim = y[: (len(y) // period) * period]
            y_months = np.reshape(y_trim, (-1, period))
            monthly_means = np.mean(y_months, axis=1)
            y = monthly_means
            x = np.arange(len(y))
            ax.set_xlabel("Month of Year")

        else:  # raw
            x = np.arange(len(y))
            ax.set_xlabel("Time step")

        ax.plot(x, y, label=k)

    ax.set_ylabel("kWh")

    if mode == "daily":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    elif mode == "weekly":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
    elif mode == "monthly":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    else:
        ax.xaxis.set_major_locator(ticker.MultipleLocator(24 * 7))

    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
    plt.tight_layout()
    return fig


def plot_battery_soc_profiles(envs: dict[str, CityLearnEnv]) -> plt.Figure:
    """Plots building-level battery SoC profiles for different control agents.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments
        the agents have been used to control.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    building_count = len(list(envs.values())[0].buildings)
    column_count_limit = 4
    row_count = math.ceil(building_count / column_count_limit)
    column_count = min(column_count_limit, building_count)
    figsize = (4.0 * column_count, 3 * row_count)
    fig, _ = plt.subplots(row_count, column_count, figsize=figsize)

    for i, ax in enumerate(fig.axes):
        for k, v in envs.items():
            y = np.array(v.unwrapped.buildings[i].electrical_storage.soc)
            x = range(len(y))
            ax.plot(x, y, label=k)

        ax.set_title(v.unwrapped.buildings[i].name)
        ax.set_xlabel('Time step')
        ax.set_ylabel('SoC')
        ax.xaxis.set_major_locator(ticker.MultipleLocator(24 * 7))
        ax.set_ylim(0.0, 1.0)

        if i == building_count - 1:
            ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
        else:
            ax.legend().set_visible(False)

    plt.tight_layout()

    return fig


def plot_24h_soc_profiles(envs: dict[str, "CityLearnEnv"], start_hour: int = 0) -> plt.Figure:
    """Plots building-level battery SoC average 24h (hour-of-day) profiles for different control agents.

    The profile is averaged across all full days in the test horizon, and then
    circularly shifted so that hour 0 corresponds to midnight.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of user-defined control agent names to environments.
    start_hour: int, default=0
        Hour-of-day (0..23) corresponding to the FIRST timestep of the test horizon.
        Example: if the first timestep is at 06:00, pass start_hour=6.
        The curve is shifted so x=0 corresponds to midnight.

    Returns
    -------
    fig: plt.Figure
        Figure containing plotted axes.
    """
    if not envs:
        raise ValueError("envs is empty.")

    if not (0 <= start_hour <= 23):
        raise ValueError(f"start_hour must be in [0, 23], got {start_hour}.")

    ref_env = next(iter(envs.values()))
    building_count = len(ref_env.buildings)

    column_count_limit = 4
    row_count = math.ceil(building_count / column_count_limit)
    column_count = min(column_count_limit, building_count)
    figsize = (4.0 * column_count, 3 * row_count)
    fig, _ = plt.subplots(row_count, column_count, figsize=figsize)

    for i, ax in enumerate(fig.axes):
        if i >= building_count:
            ax.set_visible(False)
            continue

        for agent_name, env in envs.items():
            soc = np.array(env.unwrapped.buildings[i].electrical_storage.soc, dtype=float)

            period = 24
            n = (len(soc) // period) * period
            if n == 0:
                continue

            soc = soc[:n]
            soc_24h = soc.reshape(-1, period).mean(axis=0)

            soc_24h = np.roll(soc_24h, -start_hour)

            x = np.arange(24)
            ax.plot(x, soc_24h, label=agent_name)

        ax.set_title(ref_env.unwrapped.buildings[i].name)
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("SoC")
        ax.set_xlim(0, 23)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_ylim(0.0, 1.0)

        if i == building_count - 1:
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
        else:
            ax.legend().set_visible(False)

    plt.tight_layout()
    return fig


def plot_simulation_summary(envs: dict[str, CityLearnEnv], save_dir: str | None = None):
    """Plots KPIs, load and battery SoC profiles.
    Figures are saved only if save_dir exists.

    Parameters
    ----------
    envs: dict[str, CityLearnEnv]
        Mapping of control agent names to environments.
    save_dir: str | None
        Existing directory where figures will be saved.
    """
    save_figs = save_dir is not None and os.path.isdir(save_dir)

    print('#' * 8 + ' BUILDING-LEVEL ' + '#' * 8)

    print('Building-level KPIs:')
    fig = plot_building_kpis(envs)
    if save_figs:
        fig.savefig(f"{save_dir}/building_kpis.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('Building-level simulation period load profiles:')
    fig = plot_building_load_profiles(envs)
    if save_figs:
        fig.savefig(f"{save_dir}/building_load_profiles.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('Building-level daily-average load profiles:')
    fig = plot_building_load_profiles(envs, daily_average=True)
    if save_figs:
        fig.savefig(f"{save_dir}/building_daily_avg_load_profiles.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('Battery SoC profiles:')
    fig = plot_battery_soc_profiles(envs)
    if save_figs:
        fig.savefig(f"{save_dir}/battery_soc_profiles.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('#' * 8 + ' DISTRICT-LEVEL ' + '#' * 8)

    print('District-level KPIs:')
    fig = plot_district_kpis(envs)
    if save_figs:
        fig.savefig(f"{save_dir}/district_kpis.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('District-level simulation period load profiles:')
    fig = plot_district_load_profiles(envs)
    if save_figs:
        fig.savefig(f"{save_dir}/district_load_profiles.png", dpi=300, bbox_inches="tight")
    plt.show()

    print('District-level daily-average load profiles:')
    fig = plot_district_load_profiles(envs, daily_average=True)
    if save_figs:
        fig.savefig(f"{save_dir}/district_daily_avg_load_profiles.png", dpi=300, bbox_inches="tight")
    plt.show()


def plot_actions(actions_list: list[list[float]], building_names: list[str], title: str) -> plt.Figure:
    """Plots action time series for different buildings.

    Parameters
    ----------
    actions_list: list[list[float]]
        List of actions where each element with index, i,
        in list is a list of the actions for different buildings
        taken at time step i.
    building_names: list[str]:
        List of build names that map to the action lists.
    title: str
        Plot axes title

    Returns
    -------
    fig: plt.Figure
        Figure with plotted axes
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    fig.subplots_adjust(right=0.78)

    plot_data = pd.DataFrame(actions_list, columns=building_names)
    x = list(range(plot_data.shape[0]))

    for c in plot_data.columns:
        y = plot_data[c].tolist()
        ax.plot(x, y, label=c)

    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
    ax.set_xlabel('Time step')
    ax.set_ylabel(r'$\frac{kWh}{kWh_{capacity}}$')
    ax.xaxis.set_major_locator(ticker.MultipleLocator(24 * 7))
    ax.set_title(title)

    return fig


def plot_actions_daily_avg(
    actions_list: list[list[float]],
    building_names: list[str],
    title: str,
    steps_per_day: int = 24,
) -> plt.Figure:
    """Plots daily-averaged action/SOC time series for different buildings.

    Assumes actions_list is shaped [T, n_buildings] and that one "day"
    corresponds to `steps_per_day` timesteps (default 24).
    """
    plot_data = pd.DataFrame(actions_list, columns=building_names)

    n_full_days = plot_data.shape[0] // steps_per_day
    plot_data = plot_data.iloc[: n_full_days * steps_per_day]

    day_index = (pd.RangeIndex(len(plot_data)) // steps_per_day)
    daily_avg = plot_data.groupby(day_index).mean()

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    fig.subplots_adjust(right=0.78)
    x = list(range(daily_avg.shape[0]))

    for c in daily_avg.columns:
        ax.plot(x, daily_avg[c].tolist(), label=c)

    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.0)
    ax.set_xlabel("Day")
    ax.set_ylabel(r"$\frac{kWh}{kWh_{capacity}}$")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(7))
    ax.set_title(title)

    return fig


def plot_actions_daily_profile(
    actions_list: list[list[float]],
    building_names: list[str],
    title: str,
    steps_per_day: int = 24,
) -> plt.Figure:
    """Plots average daily (24h) profile for each building."""
    plot_data = pd.DataFrame(actions_list, columns=building_names)

    n_full_days = plot_data.shape[0] // steps_per_day
    plot_data = plot_data.iloc[: n_full_days * steps_per_day]

    hour_index = pd.RangeIndex(len(plot_data)) % steps_per_day

    daily_profile = plot_data.groupby(hour_index).mean()

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    x = list(range(steps_per_day))

    for c in daily_profile.columns:
        ax.plot(x, daily_profile[c].tolist(), label=c)

    ax.set_xlabel("Hour of day")
    ax.set_ylabel(r"$\frac{kWh}{kWh_{capacity}}$")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.0)

    return fig


def plot_rewards(ax: plt.Axes, rewards: list[float], title: str) -> plt.Axes:
    """Plots rewards over training episodes.

    Parameters
    ----------
    rewards: list[float]
        List of reward sum per episode.
    title: str
        Plot axes title

    Returns
    -------
    ax: plt.Axes
        Plotted axes
    """
    ax.plot(rewards)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title(title)

    return ax


def average_epoch_reward(episode_rewards, epochs, episodes):
    """Compute average reward per epoch, truncating any extra episodes.

    Args:
        episode_rewards (list[float]): total reward per episode.
        epochs (int): number of epochs expected.
        episodes (int): number of episodes per epoch.

    Returns:
        list[float]: average reward for each epoch.
    """
    expected = epochs * episodes

    if len(episode_rewards) > expected:
        print(f"Truncating {len(episode_rewards) - expected} extra episodes.")
        episode_rewards = episode_rewards[:expected]

    if len(episode_rewards) < expected:
        print(f"Missing {expected - len(episode_rewards)} episodes, padding with 0.")
        episode_rewards = episode_rewards + [0] * (expected - len(episode_rewards))

    averages = []
    for ii in range(0, expected, episodes):
        chunk = episode_rewards[ii:ii + episodes]
        averages.append(sum(chunk) / len(chunk))
    return averages


def plot_aer(agent_rewards_dict, epochs, episodes_per_epoch):
    """
    Plots the Average Epoch Rewards (AER) for multiple agents.

    Parameters
    ----------
    agent_rewards_dict : dict
        Dictionary where keys are agent names (str) and values are lists of episode rewards.
        Example:
            {
                "DQN": rewards_dqn,
                "PPO": rewards_ppo,
                "SAC": rewards_sac
            }
    epochs : int
        Total number of epochs to consider.
    episodes_per_epoch : int
        Number of episodes in each epoch.

    Returns
    -------
    None
        Displays a matplotlib plot of all agents' AER curves.
    """
    plt.figure(figsize=(10, 6))

    for agent_name, episode_rewards in agent_rewards_dict.items():
        aer_values = average_epoch_reward(episode_rewards, epochs, episodes_per_epoch)
        plt.plot(range(1, len(aer_values) + 1), aer_values, label=agent_name)

    plt.xlabel("Epoch")
    plt.ylabel("Average Reward per Epoch")
    plt.title("Average Epoch Rewards of Agents")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
