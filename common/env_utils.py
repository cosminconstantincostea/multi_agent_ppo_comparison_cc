"""
Building and simulation-period selection utilities.

These functions were byte-for-byte identical across all 10 original
notebooks (PPO/IPPO/IPPO-SP/MAPPO/Results x summer/winter).
"""
import os

import numpy as np
import pandas as pd
from citylearn.data import DataSet


def select_buildings(
    dataset_name: str, count: int, seed: int, buildings_to_exclude: list[str] = None,
) -> list[str]:
    """Randomly select buildings from a CityLearn dataset.

    Parameters
    ----------
    dataset_name: str
        CityLearn dataset to query buildings from.
    count: int
        Number of buildings to set as active in schema.
    seed: int
        Seed for pseudo-random number generator.
    buildings_to_exclude: list[str]
        List of buildings to exclude from selection pool.

    Returns
    -------
    buildings: list[str]
    """
    assert 1 <= count <= 15, 'count must be between 1 and 15'

    np.random.seed(seed)

    schema = DataSet().get_schema(dataset_name)
    buildings = list(schema['buildings'].keys())

    # remove buildings 12 and 15 as they have peculiarities in their data
    # that are not relevant for this application
    buildings_to_exclude = [] if buildings_to_exclude is None \
        else [b for b in buildings_to_exclude]
    buildings_to_exclude += ['Building_12', 'Building_15']

    for b in buildings_to_exclude:
        if b in buildings:
            buildings.remove(b)

    buildings = np.random.choice(buildings, count, replace=False)

    return buildings.tolist()


def select_simulation_period(
    dataset_name: str, count: int, seed: int,
    simulation_periods_to_exclude: list[tuple[int, int]] = None,
) -> tuple[int, int, int, int, int, int]:
    """Randomly select environment simulation start/end time steps covering
    a specified number of days, split 70/30 into train/test.

    NOTE: this function is carried over from the original notebooks for
    completeness, but it is NOT actually called anywhere in the original
    pipeline — the real summer/winter train/test windows are computed
    directly by `compute_season_windows` below (calendar-month based,
    not randomly sampled). It also has a latent bug: it references a
    module-level `building_name` variable that it never defines itself
    (the original notebooks only worked because an unrelated earlier
    cell happened to leave `building_name = 'Building_1'` in global
    scope). Treat this as legacy/dead code unless you specifically want
    randomly-sampled simulation windows.

    Parameters
    ----------
    dataset_name: str
        CityLearn dataset to query buildings from.
    count: int
        Number of simulation days.
    seed: int
        Seed for pseudo-random number generator.
    simulation_periods_to_exclude: list[tuple[int, int]]
        List of simulation periods to exclude from selection pool.

    Returns
    -------
    simulation_start_time_step, simulation_end_time_step,
    training_start_time_step, training_end_time_step,
    testing_start_time_step, testing_end_time_step : int
    """
    assert 1 <= count <= 365, 'count must be between 1 and 365.'

    np.random.seed(seed)

    schema = DataSet().get_schema(dataset_name)
    root_directory = schema['root_directory']
    # NOTE: `building_name` must exist in the caller's scope — see docstring.
    filename = schema['buildings'][building_name]['carbon_intensity']  # noqa: F821
    filepath = os.path.join(root_directory, filename)
    time_steps = pd.read_csv(filepath).shape[0]

    simulation_start_time_step_list = np.arange(0, time_steps, 24 * count)

    if simulation_periods_to_exclude is not None:
        simulation_start_time_step_list_to_exclude = \
            [s for s, e in simulation_periods_to_exclude]
        simulation_start_time_step_list = np.setdiff1d(
            simulation_start_time_step_list,
            simulation_start_time_step_list_to_exclude,
        )

    simulation_start_time_step = np.random.choice(
        simulation_start_time_step_list, size=1
    )[0]
    simulation_end_time_step = simulation_start_time_step + 24 * count - 1

    # 70% training / 30% testing split
    training_days = int(count * 0.7)
    testing_days = int(count * 0.3)
    training_time_steps = training_days * 24
    testing_time_steps = testing_days * 24

    training_start_time_step = simulation_start_time_step
    training_end_time_step = simulation_start_time_step + training_time_steps - 1

    testing_start_time_step = training_end_time_step + 1
    testing_end_time_step = testing_start_time_step + testing_time_steps - 1

    return (
        simulation_start_time_step, simulation_end_time_step,
        training_start_time_step, training_end_time_step,
        testing_start_time_step, testing_end_time_step,
    )


def compute_season_windows(
    dataset_name: str = 'citylearn_challenge_2022_phase_all',
    reference_building: str = 'Building_1',
) -> dict:
    """Compute the actual summer/winter train/test time-step windows used
    throughout the project. This is the calendar-month based logic that
    every notebook ran inline (cell ~36) before picking `TRAIN_START_TIME_STEP`
    etc. for its specific season.

    Returns
    -------
    dict with keys: summer_train_start, summer_train_end,
    summer_test_start, summer_test_end, winter_train_start,
    winter_train_end, winter_test_start, winter_test_end,
    plus `root_directory` and `building_data` for reference/debugging.
    """
    schema = DataSet().get_schema(dataset_name)
    root_directory = schema['root_directory']

    filename = schema['buildings'][reference_building]['energy_simulation']
    filepath = os.path.join(root_directory, filename)
    building_data = pd.read_csv(filepath)

    months = building_data['month'].to_numpy().tolist()

    summer_train_start = months.index(6) - 1
    summer_train_end = 8759 - 24
    summer_test_start = months.index(8)
    summer_test_end = months.index(9) - 1

    winter_train_start = months.index(10)
    winter_train_end = months.index(12) - 1 - 24
    winter_test_start = months.index(12)
    winter_test_end = months.index(1) - 1

    return {
        'summer_train_start': summer_train_start,
        'summer_train_end': summer_train_end,
        'summer_test_start': summer_test_start,
        'summer_test_end': summer_test_end,
        'winter_train_start': winter_train_start,
        'winter_train_end': winter_train_end,
        'winter_test_start': winter_test_start,
        'winter_test_end': winter_test_end,
        'root_directory': root_directory,
        'building_data': building_data,
    }
