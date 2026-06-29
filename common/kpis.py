"""
KPI computation and normalization utilities.

`get_kpis` and `normalize_kpis_to_reference` were byte-for-byte identical
across all 10 original notebooks. `compute_flatness_building_and_district`
came from the Results notebooks (it's the function used to build the
flatness/std-dev improvement tables in the thesis, e.g. Table 5.3).
"""
import pandas as pd
import numpy as np
from citylearn.citylearn import CityLearnEnv


def get_kpis(env: CityLearnEnv) -> pd.DataFrame:
    """Returns evaluation KPIs.

    Electricity cost and carbon emissions KPIs are provided
    at the building-level and average district-level. Average daily peak,
    ramping and (1 - load factor) KPIs are provided at the district level.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment instance.

    Returns
    -------
    kpis: pd.DataFrame
        KPI table.
    """
    kpis = env.unwrapped.evaluate()

    # names of KPIs to retrieve from evaluate function
    kpi_names = {
        'cost_total': 'Cost',
        'carbon_emissions_total': 'Emissions',
        'daily_peak_average': 'Avg. daily peak',
        'ramping_average': 'Ramping',
        'monthly_one_minus_load_factor_average': '1 - load factor',
    }
    kpis = kpis[(kpis['cost_function'].isin(kpi_names))].dropna()
    kpis['cost_function'] = kpis['cost_function'].map(lambda x: kpi_names[x])

    # round up the values to 2 decimal places for readability
    kpis['value'] = kpis['value'].round(2)

    # rename the column that defines the KPIs
    kpis = kpis.rename(columns={'cost_function': 'kpi'})

    # Add epsilon to prevent division by zero in 1 - load factor calculation
    epsilon = 1e-9
    kpis.loc[kpis['kpi'] == '1 - load factor', 'value'] = kpis.loc[
        kpis['kpi'] == '1 - load factor', 'value'
    ].apply(lambda x: x if x != 0 else epsilon)

    return kpis


def normalize_kpis_to_reference(kpis: pd.DataFrame, reference_env_id: str) -> pd.DataFrame:
    """
    Normalize KPI values relative to a reference environment.

    The reference environment's KPI values become 1.0, and all others
    are divided by those baseline values.

    Parameters
    ----------
    kpis : pd.DataFrame
        Combined KPI table containing multiple env_ids.
        Must include columns ['env_id', 'kpi', 'name', 'value'].
        (For district-level KPIs, 'name' can be missing or NaN — handled automatically.)
    reference_env_id : str
        Environment ID to use as baseline for normalization.

    Returns
    -------
    pd.DataFrame
        Same KPI table with normalized 'value' column.
    """
    kpis = kpis.copy()

    baseline = kpis[kpis['env_id'] == reference_env_id].copy()
    if 'name' not in baseline.columns:
        baseline['name'] = None  # for district-level where name may be missing

    baseline_lookup = baseline.set_index(['kpi', 'name'])['value']

    def normalize_row(row):
        key = (row['kpi'], row.get('name', None))
        base_val = baseline_lookup.get(key, None)
        if base_val is not None and base_val != 0:
            return row['value'] / base_val
        else:
            return row['value']  # leave unchanged if no baseline or zero baseline

    kpis['value'] = kpis.apply(normalize_row, axis=1)

    return kpis


def compute_flatness_building_and_district(
    envs: dict[str, CityLearnEnv],
    baseline_name: str,
    daily_average: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes standard deviation-based flattening improvement relative to baseline
    at both building and district levels.

    District net consumption is computed as the sum of building net consumption
    at each time step.

    Parameters
    ----------
    envs : dict[str, CityLearnEnv]
        Dictionary of {agent_name: environment}.
    baseline_name : str
        Key in envs corresponding to the baseline agent.
    daily_average : bool, default=False
        If True, reshapes each time series to (-1, 24) and averages across days,
        returning a 24-hour average profile.

    Returns
    -------
    building_df : pd.DataFrame
        Columns: [Building, Agent, Std_Dev, Flattening_Improvement_%]
    district_df : pd.DataFrame
        Columns: [Agent, Std_Dev, Flattening_Improvement_%]
    """
    if baseline_name not in envs:
        raise KeyError(
            f"baseline_name='{baseline_name}' not found in envs keys: {list(envs.keys())}"
        )

    # ---------- BUILDING-LEVEL EXTRACTION ----------
    building_data: dict[str, dict[str, np.ndarray]] = {}

    for agent_name, env in envs.items():
        for building in env.unwrapped.buildings:
            y = np.asarray(building.net_electricity_consumption)

            if daily_average:
                y = y.reshape(-1, 24).mean(axis=0)

            building_data.setdefault(building.name, {})[agent_name] = y

    # ---------- BUILDING-LEVEL METRICS ----------
    building_rows = []

    for building_name, agents in building_data.items():
        baseline_profile = agents[baseline_name]
        sigma_baseline = np.std(baseline_profile)

        for agent_name, profile in agents.items():
            sigma = np.std(profile)
            improvement = 0.0 if agent_name == baseline_name else 100 * (1 - sigma / sigma_baseline)

            building_rows.append({
                "Building": building_name,
                "Agent": agent_name,
                "Std_Dev": float(sigma),
                "Flattening_Improvement_%": float(improvement),
            })

    building_df = pd.DataFrame(building_rows)

    # ---------- DISTRICT-LEVEL PROFILES ----------
    district_profiles: dict[str, np.ndarray] = {}

    for agent_name, env in envs.items():
        series_list = []
        for building in env.unwrapped.buildings:
            y = np.asarray(building.net_electricity_consumption)

            if daily_average:
                y = y.reshape(-1, 24).mean(axis=0)

            series_list.append(y)

        district_profiles[agent_name] = np.sum(series_list, axis=0)

    # ---------- DISTRICT-LEVEL METRICS ----------
    district_rows = []
    sigma_baseline_district = np.std(district_profiles[baseline_name])

    for agent_name, profile in district_profiles.items():
        sigma = np.std(profile)
        improvement = 0.0 if agent_name == baseline_name else 100 * (1 - sigma / sigma_baseline_district)

        district_rows.append({
            "Agent": agent_name,
            "Std_Dev": float(sigma),
            "Flattening_Improvement_%": float(improvement),
        })

    district_df = pd.DataFrame(district_rows)

    return building_df, district_df
