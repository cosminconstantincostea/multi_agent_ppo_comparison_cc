"""
Summer-season configuration: train/test time-step windows and the
per-algorithm experiment identifiers (day_simulation/project_name) used
to build EXP_ROOT/LOCAL_ROOT paths. See `winter.py` docstring for details
on how these are derived.
"""
from common.env_utils import compute_season_windows

_windows = compute_season_windows()

TRAIN_START_TIME_STEP = _windows['summer_train_start']
TRAIN_END_TIME_STEP = _windows['summer_train_end']
TEST_START_TIME_STEP = _windows['summer_test_start']
TEST_END_TIME_STEP = _windows['summer_test_end']

DRIVE_SIMULATIONS_ROOT = '/content/drive/MyDrive/Università/2_Magistrale/RES/Thesis/06_simulations'

# Per-algorithm run identifiers, as used for the runs reported in the thesis.
# NOTE: IPPO_SP's summer project_name ends in "_v2" (vs "_v1" for winter) —
# this matches the original notebook exactly; not a typo introduced here.
RUN_IDS = {
    'PPO': {
        'day_simulation': "2026_01_30",
        'project_name': "_PPO_Agent_Summer_Optuna_trial_v1",
    },
    'IPPO': {
        'day_simulation': "2026_02_13",
        'project_name': "_IPPO_Summer_Optuna_trial_v1",
    },
    'IPPO_SP': {
        'day_simulation': "2026_02_15",
        'project_name': "_IPPO_psharing_Summer_Optuna_trial_v2",
    },
    'MAPPO': {
        'day_simulation': "2026_02_13",
        'project_name': "_MAPPO_Summer_Optuna_trial_v1",
    },
}


def exp_root(algo: str) -> str:
    """Build the Drive experiment-root path for a given algorithm key
    ('PPO', 'IPPO', 'IPPO_SP', 'MAPPO'), summer season."""
    run_id = RUN_IDS[algo]
    folder = 'IPPO' if algo == 'IPPO_SP' else algo
    return f"{DRIVE_SIMULATIONS_ROOT}/{folder}/{run_id['day_simulation']}{run_id['project_name']}"


def local_root(algo: str) -> str:
    """Build the local (e.g. /content on Colab) scratch path for a given
    algorithm key, summer season."""
    import os
    run_id = RUN_IDS[algo]
    return os.path.join("/content", run_id['day_simulation'] + run_id['project_name'])
