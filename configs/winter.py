"""
Winter-season configuration: train/test time-step windows and the
per-algorithm experiment identifiers (day_simulation/project_name) used
to build EXP_ROOT/LOCAL_ROOT paths.

The train/test windows themselves are computed once via
`common.env_utils.compute_season_windows()` — this module just records
the winter-specific selection of which window keys to use, plus the
exact identifiers/paths that were used for the runs reported in the
thesis (so re-running with these configs reproduces the original
experiment naming).
"""
from common.env_utils import compute_season_windows

_windows = compute_season_windows()

TRAIN_START_TIME_STEP = _windows['winter_train_start']
TRAIN_END_TIME_STEP = _windows['winter_train_end']
TEST_START_TIME_STEP = _windows['winter_test_start']
TEST_END_TIME_STEP = _windows['winter_test_end']

DRIVE_SIMULATIONS_ROOT = '/content/drive/MyDrive/Università/2_Magistrale/RES/Thesis/06_simulations'

# Per-algorithm run identifiers (day_simulation + project_name), as used
# for the runs reported in the thesis. EXP_ROOT = DRIVE_SIMULATIONS_ROOT/<ALGO>/<day_simulation><project_name>
RUN_IDS = {
    'PPO': {
        'day_simulation': "2026_01_30",
        'project_name': "_PPO_Agent_Winter_Optuna_trial_v1",
    },
    'IPPO': {
        'day_simulation': "2026_02_14",
        'project_name': "_IPPO_Winter_Optuna_trial_v1",
    },
    'IPPO_SP': {
        'day_simulation': "2026_02_16",
        'project_name': "_IPPO_psharing_Winter_Optuna_trial_v1",
    },
    'MAPPO': {
        'day_simulation': "2026_02_14",
        'project_name': "_MAPPO_Winter_Optuna_trial_v1",
    },
}


def exp_root(algo: str) -> str:
    """Build the Drive experiment-root path for a given algorithm key
    ('PPO', 'IPPO', 'IPPO_SP', 'MAPPO'), winter season."""
    run_id = RUN_IDS[algo]
    folder = 'IPPO' if algo == 'IPPO_SP' else algo
    return f"{DRIVE_SIMULATIONS_ROOT}/{folder}/{run_id['day_simulation']}{run_id['project_name']}"


def local_root(algo: str) -> str:
    """Build the local (e.g. /content on Colab) scratch path for a given
    algorithm key, winter season."""
    import os
    run_id = RUN_IDS[algo]
    return os.path.join("/content", run_id['day_simulation'] + run_id['project_name'])
