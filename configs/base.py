"""
Configuration shared by every algorithm (PPO, IPPO, IPPO-SP, MAPPO) and
both seasons. Season-specific values (train/test windows, project names,
paths) live in `configs/summer.py` and `configs/winter.py`.
"""

# --- Dataset ---
TRAIN_DATASET = 'citylearn_challenge_2022_phase_all'
TEST_DATASET = 'citylearn_challenge_2022_phase_all'
SCHEMA_PATH = "/content/drive/MyDrive/Università/2_Magistrale/RES/Thesis/00_CityLearnDataset/schema.json"
# Alternative schema paths used during development (kept for reference):
# SCHEMA_PATH = "/content/drive/MyDrive/path/to/schema.json"
# SCHEMA_PATH = "/home/allenwu/Desktop/work/MARLlib_CityLearn2/citylearn_challenge_2022_phase_1/schema.json"

# --- Buildings / episode ---
EPISODE_TIME_STEPS = 24  # one day per episode-period unit used in building/period selection
RANDOM_SEED = 42
BUILDING_COUNT = 4  # thesis used 4 buildings: B01, B10, B13, B16

ACTIVE_OBSERVATIONS = [
    'hour',
    'day_type',
    'solar_generation',
    'net_electricity_consumption',
    'electrical_storage_soc',
]

# --- PPO-specific (single agent) ---
CENTRAL_AGENT_PPO = True

# --- IPPO / IPPO-SP / MAPPO (RLlib) shared training shape ---
RLLIB_HIDDEN_SIZES = [64, 64]
RLLIB_ACTIVATION = "tanh"
