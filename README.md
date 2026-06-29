# CityLearn MARL — Multi-Agent RL Building Energy Optimization

Code for the thesis *"Multi-Agent Reinforcement Learning Building Energy
Optimization: Taxonomy and Experimental Evaluation in CityLearn"*.
Compares single-agent PPO against IPPO, IPPO-SP, and MAPPO across four
heterogeneous buildings (B01, B10, B13, B16) in the CityLearn 2022
environment, for both summer and winter seasons.

This repo was reorganized from 10 original Colab notebooks (5 algorithms
x 2 seasons: PPO/IPPO/IPPO-SP/MAPPO/Results, each x summer/winter) into a
deduplicated Python package. See "Migration notes" below for what
changed and why, and "Bugs found in the original notebooks" for a full
list of issues identified during the reorganization (most preserved for
behavioral parity, a few fixed — each flagged explicitly).

## Structure

```
citylearn-marl/
├── common/             # Shared utilities (byte-identical across all 10 originals)
│   ├── imports.py        # Reference list of the full third-party dependency surface
│   ├── env_utils.py       # select_buildings, select_simulation_period, compute_season_windows
│   ├── rewards.py          # CustomReward (single-agent), CustomReward_MA (multi-agent)
│   ├── kpis.py               # get_kpis, normalize_kpis_to_reference, compute_flatness_building_and_district
│   ├── plotting.py            # All plot_* functions, plot_aer + average_epoch_reward
│   ├── resources.py            # auto_configure_resources(_with_trials) — Ray hardware sizing
│   └── callbacks.py             # DriveSync (Ray Tune callback)
├── envs/
│   ├── rllib_env.py        # RLlib env wrapper for IPPO / IPPO-SP
│   └── rllib_env_mappo.py  # RLlib env wrapper for MAPPO (adds centralized-critic "state")
├── algos/
│   ├── ppo.py        # Single-agent PPO (SB3): callbacks, env factory, Optuna objective
│   ├── ippo.py        # IPPO: Ray Tune trainable + Optuna search space
│   ├── ippo_sp.py      # IPPO-SP: same as IPPO but with a single shared policy
│   └── mappo.py         # MAPPO: MAPPOTorchRLModule (centralized critic) + trainable
├── configs/
│   ├── base.py        # Dataset, schema path, building count, shared constants
│   ├── winter.py       # Winter train/test windows + per-algorithm experiment IDs
│   └── summer.py       # Summer train/test windows + per-algorithm experiment IDs
└── scripts/
    ├── run_ppo.py
    ├── run_ippo.py
    ├── run_ippo_sp.py
    ├── run_mappo.py
    └── run_results_comparison.py   # Loads trained models, runs test rollouts, builds comparison tables/plots
```

## Setup

```bash
pip install -r requirements.txt
```

Then, from the repo root:

```bash
python scripts/run_ppo.py --season winter
python scripts/run_ippo.py --season winter
python scripts/run_ippo_sp.py --season winter
python scripts/run_mappo.py --season winter
python scripts/run_results_comparison.py --season winter --ppo-model-path /path/to/best_model.zip
```

Swap `--season winter` for `--season summer` for the other season.

## Migration notes

The original 10 notebooks shared roughly 2,200 lines of byte-identical
code (setup, plotting, KPI computation, reward classes, resource
auto-config, Drive-sync callback) — all consolidated into `common/`.
IPPO and IPPO-SP were nearly identical algorithms (~4 lines of real
difference: shared vs. per-agent policy mapping) and are kept as
separate files per your preference, rather than merged behind a flag.

The `Results` notebooks (`wResults.ipynb`/`sResults.ipynb`) had re-pasted
the *entire* training pipeline for all four algorithms inline (every
cell from the other four notebooks, verbatim) before getting to their
own unique content. That duplication is gone — `scripts/run_results_comparison.py`
keeps only what was genuinely unique to those notebooks: loading each
trained model/checkpoint and running deterministic test rollouts to
build the final comparison tables and plots.

**Global-variable closures.** The original notebooks relied heavily on
bare module-level globals (e.g. `objective(trial)` reading `EXP_ROOT`,
`TRAIN_SCHEMA`, etc. directly from notebook scope; Ray Tune trainables
like `train_ippo(config)` reading `SCHEMA_PATH`, `NUM_CPUS`, `AGENT_IDS`
the same way). This works in a single notebook's linear execution but is
fragile to refactor. Each `algos/*.py` module instead exposes a
`make_objective(run_config)` / `make_train_*(static_config)` factory that
returns a closure over an explicit config dict — same runtime behavior,
but the dependency is visible rather than implicit.

**Ray + custom reward packaging.** The original notebooks wrote
`CustomReward_MA` out to a standalone `/content/custom_reward.py` via a
Jupyter `%%writefile` cell, specifically so Ray's worker processes
(which can't see classes defined inline in a notebook's `__main__`)
could import it. Since `common/rewards.py` is already a real importable
module in this package, that workaround is unnecessary as long as the
package is installed (`pip install -e .` or equivalent) in whatever
environment your Ray workers run in. For local/single-machine Ray
(typical for one Colab/VM GPU instance) this is automatic; for a
multi-node Ray cluster, make sure every node has the package installed.

## Bugs found in the original notebooks

Documented here for transparency. Most are preserved as-is (to keep
behavioral parity with what actually produced the thesis results);
a few were fixed, each noted explicitly in the relevant module's
docstring/comments.

1. **`plot_aer` / `average_epoch_reward` cross-file dependency** —
   `plot_aer` was defined in all 5 algorithm notebooks but called
   `average_epoch_reward`, which was only ever defined in the PPO
   notebook. In IPPO/IPPO-SP/MAPPO/Results, calling `plot_aer` would
   have raised `NameError` — though it turns out `plot_aer` is never
   actually invoked in those notebooks, so this was latent/dormant.
   **Fixed** in `common/plotting.py`: `average_epoch_reward` now lives
   alongside `plot_aer` so it works everywhere.

2. **Duplicate `plot_simulation_summary` definitions** — every original
   notebook defined this function twice in a row (an earlier version
   without `save_dir` support, immediately shadowed by a complete one).
   Only the complete version is kept in `common/plotting.py`.

3. **`AverageRewardCallback` undefined-variable bug** — references
   `avg_reward` in an f-string where it should be `avr_reward`. Only
   triggers if `verbose > 0`; also, this callback is created
   (`callback_base`) but never actually attached to `model.learn(...)`
   in the real training run, so the bug is dormant either way. Fixed
   in `algos/ppo.py` (renamed to the correct variable), with a comment
   explaining why it never surfaced.

4. **`select_simulation_period` dead code with a latent bug** — this
   function references a bare `building_name` global it never defines
   itself; it only "worked" in the original notebooks because an
   unrelated earlier cell happened to leave `building_name = 'Building_1'`
   in scope. Turns out this function is never actually called anywhere
   in the pipeline — the real summer/winter windows are computed
   directly inline (now `common/env_utils.compute_season_windows`).
   Kept in `common/env_utils.py` for completeness with a docstring
   warning, but not used anywhere.

5. **`auto_configure_resources_with_trials` computed but unused** — every
   IPPO/IPPO-SP/MAPPO notebook calls this function to auto-detect
   hardware-appropriate Ray settings, but then the "full optimization"
   branch immediately overrides the result with hardcoded constants
   (`NUM_ENV_RUNNERS=2, NUM_CPUS=40, MAX_CONCURRENT_TRIALS=10`) instead of
   using what was computed. Preserved as the default behavior in
   `scripts/run_ippo.py` / `run_ippo_sp.py` / `run_mappo.py`; pass
   `--use-auto-config` to actually use the auto-detected values instead.

6. **IPPO-SP Results rollout stale variable reference** — in the original
   `wResults.ipynb`, the IPPO-SP test rollout computed
   `agent_ids = list(test_env_ippo.get_agent_ids())` — referencing the
   previous cell's plain IPPO environment instead of its own
   `test_env_ippo_shared`. Harmless only because both environments
   happen to have the same building set / agent IDs. **Fixed** in
   `scripts/run_results_comparison.py` to reference the correct
   environment.

7. **Leftover PPO debug code pasted into the IPPO/MAPPO notebooks** — the
   IPPO and MAPPO notebooks both contain a tail of cells that build a
   fresh, untrained `PPO_test_env` and run a baseline rollout against
   it — apparently copy-pasted from the PPO notebook for a quick sanity
   comparison, not part of IPPO/MAPPO's own logic. Not carried over into
   this repo's `algos/ippo.py` / `algos/mappo.py` since it wasn't genuine
   IPPO/MAPPO behavior; the real comparison logic lives in
   `scripts/run_results_comparison.py`.

8. **Stale "Summer"/"Winter" naming in error-message strings** — a couple
   of `raise ValueError(...)` messages in the winter notebooks reference
   `project_name = '_IPPO_Summer_Optuna_trial_v1'` in their example text
   (copy-paste artifact from when the summer notebook was cloned to make
   the winter one). Cosmetic only — these strings are never evaluated,
   only shown to a human if the check fails. Not reproduced in this repo's
   scripts.

9. **Consistent `+1` offset in RLlib timestep windows** — `TRAIN_END_TIMESTEP`
   and `EVAL_END_TIMESTEP` get a `+1` in all three RLlib-based notebooks
   (IPPO, IPPO-SP, MAPPO) that single-agent PPO's window calc does not
   have. This is consistent across all three RLlib notebooks (not a
   typo) and is preserved exactly as-is in `scripts/run_ippo.py`,
   `run_ippo_sp.py`, `run_mappo.py` — flagged inline so it isn't mistaken
   for an introduced bug later.

## Architectural notes (for paper-writing reference)

- **MAPPO has a transfer barrier; IPPO-SP does not.** MAPPO's centralized
  critic input dimensionality is fixed to the training building count
  (see `global_obs_dim = local_obs_dim * num_agents` in
  `envs/rllib_env_mappo.py`), so a MAPPO policy trained on N buildings
  can't be directly deployed on a different building count. IPPO-SP's
  shared policy only ever sees local observations, so it has no such
  constraint — this is the practical-deployment argument for preferring
  IPPO-SP even where MAPPO achieves stronger KPIs at fixed scale.
- **Yang et al. (2023)'s "MAPPO"** is architecturally equivalent to this
  thesis's IPPO-SP (parameter sharing, no centralized critic, local
  observations only) — see `algos/ippo_sp.py` vs `algos/mappo.py` for the
  concrete code-level distinction this taxonomy is built on.
