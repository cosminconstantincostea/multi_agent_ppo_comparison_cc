"""
Automatic Ray resource configuration based on available hardware
(and optionally, planned trial count for Optuna+ASHA runs).

Byte-for-byte identical across IPPO, IPPO-SP, MAPPO, and Results notebooks.
"""
import os

import psutil


def auto_configure_resources(
    min_workers_per_trial=2,
    max_workers_per_trial=12,
    ram_per_env_gb=0.8,
    verbose=True
):
    """
    Automatically configure Ray resources based on available hardware.

    Parameters:
    -----------
    min_workers_per_trial : int
        Minimum env_runners per trial (default: 2)
    max_workers_per_trial : int
        Maximum env_runners per trial (default: 12)
    ram_per_env_gb : float
        Estimated RAM per environment in GB (default: 0.8)
    verbose : bool
        Print configuration details (default: True)

    Returns:
    --------
    config : dict
        {
            'num_cpus': int,              # For ray.init()
            'NUM_ENV_RUNNERS': int,       # Workers per trial
            'max_concurrent_trials': int, # Parallel trials
        }
    """
    AVAILABLE_CPUS = os.cpu_count()
    AVAILABLE_RAM_GB = psutil.virtual_memory().total / (1024**3)

    RESERVED_CPUS = max(2, int(AVAILABLE_CPUS * 0.10))
    USABLE_CPUS = AVAILABLE_CPUS - RESERVED_CPUS

    CPUS_PER_TRIAL_BASE = 2

    TARGET_CPUS_PER_TRIAL = max(
        CPUS_PER_TRIAL_BASE + min_workers_per_trial,
        int(USABLE_CPUS * 0.30)
    )
    NUM_ENV_RUNNERS = min(
        TARGET_CPUS_PER_TRIAL - CPUS_PER_TRIAL_BASE,
        max_workers_per_trial
    )

    max_concurrent_trials = max(1, USABLE_CPUS // (NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE))

    ACTUAL_CPUS_USED = max_concurrent_trials * (NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE)
    LEFTOVER_CPUS = USABLE_CPUS - ACTUAL_CPUS_USED

    if LEFTOVER_CPUS >= max_concurrent_trials:
        EXTRA_WORKERS = LEFTOVER_CPUS // max_concurrent_trials
        NUM_ENV_RUNNERS = min(NUM_ENV_RUNNERS + EXTRA_WORKERS, max_workers_per_trial)

    CPUS_PER_TRIAL = NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE
    TOTAL_CPUS_USED = max_concurrent_trials * CPUS_PER_TRIAL

    TOTAL_ENVS = max_concurrent_trials * NUM_ENV_RUNNERS
    ESTIMATED_RAM_USAGE = TOTAL_ENVS * ram_per_env_gb
    RAM_UTILIZATION = (ESTIMATED_RAM_USAGE / AVAILABLE_RAM_GB) * 100

    if RAM_UTILIZATION > 80:
        reduction_factor = 0.8 / (RAM_UTILIZATION / 100)
        new_workers = max(min_workers_per_trial, int(NUM_ENV_RUNNERS * reduction_factor))

        if verbose:
            print(f"⚠️  RAM Warning: {RAM_UTILIZATION:.0f}% estimated usage")
            print(f"   Reducing NUM_ENV_RUNNERS: {NUM_ENV_RUNNERS} → {new_workers}")

        NUM_ENV_RUNNERS = new_workers
        CPUS_PER_TRIAL = NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE
        TOTAL_CPUS_USED = max_concurrent_trials * CPUS_PER_TRIAL
        TOTAL_ENVS = max_concurrent_trials * NUM_ENV_RUNNERS
        ESTIMATED_RAM_USAGE = TOTAL_ENVS * ram_per_env_gb
        RAM_UTILIZATION = (ESTIMATED_RAM_USAGE / AVAILABLE_RAM_GB) * 100

    config = {
        'num_cpus': AVAILABLE_CPUS,
        'NUM_ENV_RUNNERS': NUM_ENV_RUNNERS,
        'max_concurrent_trials': max_concurrent_trials,
    }

    if verbose:
        print("\n" + "="*70)
        print("AUTO-CONFIGURATION")
        print("="*70)
        print(f"Hardware Detected:")
        print(f"  Total CPUs:           {AVAILABLE_CPUS}")
        print(f"  Reserved for system:  {RESERVED_CPUS}")
        print(f"  Usable CPUs:          {USABLE_CPUS}")
        print(f"  Total RAM:            {AVAILABLE_RAM_GB:.1f} GB")
        print(f"\nOptimal Configuration:")
        print(f"  NUM_ENV_RUNNERS:        {NUM_ENV_RUNNERS}")
        print(f"  max_concurrent_trials:  {max_concurrent_trials}")
        print(f"  CPUs per trial:         {CPUS_PER_TRIAL}")
        print(f"  Total CPUs used:        {TOTAL_CPUS_USED}/{USABLE_CPUS} ({TOTAL_CPUS_USED/USABLE_CPUS*100:.0f}%)")
        print(f"\nResource Estimates:")
        print(f"  Total environments:     {TOTAL_ENVS}")
        print(f"  Est. RAM usage:         {ESTIMATED_RAM_USAGE:.1f}/{AVAILABLE_RAM_GB:.1f} GB ({RAM_UTILIZATION:.0f}%)")
        print(f"  RAM per environment:    {ram_per_env_gb:.1f} GB")
        print("="*70 + "\n")

    return config


def auto_configure_resources_with_trials(
    num_trials=60,
    min_workers_per_trial=2,
    max_workers_per_trial=12,
    ram_per_env_gb=0.8,
    asha_reduction_factor=2,
    grace_period_fraction=0.25,
    verbose=True
):
    """
    Automatically configure Ray resources based on available hardware AND trial count.

    Strategy:
    - Few trials (< 10): Maximize speed per trial (more workers, fewer concurrent)
    - Many trials (> 30): Maximize throughput (more concurrent, moderate workers)
    - With ASHA: Account for early stopping to optimize total time

    Parameters:
    -----------
    num_trials : int
        Total number of trials to run
    min_workers_per_trial : int
        Minimum env_runners per trial (default: 2)
    max_workers_per_trial : int
        Maximum env_runners per trial (default: 12)
    ram_per_env_gb : float
        Estimated RAM per environment in GB (default: 0.8)
    asha_reduction_factor : int
        ASHA reduction factor (default: 2 means keep top 50%)
    grace_period_fraction : float
        Fraction of full training to reach grace period (default: 0.25)
    verbose : bool
        Print configuration details (default: True)

    Returns:
    --------
    config : dict
        Configuration dictionary with optimal settings
    """
    AVAILABLE_CPUS = os.cpu_count()
    AVAILABLE_RAM_GB = psutil.virtual_memory().total / (1024**3)

    RESERVED_CPUS = max(2, int(AVAILABLE_CPUS * 0.10))
    USABLE_CPUS = AVAILABLE_CPUS - RESERVED_CPUS

    CPUS_PER_TRIAL_BASE = 2

    # ========================================================================
    # STRATEGY BASED ON TRIAL COUNT
    # ========================================================================
    trials_at_grace = num_trials
    trials_at_rung_1 = num_trials / asha_reduction_factor
    trials_at_rung_2 = trials_at_rung_1 / asha_reduction_factor
    trials_complete = max(1, trials_at_rung_2 / asha_reduction_factor)

    effective_trials = (
        trials_at_grace * grace_period_fraction +
        trials_at_rung_1 * 0.5 +
        trials_at_rung_2 * 0.75 +
        trials_complete * 1.0
    )

    if verbose:
        print(f"\nASHA Progression Estimate:")
        print(f"  Trials reaching grace:    {trials_at_grace:.0f}")
        print(f"  Trials reaching rung 1:   {trials_at_rung_1:.0f}")
        print(f"  Trials reaching rung 2:   {trials_at_rung_2:.0f}")
        print(f"  Trials completing full:   {trials_complete:.0f}")
        print(f"  Effective trial count:    {effective_trials:.1f}")

    # ========================================================================
    # DETERMINE STRATEGY: THROUGHPUT vs SPEED
    # ========================================================================
    if num_trials <= 5:
        throughput_score = 0.0
    elif num_trials <= 15:
        throughput_score = 0.3
    elif num_trials <= 40:
        throughput_score = 0.6
    else:
        throughput_score = 0.8

    if USABLE_CPUS >= 40:
        throughput_score = min(1.0, throughput_score + 0.2)
    elif USABLE_CPUS <= 8:
        throughput_score = max(0.0, throughput_score - 0.2)

    if verbose:
        print(f"\nStrategy Score:")
        print(f"  Throughput focus: {throughput_score:.1f} (0=speed, 1=throughput)")

    # ========================================================================
    # CALCULATE WORKERS PER TRIAL
    # ========================================================================
    base_target = int(USABLE_CPUS * 0.30)

    workers_adjustment = (1 - throughput_score)
    target_workers = int(
        min_workers_per_trial +
        (base_target - CPUS_PER_TRIAL_BASE) * workers_adjustment
    )

    NUM_ENV_RUNNERS = max(
        min_workers_per_trial,
        min(target_workers, max_workers_per_trial)
    )

    # ========================================================================
    # CALCULATE CONCURRENT TRIALS
    # ========================================================================
    CPUS_PER_TRIAL = NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE

    max_possible_concurrent = USABLE_CPUS // CPUS_PER_TRIAL

    optimal_for_trials = max(1, int(num_trials * 0.20))

    max_concurrent_trials = min(max_possible_concurrent, optimal_for_trials)

    max_concurrent_trials = max(1, min(max_concurrent_trials, 10))

    # ========================================================================
    # REDISTRIBUTE LEFTOVER CPUS
    # ========================================================================
    ACTUAL_CPUS_USED = max_concurrent_trials * CPUS_PER_TRIAL
    LEFTOVER_CPUS = USABLE_CPUS - ACTUAL_CPUS_USED

    if LEFTOVER_CPUS >= max_concurrent_trials and NUM_ENV_RUNNERS < max_workers_per_trial:
        EXTRA_WORKERS = LEFTOVER_CPUS // max_concurrent_trials
        NUM_ENV_RUNNERS = min(NUM_ENV_RUNNERS + EXTRA_WORKERS, max_workers_per_trial)
        CPUS_PER_TRIAL = NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE
        ACTUAL_CPUS_USED = max_concurrent_trials * CPUS_PER_TRIAL

    # ========================================================================
    # RAM CONSTRAINT CHECK
    # ========================================================================
    TOTAL_ENVS = max_concurrent_trials * NUM_ENV_RUNNERS
    ESTIMATED_RAM_USAGE = TOTAL_ENVS * ram_per_env_gb
    RAM_UTILIZATION = (ESTIMATED_RAM_USAGE / AVAILABLE_RAM_GB) * 100

    if RAM_UTILIZATION > 80:
        reduction_factor = 0.75 / (RAM_UTILIZATION / 100)
        new_workers = max(min_workers_per_trial, int(NUM_ENV_RUNNERS * reduction_factor))

        if verbose:
            print(f"\n⚠️  RAM Warning: {RAM_UTILIZATION:.0f}% estimated usage")
            print(f"   Reducing NUM_ENV_RUNNERS: {NUM_ENV_RUNNERS} → {new_workers}")

        NUM_ENV_RUNNERS = new_workers
        CPUS_PER_TRIAL = NUM_ENV_RUNNERS + CPUS_PER_TRIAL_BASE
        ACTUAL_CPUS_USED = max_concurrent_trials * CPUS_PER_TRIAL
        TOTAL_ENVS = max_concurrent_trials * NUM_ENV_RUNNERS
        ESTIMATED_RAM_USAGE = TOTAL_ENVS * ram_per_env_gb
        RAM_UTILIZATION = (ESTIMATED_RAM_USAGE / AVAILABLE_RAM_GB) * 100

    # ========================================================================
    # TIME ESTIMATION
    # ========================================================================
    SECONDS_PER_1K_TIMESTEPS_BASE = 10  # With 1 worker
    speedup_from_workers = min(NUM_ENV_RUNNERS * 0.85, NUM_ENV_RUNNERS)
    seconds_per_1k = SECONDS_PER_1K_TIMESTEPS_BASE / speedup_from_workers

    grace_timesteps = 14400
    full_timesteps = 288000

    time_to_grace = (grace_timesteps / 1000) * seconds_per_1k
    time_to_rung1 = ((grace_timesteps * 2) / 1000) * seconds_per_1k
    time_to_rung2 = ((grace_timesteps * 4) / 1000) * seconds_per_1k
    time_to_complete = (full_timesteps / 1000) * seconds_per_1k

    total_compute = (
        trials_at_grace * time_to_grace +
        (trials_at_rung_1 - trials_at_rung_2) * (time_to_rung1 - time_to_grace) +
        (trials_at_rung_2 - trials_complete) * (time_to_rung2 - time_to_rung1) +
        trials_complete * (time_to_complete - time_to_rung2)
    )

    wall_clock_time = total_compute / max_concurrent_trials
    estimated_hours = wall_clock_time / 3600

    # ========================================================================
    # BUILD CONFIGURATION
    # ========================================================================
    config = {
        'num_cpus': AVAILABLE_CPUS,
        'NUM_ENV_RUNNERS': NUM_ENV_RUNNERS,
        'max_concurrent_trials': max_concurrent_trials,
        'estimated_hours': estimated_hours,
        'strategy': 'throughput' if throughput_score > 0.5 else 'speed',
    }

    if verbose:
        print("\n" + "="*70)
        print("AUTO-CONFIGURATION WITH TRIAL COUNT")
        print("="*70)
        print(f"Input Parameters:")
        print(f"  Total trials:         {num_trials}")
        print(f"  ASHA reduction:       {asha_reduction_factor}x (keep top {100/asha_reduction_factor:.0f}%)")

        print(f"\nHardware Detected:")
        print(f"  Total CPUs:           {AVAILABLE_CPUS}")
        print(f"  Reserved for system:  {RESERVED_CPUS}")
        print(f"  Usable CPUs:          {USABLE_CPUS}")
        print(f"  Total RAM:            {AVAILABLE_RAM_GB:.1f} GB")

        print(f"\nOptimal Configuration:")
        print(f"  Strategy:               {config['strategy'].upper()}")
        print(f"  NUM_ENV_RUNNERS:        {NUM_ENV_RUNNERS}")
        print(f"  max_concurrent_trials:  {max_concurrent_trials}")
        print(f"  CPUs per trial:         {CPUS_PER_TRIAL}")
        print(f"  Total CPUs used:        {ACTUAL_CPUS_USED}/{USABLE_CPUS} ({ACTUAL_CPUS_USED/USABLE_CPUS*100:.0f}%)")

        print(f"\nResource Estimates:")
        print(f"  Total environments:     {TOTAL_ENVS}")
        print(f"  Est. RAM usage:         {ESTIMATED_RAM_USAGE:.1f}/{AVAILABLE_RAM_GB:.1f} GB ({RAM_UTILIZATION:.0f}%)")

        print(f"\nTime Estimation:")
        print(f"  Time per trial (grace): {time_to_grace/60:.1f} min")
        print(f"  Time per trial (full):  {time_to_complete/60:.1f} min")
        print(f"  Total compute time:     {total_compute/3600:.1f} hours")
        print(f"  Est. wall clock time:   {estimated_hours:.1f} hours")
        print("="*70 + "\n")

    return config
