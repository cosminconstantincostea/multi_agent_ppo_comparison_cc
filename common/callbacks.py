"""
Ray Tune callbacks shared across the RLlib-based algorithms
(IPPO, IPPO-SP, MAPPO).

Byte-for-byte identical across those notebooks. PPO-specific
(Stable-Baselines3) callbacks live in `algos/ppo.py` instead, since they
depend on PPO's own run-config globals and aren't reused elsewhere.
"""
import subprocess

from ray.tune import Callback


class DriveSync(Callback):
    """
    Callback to sync Ray Tune results to Google Drive after each trial completes.

    This allows:
    - Fast local I/O during training
    - Automatic backup to Drive after each trial
    - Recovery if Colab disconnects

    NOTE: this is a Colab/Drive-era artifact (uses `rsync` against a local
    path and a Drive-mounted path). Once you're not relying on Google
    Drive for persistence (e.g. running on a VM with its own persistent
    disk), you may want to replace this with a plain periodic checkpoint
    to that disk instead — Ray Tune already handles its own
    checkpointing, so this callback is really just the "also back this up
    somewhere else" insurance.
    """

    def __init__(self, local_dir, drive_dir):
        self.local_dir = local_dir
        self.drive_dir = drive_dir
        self.sync_count = 0

    def on_trial_complete(self, iteration, trials, trial, **info):
        """Called after each trial completes (success or failure)."""
        self.sync_count += 1

        print(f"\n{'='*70}")
        print(f"Syncing trial results to Google Drive... (sync #{self.sync_count})")
        print(f"   From: {self.local_dir}")
        print(f"   To:   {self.drive_dir}")

        try:
            result = subprocess.run(
                ['rsync', '-av', '--update', self.local_dir + '/', self.drive_dir + '/'],
                capture_output=True,
                text=True,
                timeout=300,
            )

            if result.returncode == 0:
                print(f"Sync complete! Trial '{trial}' backed up to Drive")
            else:
                print(f"Sync had issues (but continuing): {result.stderr}")

        except subprocess.TimeoutExpired:
            print(f"Sync timed out after 5 minutes (continuing anyway)")
        except Exception as e:
            print(f"Sync failed with error: {e}")
            print(f"   (Training will continue, but this trial may not be backed up)")
