# Reproduction entry points

- `run_metaworld_pi05_rl.sh`: MetaWorld pi05 PPO training.
- `run_metaworld_pi05_eval_aligned.sh`: configurable MetaWorld pi05 evaluation.
- `run_libero_pi05_rl.sh`: LIBERO-10 pi05 PPO training using
  `examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`.

All launchers accept additional Hydra overrides after their environment-based
defaults. They run detached by default, write stdout to `outputlogs/`, and store
a PID file beside the log. Set `DETACH=0` for foreground execution.
