"""Fixed-init pass@k evaluation for QueST on MetaWorld (5 test tasks).

Mirrors eval_quest.py's rollout logic, but:
  * forces per-init coverage (eval_per_init=true), N = eval_rollouts_per_init
    repeats of every init in the fixed pool;
  * enables per-rollout logging (sample_log_dir) so each rollout's
    (env_name, init_hash, success) is written to eval_rollouts_rank{rank}.jsonl;
  * on rank 0, groups rollouts by (env_name, init_hash), computes the unbiased
    pass@k per init  ->  pass@k = 1 - C(n-c, k) / C(n, k)  (n repeats, c succ),
    averages over inits to get per-task pass@k, then over the 5 tasks.

Result is logged to wandb and appended (one JSON line) to $PASSK_RESULT_FILE so a
plotting pass can collect every checkpoint.

Driven by env vars (set by the launcher):
  PASSK_LOG_DIR     dir for the per-rollout jsonl (shared by all ranks). Cleared
                    at start so each checkpoint is fresh.
  PASSK_RESULT_FILE central jsonl that accumulates one record per checkpoint.
  PASSK_K           k in pass@k (default 4).
  PASSK_GROUP       'sft' | 'merged' (tag for plotting).
  PASSK_EPOCH       integer epoch for the x-axis.
"""
import os
import glob
import json
import math
import hydra
import wandb
import datetime
from collections import defaultdict
from hydra.utils import instantiate
from omegaconf import OmegaConf

import random
import numpy as np
import torch
import torch.distributed as dist
import ript.utils.utils as utils
from ript.utils.logger import Logger
from ript.model_loader import load_quest_model

OmegaConf.register_new_resolver("eval", eval, replace=True)


def pass_at_k(n, c, k):
    """Unbiased estimator of pass@k: prob >=1 of k draws (without replacement
    from the n samples) is a success. n samples, c successes."""
    if k > n:
        # not enough samples for this k; fall back to "any success"
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


@hydra.main(config_path="config", version_base=None)
def main(cfg):
    seed = cfg.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_cfg = cfg.training

    dist.init_process_group(backend='gloo', timeout=datetime.timedelta(seconds=10800))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_id = rank % torch.cuda.device_count()
    device = f'cuda:{device_id}'
    torch.cuda.set_device(device)

    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    device_number = cuda_visible_devices.split(',')[device_id] if cuda_visible_devices else str(device_id)
    os.environ['CUDA_VISIBLE_DEVICES'] = device_number

    # ----- task split across ranks -----
    all_tasks = cfg.task.task_names_to_use
    if all_tasks is None or len(all_tasks) == 0:
        if cfg.task.suite_name == 'metaworld':
            import ript.utils.metaworld_utils as mu
            all_tasks = mu.get_env_names(cfg.task.benchmark_name, cfg.task.mode)
        else:
            from libero.libero.benchmark import get_benchmark
            benchmark = get_benchmark(cfg.task.benchmark_name.lower())()
            all_tasks = benchmark.get_task_names()
    rank_to_tasks = {r: [] for r in range(world_size)}
    for ti, tname in enumerate(all_tasks):
        rank_to_tasks[ti % world_size].append(tname)
    local_tasks = rank_to_tasks[rank]
    print(f'[RANK {rank}] world={world_size} device={device} tasks={local_tasks}')

    model, _, _, _ = load_quest_model(cfg=cfg, local_tasks=local_tasks, device=device)

    experiment_dir, experiment_name = utils.get_experiment_dir(cfg)
    os.makedirs(experiment_dir, exist_ok=True)

    # ----- per-rollout log dir (shared across ranks) -----
    log_dir = os.environ.get('PASSK_LOG_DIR') or os.path.join(experiment_dir, 'passk_rollouts')
    os.makedirs(log_dir, exist_ok=True)
    k = int(os.environ.get('PASSK_K', '4'))

    if rank == 0:
        # clear stale jsonl so this checkpoint starts fresh
        for f in glob.glob(os.path.join(log_dir, 'eval_rollouts_rank*.jsonl')):
            os.remove(f)
        wandb.init(dir=experiment_dir, name=experiment_name,
                   config=OmegaConf.to_container(cfg, resolve=True), **cfg.logging)
        logger = Logger(train_cfg.log_interval)
    else:
        logger = None
    dist.barrier()  # ensure dir cleared before any rank writes

    num_parallel_envs = cfg.task.env_runner.num_parallel_envs
    env_runner_kwargs = dict(
        task_names_to_use=local_tasks,
        num_parallel_envs=num_parallel_envs,
        reset_type='ori',
    )
    if cfg.task.suite_name == 'metaworld':
        env_runner_kwargs['benchmark_seed'] = cfg.seed
    env_runner = instantiate(cfg.task.env_runner, **env_runner_kwargs)
    env_runner.current_rollout_phase = 'eval'
    env_runner.sample_log_dir = log_dir  # enables per-rollout jsonl

    print(f'[RANK {rank}] running pass@{k} rollouts (per-init x{cfg.task.env_runner.eval_rollouts_per_init})')
    _ = env_runner.run(model, n_video=0, do_tqdm=train_cfg.use_tqdm)
    dist.barrier()  # all ranks finished writing jsonl

    if rank == 0:
        # ----- aggregate from all ranks' jsonl -----
        groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # env -> init_hash -> [c, n]
        for path in sorted(glob.glob(os.path.join(log_dir, 'eval_rollouts_rank*.jsonl'))):
            with open(path) as fh:
                for line in fh:
                    rec = json.loads(line)
                    env, ih = rec['env_name'], rec['init_hash']
                    cn = groups[env][ih]
                    cn[1] += 1
                    cn[0] += 1 if rec['success'] else 0

        per_task_passk, per_task_meta = {}, {}
        for env, inits in groups.items():
            vals = [pass_at_k(n, c, k) for (c, n) in inits.values()]
            per_task_passk[env] = float(np.mean(vals))
            per_task_meta[env] = {
                'n_inits': len(inits),
                'reps_per_init': int(np.mean([n for (_, n) in inits.values()])),
                'mean_success_rate': float(np.mean([c / n for (c, n) in inits.values()])),
            }
        mean_passk = float(np.mean(list(per_task_passk.values()))) if per_task_passk else 0.0

        print(f'[pass@{k}] per-task: {per_task_passk}')
        print(f'[pass@{k}] mean over {len(per_task_passk)} tasks: {mean_passk:.4f}')

        # wandb
        log_payload = {f'pass_at_{k}': {'mean': mean_passk}}
        for env, v in per_task_passk.items():
            log_payload[f'pass_at_{k}'][env] = v
        logger.log(log_payload, step=int(os.environ.get('PASSK_EPOCH', '0')))

        # central result file + local json
        record = {
            'group': os.environ.get('PASSK_GROUP', 'unknown'),
            'epoch': int(os.environ.get('PASSK_EPOCH', '0')),
            'variant': cfg.variant_name,
            'checkpoint': cfg.checkpoint_path,
            'k': k,
            f'mean_pass_at_{k}': mean_passk,
            'per_task': per_task_passk,
            'per_task_meta': per_task_meta,
        }
        with open(os.path.join(experiment_dir, f'pass_at_{k}.json'), 'w') as fh:
            json.dump(record, fh, indent=2)
        result_file = os.environ.get('PASSK_RESULT_FILE')
        if result_file:
            os.makedirs(os.path.dirname(result_file), exist_ok=True)
            with open(result_file, 'a') as fh:
                fh.write(json.dumps(record) + '\n')

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
