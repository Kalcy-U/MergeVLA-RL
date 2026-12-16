import numpy as np
import hashlib
import json
import os
import torch.distributed as dist
import re

import ript.utils.metaworld_utils as mu
import wandb
from tqdm import tqdm

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None


class MetaWorldRunner():
    def __init__(self,
                 env_factory,
                 benchmark_name,
                 mode, # train or test
                 rollouts_per_env,
                 fps=10,
                 debug=False,
                 random_task=False,
                 num_parallel_envs=None,
                 reset_type='ori',
                 task_names_to_use=None,
                 benchmark_seed=None,
                 eval_per_init=False,
                 eval_rollouts_per_init=1,
                 ):
        self.env_factory = env_factory
        self.benchmark_name = benchmark_name
        self.benchmark_seed = benchmark_seed
        # Eval coverage mode: when eval_per_init is True, enumerate every init in
        # this env's fixed pool and run each exactly eval_rollouts_per_init times
        # (deterministic full coverage) instead of random-with-replacement
        # sampling of `rollouts_per_env` inits. Expand N (distinct inits) by
        # changing benchmark_seed across runs.
        self.eval_per_init = eval_per_init
        self.eval_rollouts_per_init = int(eval_rollouts_per_init)
        self.benchmark = mu.get_benchmark(benchmark_name, seed=benchmark_seed) if not debug else None
        self.mode = mode
        self.rollouts_per_env = rollouts_per_env
        self.fps = fps
        self.random_task = random_task
        self.num_parallel_envs = num_parallel_envs
        self.reset_type = reset_type
        self.sample_log_dir = None
        self.current_global_step = None
        self.current_rollout_phase = None
        self._debug_video_counter = 0

        self.env_names = mu.get_env_names(self.benchmark_name, self.mode)
        # Restrict to this rank's tasks when provided (matches LiberoRunner behavior).
        if task_names_to_use is not None and len(task_names_to_use) > 0:
            self.env_names = [n for n in self.env_names if n in task_names_to_use]
        

    def run(self, policy, n_video=0, do_tqdm=False, save_video_fn=None, run_env_names=None):
        # print

        if run_env_names is None:
            env_names = self.env_names
        else:
            env_names = run_env_names

        successes, per_env_any_success, rewards = [], [], []
        per_env_success_rates, per_env_rewards = {}, {}
        videos = {}
        for env_name in tqdm(env_names, disable=not do_tqdm):

            any_success = False
            env_succs, env_rews, env_video = [], [], []
            if getattr(self, 'eval_per_init', False):
                # Enumerate the fixed init pool, each repeated eval_rollouts_per_init times.
                tasks = mu.get_tasks(self.benchmark, self.mode)
                env_tasks = [task for task in tasks if task.env_name == env_name]
                group = [task for task in env_tasks for _ in range(self.eval_rollouts_per_init)]
                rollouts = self.run_policy_in_env(
                    env_name, policy, env_init_states=group, render=n_video > 0)
            else:
                rollouts = self.run_policy_in_env(env_name, policy, render=n_video > 0)
            for i, (success, total_reward, episode) in enumerate(rollouts):
                any_success = any_success or success
                successes.append(success)
                env_succs.append(success)
                env_rews.append(total_reward)
                rewards.append(total_reward)

                # if i < n_video:
                #     if save_video_fn is not None:
                #         video_hwc = np.array(episode['render'])
                #         video_chw = video_hwc.transpose((0, 3, 1, 2))
                #         save_video_fn(video_chw, env_name, i)
                #     else:
                #         env_video.extend(episode['render'])
                    
            per_env_success_rates[env_name] = np.mean(env_succs)
            per_env_rewards[env_name] = np.mean(env_rews)
            per_env_any_success.append(any_success)

            # if len(env_video) > 0:
            #     video_hwc = np.array(env_video)
            #     video_chw = video_hwc.transpose((0, 3, 1, 2))
            #     videos[env_name] = wandb.Video(video_chw, fps=self.fps)
            
        # output['rollout'] = {}
        output = {}
        output['rollout'] = {
            'overall_success_rate': np.mean(successes),
            'overall_average_reward': np.mean(rewards),
            'environments_solved': int(np.sum(per_env_any_success)),
            'rollout_count': len(successes),
        }
        output['rollout_success_rate'] = {}
        for env_name in env_names:
            output['rollout_success_rate'][env_name] = per_env_success_rates[env_name]
            # This metric isn't that useful
            # output[f'rollout_detail/average_reward_{env_name}'] = per_env_rewards[env_name]
        # if len(videos) > 0:
        #     output['rollout_videos'] = {}
        # for env_name in videos:

        #     output['rollout_videos'][env_name] = videos[env_name]
        
        return output

    def create_env(self, env_name):
        env_id = self.env_names.index(env_name)
        env = self.env_factory(env_name=env_name)
        tasks = mu.get_tasks(self.benchmark, self.mode)
        
        env_tasks = [task for task in tasks if task.env_name == env_name]
        return env, env_id, env_tasks

    def _debug_video_enabled(self):
        value = os.environ.get("DEBUG_VIDEO", "")
        return value.lower() not in ("", "0", "false", "no", "off")

    def _safe_name(self, value):
        return re.sub(r"[^A-Za-z0-9_.=-]+", "-", str(value))[:180]

    def _task_hash(self, env_name, task):
        task_data = getattr(task, 'data', None)
        if isinstance(task_data, bytes):
            payload = task_data
        elif task_data is not None:
            payload = np.asarray(task_data).tobytes()
        else:
            payload = repr(task).encode('utf-8')
        return f"{env_name}:{hashlib.sha256(payload).hexdigest()[:12]}"

    def _task_index(self, env_tasks, task):
        task_hash = self._task_hash(getattr(task, "env_name", "unknown"), task)
        for idx, candidate in enumerate(env_tasks):
            if self._task_hash(getattr(candidate, "env_name", "unknown"), candidate) == task_hash:
                return idx
        return None

    def _video_dir(self):
        base_dir = self.sample_log_dir or os.path.join(os.getcwd(), "outputlogs", "debug_videos")
        rank = dist.get_rank() if dist.is_initialized() else 0
        path = os.path.join(base_dir, "debug_videos", f"rank{rank}")
        os.makedirs(path, exist_ok=True)
        return path

    def _save_debug_video(self, episode, metadata):
        if not self._debug_video_enabled() or "render" not in episode:
            return None
        if imageio is None:
            print("[DEBUG_VIDEO] imageio is unavailable; skipping video save", flush=True)
            return None

        frames = np.asarray(episode["render"])
        if frames.size == 0:
            return None
        success = bool(metadata.get("success", False))
        state_hash = metadata.get("state_hash") or metadata.get("init_hash") or "none"
        short_hash = self._safe_name(str(state_hash).split(":")[-1])
        step = metadata.get("global_step", "none")
        phase = metadata.get("phase") or self.current_rollout_phase or "unknown"
        env_name = metadata.get("env_name", "unknown")
        task_id = metadata.get("task_id", "unknown")
        task_index = metadata.get("task_index", metadata.get("init_select_idx", "unknown"))
        rollout_index = metadata.get("rollout_index", "unknown")

        self._debug_video_counter += 1
        stem = self._safe_name(
            f"step={step}_phase={phase}_task={env_name}_taskid={task_id}_"
            f"stask={task_index}_init={short_hash}_rollout={rollout_index}_success={int(success)}_"
            f"n={self._debug_video_counter:06d}"
        )
        video_path = os.path.join(self._video_dir(), f"{stem}.mp4")
        json_path = os.path.join(self._video_dir(), f"{stem}.json")

        try:
            imageio.mimsave(video_path, frames, fps=self.fps)
        except Exception as exc:
            video_path = os.path.join(self._video_dir(), f"{stem}.gif")
            try:
                imageio.mimsave(video_path, frames, fps=self.fps)
            except Exception as gif_exc:
                print(f"[DEBUG_VIDEO] failed to save video: mp4={exc} gif={gif_exc}", flush=True)
                return None

        with open(json_path, "w") as f:
            json.dump(metadata, f, sort_keys=True, indent=2)
        print(f"[DEBUG_VIDEO] saved {video_path}", flush=True)
        return video_path

    def _print_rollout_result(self, metadata):
        print(
            "[METAWORLD] "
            f"p={metadata.get('phase')} "
            f"global_step={metadata.get('global_step')} "
            f"task_id={metadata.get('task_id')} "
            f"state_hash={metadata.get('state_hash')} "
            f"success={metadata.get('success')}",
            flush=True,
        )

    def run_policy_in_env(self, env_name, policy, render=False, created_env=None, task_ind=None):
        env, _, env_tasks = self.create_env(env_name)
        # if created_env is None:
            # env, _, env_tasks = self.create_env(env_name)
        # else:
            # env, _, env_tasks = created_env
        count = 0
        # env.reset()
        with tqdm(total=self.rollouts_per_env, desc=f"Rollouts for {env_name}") as pbar:
            while count < self.rollouts_per_env:
                if len(env_tasks) > 0:
                    if task_ind is None:
                        task = env_tasks[count % len(env_tasks)]
                        print(f'running task {count % len(env_tasks)} of {env_name}')
                    else:
                        task = env_tasks[task_ind]
                        print(f'running task {task_ind} of {env_name}')
                    env.set_task(task)
                success, total_reward, episode = self.run_episode(env, 
                                                                env_name, 
                                                                policy,
                                                                render)
                count += 1
                # print(f"count+1: {count}")
                pbar.update(1)
                yield success, total_reward, episode
        
        env.close()
        del env

    def run_episode(self, env, env_name, policy, render=False):
        obs, _ = env.reset()
        # breakpoint()
        if hasattr(policy, 'get_action'):
            policy.reset()
            policy_object = policy
            # breakpoint()
            policy = lambda obs, task_id: policy_object.get_action(obs, task_id)
        
        done, success, total_reward = False, False, 0

        episode = {key: [value[-1]] for key, value in obs.items()}
        episode['actions'] = []
        episode['terminated'] = []
        episode['truncated'] = []
        episode['reward'] = []
        episode['success'] = []
        if render:
            episode['render'] = [env.render()]

        task_id = mu.get_index(env_name)

        # count = 0

        while not done:
            obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
            action = policy(obs, task_id).squeeze()
            # action = env.action_space.sample()
            action = np.clip(action, env.action_space.low, env.action_space.high)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            obs = next_obs

            for key, value in obs.items():
                episode[key].append(value[-1])
            episode['actions'].append(action)
            episode['terminated'].append(terminated)
            episode['truncated'].append(truncated)
            episode['reward'].append(reward)
            episode['success'].append(info['success'])
            if int(info["success"]) == 1:
                success = True
            if render:
                episode['render'].append(env.render())

            # count += 1
            # if count > 50:
            #     break

        episode = {key: np.array(value) for key, value in episode.items()}
        return success, total_reward, episode
    

class MetaWorldRunner_rl(MetaWorldRunner):
    def run_policy_in_env(self, env_name, policy, env_init_states=None,
                          render=False, created_env=None, random_init=False,
                          debug_context=None):
        """RL rollout generator compatible with RolloutGenerator.generate_rollouts.

        Unlike LIBERO (flat sim-state vectors), a MetaWorld init is a `Task`
        object. `env.set_task(task)` sets `_freeze_rand_vec=True` and pins
        `_last_rand_vec`, so every reset after it is identical -- exactly the
        paired-init condition RLOO needs.

        Args:
            env_init_states: list of MetaWorld `Task`s, one per rollout in the
                RLOO group (all identical for a group). If None / random_init,
                a random task is drawn per rollout from this env's task set.
        """
        if created_env is None:
            env, _, env_tasks = self.create_env(env_name)
            owns_env = True
        else:
            env, _, env_tasks = created_env
            owns_env = False

        if env_init_states is not None and not random_init:
            group_tasks = list(env_init_states)
            task_source = "fixed_group"
        else:
            # diverse init: random task per rollout
            n = len(env_init_states) if env_init_states is not None else self.rollouts_per_env
            group_tasks = [env_tasks[np.random.randint(len(env_tasks))] for _ in range(n)]
            task_source = "random_per_rollout"

        debug_render = render or self._debug_video_enabled()
        rank = dist.get_rank() if dist.is_initialized() else 0
        phase = self.current_rollout_phase or "rollout"
        debug_context = debug_context or {}

        try:
            for rollout_index, task in enumerate(group_tasks):
                if task is not None and len(env_tasks) > 0:
                    env.set_task(task)
                task_index = self._task_index(env_tasks, task) if task is not None else None
                state_hash = debug_context.get("init_hash")
                if state_hash is None:
                    state_hash = self._task_hash(env_name, task) if task is not None else None
                success, total_reward, episode = self.run_episode(
                    env, env_name, policy, debug_render)
                metadata = {
                    "rank": rank,
                    "global_step": debug_context.get("global_step", self.current_global_step),
                    "phase": phase,
                    "env_name": env_name,
                    "task_id": mu.get_index(env_name),
                    "task_index": task_index,
                    "stask": task_index,
                    "local_task_index": debug_context.get("local_task_index"),
                    "sample_task_id": debug_context.get("sample_task_id"),
                    "sample_index": debug_context.get("sample_index"),
                    "batch_index": debug_context.get("batch_index"),
                    "rollout_index": rollout_index,
                    "task_source": task_source,
                    "init_select_idx": debug_context.get("init_select_idx", task_index),
                    "init_hash": state_hash,
                    "state_hash": state_hash,
                    "success": bool(success),
                    "reward": float(total_reward),
                    "episode_len": int(len(episode.get("actions", []))),
                }
                self._print_rollout_result(metadata)
                self._log_eval_rollout(metadata)
                self._save_debug_video(episode, metadata)
                yield success, total_reward, episode
        finally:
            if owns_env:
                env.close()
                del env

    def _log_eval_rollout(self, record):
        if self.sample_log_dir is None or self.current_rollout_phase != "eval":
            return
        os.makedirs(self.sample_log_dir, exist_ok=True)
        rank = dist.get_rank() if dist.is_initialized() else 0
        path = os.path.join(self.sample_log_dir, f"eval_rollouts_rank{rank}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def run_episode(self, env, env_name, policy, render=False):
        obs, _ = env.reset()
        # breakpoint()
        if hasattr(policy, 'get_action'):
            policy.reset()
            policy_object = policy
            # breakpoint()
            policy = lambda obs, task_id: policy_object.get_action(obs, task_id)
        
        done, success, total_reward = False, False, 0
        policy_inference_steps = 0

        episode = {key: [value[-1]] for key, value in obs.items()}
        episode['actions'] = []
        episode['terminated'] = []
        episode['truncated'] = []
        episode['reward'] = []
        episode['success'] = []
        all_context_tokens = []
        all_action_indices = []
        if render:
            episode['render'] = [env.render()]

        task_id = mu.get_index(env_name)

        count = 0


        while not done:
            obs = {k: np.expand_dims(v, 0) for k, v in obs.items()}
            # action = policy(obs, task_id).squeeze()
            # action = env.action_space.sample()
            action, context_tokens, action_indices = policy(obs, task_id)
            action = np.clip(action, env.action_space.low, env.action_space.high).squeeze()

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            obs = next_obs

            if context_tokens is not None and action_indices is not None:
                policy_inference_steps += 1
                all_context_tokens.append(context_tokens)
                all_action_indices.append(action_indices)

            for key, value in obs.items():
                episode[key].append(value[-1])
            episode['actions'].append(action)
            episode['terminated'].append(terminated)
            episode['truncated'].append(truncated)
            episode['reward'].append(reward)
            episode['success'].append(info['success'])
            if int(info["success"]) == 1:
                success = True
            if render:
                episode['render'].append(env.render())

            count += 1
            # if count > 50:
            #     break
        episode = {key: np.array(value) for key, value in episode.items()}

        episode['context_tokens'] = np.stack(all_context_tokens, axis=0)[:, 0]
        episode['action_indices'] = np.stack(all_action_indices, axis=0)[:, 0]
        episode['policy_inference_steps'] = np.array(policy_inference_steps).reshape(1)
        
        return success, total_reward, episode
