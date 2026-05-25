"""
Evaluate action smoothness at different action-generation inference steps.

Smoothness is measured as the mean squared adjacent action difference:
    mean_t,d (a[t + 1, d] - a[t, d]) ** 2

PushT actions are unnormalized pixel-space target positions, so the raw MSE has
pixel^2 units. The script also reports pixel RMSE and a 512-pixel normalized
MSE, which are usually easier to interpret.

The script uses the same PushT rollout seeds as the checkpoint config, records the
action chunks sent to the environment, and writes both per-run logs and summary
tables.
"""

import copy
import csv
import json
import math
import os
import pathlib
import sys

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import click
import dill
import hydra
import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace


DEFAULT_STEPS = "100,90,80,70,60,50,40,30,20,10,5,1"
DEFAULT_ACTION_SCALE = 512.0
SMOOTHNESS_METRICS = [
    'action_diff_mse',
    'action_diff_rmse_px',
    'action_diff_mse_norm',
    'action_diff_mse_intra_chunk',
    'action_diff_rmse_intra_chunk_px',
    'action_diff_mse_intra_chunk_norm',
    'action_diff_mse_chunk_boundary',
    'action_diff_rmse_chunk_boundary_px',
    'action_diff_mse_chunk_boundary_norm',
]


def parse_steps(value):
    steps = [int(x.strip()) for x in value.split(',') if x.strip()]
    if len(steps) == 0:
        raise click.BadParameter("must contain at least one positive integer")
    if any(x <= 0 for x in steps):
        raise click.BadParameter("all inference steps must be positive")
    return steps


def prepare_cfg_for_eval(cfg, disable_videos, n_envs):
    cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(cfg, False)

    if disable_videos:
        cfg.task.env_runner.n_train_vis = 0
        cfg.task.env_runner.n_test_vis = 0

    if n_envs is not None:
        cfg.task.env_runner.n_envs = n_envs

    return cfg


def load_policy_from_checkpoint(checkpoint, output_dir, device):
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model

    policy.to(torch.device(device))
    policy.eval()
    return cfg, policy


def action_diff_mse(actions):
    actions = np.asarray(actions)
    if actions.shape[0] < 2:
        return float('nan')
    diff = np.diff(actions, axis=0)
    return float(np.mean(np.square(diff)))


def finite_sqrt(value):
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return float('nan')
    return float(math.sqrt(value))


def normalize_mse(value, action_scale):
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return float('nan')
    return float(value / (action_scale ** 2))


def nan_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float('nan')
    return float(np.nanmean(arr))


def nan_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float('nan')
    return float(np.nanstd(arr))


def action_diff_mse_from_diffs(diffs):
    if len(diffs) == 0:
        return float('nan')
    return float(np.mean(np.concatenate(diffs, axis=0)))


def action_smoothness_stats(action_chunks, action_scale):
    chunks = [
        np.asarray(chunk, dtype=np.float64)
        for chunk in action_chunks
        if chunk is not None and len(chunk) > 0
    ]
    if len(chunks) == 0:
        raw_mse = float('nan')
        intra_mse = float('nan')
        boundary_mse = float('nan')
    else:
        action_sequence = np.concatenate(chunks, axis=0)
        raw_mse = action_diff_mse(action_sequence)

        intra_diffs = [
            np.square(np.diff(chunk, axis=0)).reshape(-1)
            for chunk in chunks
            if chunk.shape[0] >= 2
        ]
        intra_mse = action_diff_mse_from_diffs(intra_diffs)

        boundary_diffs = [
            np.square(chunks[i + 1][0] - chunks[i][-1]).reshape(-1)
            for i in range(len(chunks) - 1)
        ]
        boundary_mse = action_diff_mse_from_diffs(boundary_diffs)

    return {
        'action_diff_mse': raw_mse,
        'action_diff_rmse_px': finite_sqrt(raw_mse),
        'action_diff_mse_norm': normalize_mse(raw_mse, action_scale),
        'action_diff_mse_intra_chunk': intra_mse,
        'action_diff_rmse_intra_chunk_px': finite_sqrt(intra_mse),
        'action_diff_mse_intra_chunk_norm': normalize_mse(intra_mse, action_scale),
        'action_diff_mse_chunk_boundary': boundary_mse,
        'action_diff_rmse_chunk_boundary_px': finite_sqrt(boundary_mse),
        'action_diff_mse_chunk_boundary_norm': normalize_mse(boundary_mse, action_scale),
    }


def get_metric_with_fallback(log, prefix, metric, action_scale):
    value = log.get(prefix + metric + '_mean')
    if value is not None:
        return value

    raw_mse = log.get(prefix + 'action_diff_mse_mean')
    if raw_mse is None:
        return None
    if metric == 'action_diff_rmse_px':
        return finite_sqrt(raw_mse)
    if metric == 'action_diff_mse_norm':
        return normalize_mse(raw_mse, action_scale)
    return None


def get_global_metric_with_fallback(log, metric, action_scale):
    value = log.get('mean_' + metric)
    if value is not None:
        return value

    raw_mse = log.get('mean_action_diff_mse')
    if raw_mse is None:
        return None
    if metric == 'action_diff_rmse_px':
        return finite_sqrt(raw_mse)
    if metric == 'action_diff_mse_norm':
        return normalize_mse(raw_mse, action_scale)
    return None


def run_pusht_image_with_actions(env_runner, policy, action_scale):
    device = policy.device
    env = env_runner.env

    n_envs = len(env_runner.env_fns)
    n_inits = len(env_runner.env_init_fn_dills)
    n_chunks = math.ceil(n_inits / n_envs)

    all_rewards = [None] * n_inits
    all_action_chunks = [None] * n_inits

    for chunk_idx in range(n_chunks):
        start = chunk_idx * n_envs
        end = min(n_inits, start + n_envs)
        this_global_slice = slice(start, end)
        this_n_active_envs = end - start
        this_local_slice = slice(0, this_n_active_envs)

        this_init_fns = env_runner.env_init_fn_dills[this_global_slice]
        n_diff = n_envs - len(this_init_fns)
        if n_diff > 0:
            this_init_fns.extend([env_runner.env_init_fn_dills[0]] * n_diff)
        assert len(this_init_fns) == n_envs

        env.call_each('run_dill_function', args_list=[(x,) for x in this_init_fns])

        obs = env.reset()
        past_action = None
        policy.reset()
        action_chunks = [[] for _ in range(this_n_active_envs)]

        pbar = tqdm.tqdm(
            total=env_runner.max_steps,
            desc=f"Smoothness rollout {chunk_idx + 1}/{n_chunks}",
            leave=False,
            mininterval=env_runner.tqdm_interval_sec)
        done = False
        while not done:
            np_obs_dict = dict(obs)
            if env_runner.past_action and (past_action is not None):
                np_obs_dict['past_action'] = past_action[
                    :, -(env_runner.n_obs_steps - 1):].astype(np.float32)

            obs_dict = dict_apply(
                np_obs_dict,
                lambda x: torch.from_numpy(x).to(device=device))

            with torch.no_grad():
                action_dict = policy.predict_action(obs_dict)

            np_action_dict = dict_apply(
                action_dict,
                lambda x: x.detach().to('cpu').numpy())
            action = np_action_dict['action']

            for local_idx in range(this_n_active_envs):
                action_chunks[local_idx].append(action[local_idx].copy())

            obs, reward, done, info = env.step(action)
            done = np.all(done)
            past_action = action

            pbar.update(action.shape[1])
        pbar.close()

        all_rewards[this_global_slice] = env.call('get_attr', 'reward')[this_local_slice]
        for local_idx in range(this_n_active_envs):
            global_idx = start + local_idx
            all_action_chunks[global_idx] = action_chunks[local_idx]

    _ = env.reset()

    log = dict()
    grouped_scores = dict()
    grouped_smoothness = dict()
    for i in range(n_inits):
        seed = env_runner.env_seeds[i]
        prefix = env_runner.env_prefixs[i]
        max_reward = float(np.max(all_rewards[i]))
        smoothness_stats = action_smoothness_stats(
            all_action_chunks[i],
            action_scale=action_scale)

        grouped_scores.setdefault(prefix, list()).append(max_reward)
        grouped_smoothness.setdefault(prefix, dict())
        for metric, value in smoothness_stats.items():
            grouped_smoothness[prefix].setdefault(metric, list()).append(value)

        log[prefix + f'sim_max_reward_{seed}'] = max_reward
        for metric, value in smoothness_stats.items():
            log[prefix + f'{metric}_{seed}'] = value

    for prefix, values in grouped_scores.items():
        log[prefix + 'mean_score'] = float(np.mean(values))
    for prefix, metric_values in grouped_smoothness.items():
        for metric, values in metric_values.items():
            log[prefix + f'{metric}_mean'] = nan_mean(values)
            log[prefix + f'{metric}_std'] = nan_std(values)

    for metric in SMOOTHNESS_METRICS:
        train_smooth = log.get(f'train/{metric}_mean')
        test_smooth = log.get(f'test/{metric}_mean')
        if train_smooth is not None and test_smooth is not None:
            log[f'mean_{metric}'] = float((train_smooth + test_smooth) / 2.0)

    return log


def evaluate_one(checkpoint, method, inference_steps, output_dir, device,
        disable_videos=True, n_envs=None, action_scale=DEFAULT_ACTION_SCALE):
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg, policy = load_policy_from_checkpoint(
        checkpoint=checkpoint,
        output_dir=str(output_dir),
        device=device)

    if hasattr(policy, 'num_inference_steps'):
        policy.num_inference_steps = inference_steps
    else:
        raise RuntimeError(
            f"Policy {type(policy)} has no num_inference_steps attribute")

    cfg = prepare_cfg_for_eval(
        cfg=cfg,
        disable_videos=disable_videos,
        n_envs=n_envs)

    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=str(output_dir))

    try:
        log = run_pusht_image_with_actions(
            env_runner,
            policy,
            action_scale=action_scale)
    finally:
        if hasattr(env_runner, 'env'):
            env_runner.env.close()

    log['method'] = method
    log['checkpoint'] = str(checkpoint)
    log['num_inference_steps'] = inference_steps
    log['use_flow_matching'] = bool(getattr(policy, 'use_flow_matching', False))

    with open(output_dir / 'smoothness_log.json', 'w') as f:
        json.dump(log, f, indent=2, sort_keys=True)

    return log


def write_plot(rows, output_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] failed to import matplotlib, skipping plot: {e}")
        return

    output_dir = pathlib.Path(output_dir)
    methods = [
        ('ddpm', 'Diffusion Policy (DDPM)', 'o'),
        ('flow_matching', 'Flow Matching', 's'),
    ]
    steps = sorted({int(row['num_inference_steps']) for row in rows})
    by_method_step = {
        (row['method'], int(row['num_inference_steps'])): row
        for row in rows
    }

    def plot_metric(metric, ylabel, filename):
        plt.figure(figsize=(8, 5), dpi=160)
        has_data = False
        for method, label, marker in methods:
            xs = list()
            ys = list()
            for step in steps:
                row = by_method_step.get((method, step))
                if row is None:
                    continue
                value = row.get(metric)
                if value is None:
                    continue
                xs.append(step)
                ys.append(float(value))
            if len(xs) == 0:
                continue
            has_data = True
            plt.plot(xs, ys, marker=marker, linewidth=2, markersize=4, label=label)

        if not has_data:
            plt.close()
            return

        plt.xlabel('Inference denoising / integration steps')
        plt.ylabel(ylabel)
        plt.title('PushT Epoch 600: Action Smoothness vs Inference Steps')
        plt.xticks(steps)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f'{filename}.png')
        plt.savefig(output_dir / f'{filename}.pdf')
        plt.close()

    plot_metric(
        'mean_action_diff_mse',
        'Raw MSE of adjacent action differences (pixel^2)',
        'action_smoothness_by_steps')
    plot_metric(
        'mean_action_diff_rmse_px',
        'RMSE of adjacent action differences (pixels)',
        'action_smoothness_rmse_by_steps')
    plot_metric(
        'mean_action_diff_mse_norm',
        'Normalized MSE of adjacent action differences',
        'action_smoothness_norm_by_steps')


@click.command()
@click.option(
    '--ddpm-checkpoint',
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    help='Epoch 600 DDPM checkpoint.')
@click.option(
    '--fm-checkpoint',
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    help='Epoch 600 Flow Matching checkpoint.')
@click.option(
    '--steps',
    default=DEFAULT_STEPS,
    show_default=True,
    help='Comma-separated action-generation denoising/integration steps.')
@click.option(
    '--output-dir',
    default='data/eval_action_smoothness_epoch600',
    show_default=True,
    help='Directory for rollout logs and summary files.')
@click.option('--device', default='cuda:0', show_default=True)
@click.option(
    '--disable-videos/--enable-videos',
    default=True,
    show_default=True,
    help='Disable rollout videos. Smoothness only needs action logging.')
@click.option(
    '--n-envs',
    default=None,
    type=int,
    help='Override number of parallel envs. Default uses task config.')
@click.option(
    '--action-scale',
    default=DEFAULT_ACTION_SCALE,
    show_default=True,
    help='Pixel scale used to normalize PushT actions.')
@click.option(
    '--overwrite/--skip-existing',
    default=False,
    show_default=True,
    help='Re-run existing rollout directories instead of loading smoothness_log.json.')
def main(ddpm_checkpoint, fm_checkpoint, steps, output_dir, device,
        disable_videos, n_envs, action_scale, overwrite):
    steps = parse_steps(steps)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        ('ddpm', ddpm_checkpoint),
        ('flow_matching', fm_checkpoint),
    ]
    for method, checkpoint in experiments:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{method} checkpoint not found: {checkpoint}")

    rows = list()
    for method, checkpoint in experiments:
        for inference_steps in steps:
            run_dir = output_dir / method / f"steps_{inference_steps:03d}"
            log_path = run_dir / 'smoothness_log.json'
            print(
                f"[eval] method={method} steps={inference_steps} "
                f"checkpoint={checkpoint}")

            if log_path.is_file() and not overwrite:
                print(f"[skip] loading existing {log_path}")
                with open(log_path, 'r') as f:
                    log = json.load(f)
            else:
                log = evaluate_one(
                    checkpoint=checkpoint,
                    method=method,
                    inference_steps=inference_steps,
                    output_dir=run_dir,
                    device=device,
                    disable_videos=disable_videos,
                    n_envs=n_envs,
                    action_scale=action_scale)

            train_score = log.get('train/mean_score')
            test_score = log.get('test/mean_score')
            mean_score = None
            if train_score is not None and test_score is not None:
                mean_score = (float(train_score) + float(test_score)) / 2.0

            row = {
                'method': method,
                'num_inference_steps': inference_steps,
            }
            for metric in SMOOTHNESS_METRICS:
                row[f'train_{metric}'] = get_metric_with_fallback(
                    log, 'train/', metric, action_scale)
                row[f'test_{metric}'] = get_metric_with_fallback(
                    log, 'test/', metric, action_scale)
                row[f'mean_{metric}'] = get_global_metric_with_fallback(
                    log, metric, action_scale)
            row.update({
                'train_mean_score': train_score,
                'test_mean_score': test_score,
                'mean_score': mean_score,
                'checkpoint': str(checkpoint),
                'output_dir': str(run_dir),
            })
            rows.append(row)
            print(
                f"[result] method={method} steps={inference_steps} "
                f"mse={row['mean_action_diff_mse']} "
                f"rmse_px={row['mean_action_diff_rmse_px']} "
                f"score={row['mean_score']}")

            with open(output_dir / 'smoothness_summary.json', 'w') as f:
                json.dump(rows, f, indent=2, sort_keys=True)

            with open(output_dir / 'smoothness_summary.csv', 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(rows)

            write_plot(rows, output_dir)

    print(f"[done] wrote {output_dir / 'smoothness_summary.csv'}")


if __name__ == '__main__':
    main()
