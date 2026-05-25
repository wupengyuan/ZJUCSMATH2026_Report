"""
Evaluate checkpoint rollout scores at multiple action-generation inference steps.

Example:
python eval_inference_steps.py \
  --ddpm-checkpoint <DDPM_CKPT> \
  --fm-checkpoint <FLOW_MATCHING_CKPT> \
  --output-dir data/eval_inference_steps \
  --device cuda:0
"""

import copy
import csv
import json
import os
import pathlib
import sys

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import click
import dill
import hydra
import torch
import wandb
from omegaconf import OmegaConf

from diffusion_policy.workspace.base_workspace import BaseWorkspace


DEFAULT_STEPS = "100,90,80,70,60,50,40,30,20,10,5,1"


def parse_steps(value):
    steps = [int(x.strip()) for x in value.split(',') if x.strip()]
    if len(steps) == 0:
        raise click.BadParameter("must contain at least one positive integer")
    if any(x <= 0 for x in steps):
        raise click.BadParameter("all inference steps must be positive")
    return steps


def jsonable_runner_log(runner_log):
    result = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            result[key] = value._path
        else:
            result[key] = value
    return result


def prepare_cfg_for_eval(cfg, output_dir, disable_videos, n_envs):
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


def evaluate_one(checkpoint, method, inference_steps, output_dir, device,
        disable_videos=True, n_envs=None):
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
        output_dir=str(output_dir),
        disable_videos=disable_videos,
        n_envs=n_envs)

    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=str(output_dir))

    try:
        with torch.no_grad():
            runner_log = env_runner.run(policy)
    finally:
        if hasattr(env_runner, 'env'):
            env_runner.env.close()

    log = jsonable_runner_log(runner_log)
    log['method'] = method
    log['checkpoint'] = str(checkpoint)
    log['num_inference_steps'] = inference_steps
    log['use_flow_matching'] = bool(getattr(policy, 'use_flow_matching', False))

    with open(output_dir / 'eval_log.json', 'w') as f:
        json.dump(log, f, indent=2, sort_keys=True)

    return log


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
    default='data/eval_inference_steps_epoch600',
    show_default=True,
    help='Directory for all rollout logs and summary files.')
@click.option('--device', default='cuda:0', show_default=True)
@click.option(
    '--disable-videos/--enable-videos',
    default=True,
    show_default=True,
    help='Disable rollout videos for faster score-only evaluation.')
@click.option(
    '--n-envs',
    default=None,
    type=int,
    help='Override number of parallel envs. Default uses task config.')
@click.option(
    '--overwrite/--skip-existing',
    default=False,
    show_default=True,
    help='Re-run existing rollout directories instead of loading eval_log.json.')
def main(ddpm_checkpoint, fm_checkpoint, steps, output_dir, device,
        disable_videos, n_envs, overwrite):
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
            print(
                f"[eval] method={method} steps={inference_steps} "
                f"checkpoint={checkpoint}")

            eval_log_path = run_dir / 'eval_log.json'
            if eval_log_path.is_file() and not overwrite:
                print(f"[skip] loading existing {eval_log_path}")
                with open(eval_log_path, 'r') as f:
                    log = json.load(f)
            else:
                log = evaluate_one(
                    checkpoint=checkpoint,
                    method=method,
                    inference_steps=inference_steps,
                    output_dir=run_dir,
                    device=device,
                    disable_videos=disable_videos,
                    n_envs=n_envs)

            row = {
                'method': method,
                'num_inference_steps': inference_steps,
                'train_mean_score': log.get('train/mean_score'),
                'test_mean_score': log.get('test/mean_score'),
                'use_flow_matching': log.get('use_flow_matching'),
                'checkpoint': str(checkpoint),
                'output_dir': str(run_dir),
            }
            rows.append(row)
            print(
                f"[result] method={method} steps={inference_steps} "
                f"train={row['train_mean_score']} test={row['test_mean_score']}")

            with open(output_dir / 'summary.json', 'w') as f:
                json.dump(rows, f, indent=2, sort_keys=True)

            with open(output_dir / 'summary.csv', 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(rows)

    print(f"[done] wrote {output_dir / 'summary.csv'}")


if __name__ == '__main__':
    main()
