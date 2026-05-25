"""Plot DDPM and Flow Matching training loss curves from logs.json.txt."""

import csv
import json
import pathlib

import click

def read_loss(log_path, max_step):
    points = list()
    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if 'global_step' not in record or 'train_loss' not in record:
                continue
            step = int(record['global_step'])
            if step > max_step:
                continue
            points.append((step, float(record['train_loss'])))
    points.sort(key=lambda x: x[0])
    return points


def rolling_mean(points, window):
    if window <= 1:
        return points

    smoothed = list()
    queue = list()
    total = 0.0
    for step, value in points:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.pop(0)
        smoothed.append((step, total / len(queue)))
    return smoothed


def write_csv(ddpm_points, fm_points, output_path):
    by_step = dict()
    for step, value in ddpm_points:
        by_step.setdefault(step, {})['ddpm_train_loss'] = value
    for step, value in fm_points:
        by_step.setdefault(step, {})['flow_matching_train_loss'] = value

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['global_step', 'ddpm_train_loss', 'flow_matching_train_loss'])
        writer.writeheader()
        for step in sorted(by_step):
            row = by_step[step]
            writer.writerow({
                'global_step': step,
                'ddpm_train_loss': row.get('ddpm_train_loss'),
                'flow_matching_train_loss': row.get('flow_matching_train_loss'),
            })


def plot_loss(ddpm_points, fm_points, output_prefix, smooth_window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ddpm_smooth = rolling_mean(ddpm_points, smooth_window)
    fm_smooth = rolling_mean(fm_points, smooth_window)

    plt.figure(figsize=(8.0, 4.8), dpi=180)
    for points, smooth, color, label in [
            (ddpm_points, ddpm_smooth, '#2563eb', 'Diffusion Policy (DDPM)'),
            (fm_points, fm_smooth, '#dc2626', 'Flow Matching')]:
        xs = [x for x, _ in points]
        ys = [y for _, y in points]
        sx = [x for x, _ in smooth]
        sy = [y for _, y in smooth]
        plt.plot(xs, ys, color=color, alpha=0.16, linewidth=0.7)
        plt.plot(sx, sy, color=color, linewidth=2.2,
                 label=f'{label}, rolling mean ({smooth_window})')

    plt.xlabel('Global step')
    plt.ylabel('Training loss')
    plt.title('PushT Image Transformer: Training Loss, First 10000 Steps')
    plt.grid(True, alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_prefix.with_suffix('.png'))
    plt.savefig(output_prefix.with_suffix('.pdf'))
    plt.close()


@click.command()
@click.option(
    '--ddpm-log',
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    help='DDPM logs.json.txt file.')
@click.option(
    '--fm-log',
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=pathlib.Path),
    help='Flow Matching logs.json.txt file.')
@click.option('--max-step', default=10000, show_default=True, type=int)
@click.option('--smooth-window', default=100, show_default=True, type=int)
@click.option(
    '--output-dir',
    default='data/loss_curves_epoch600',
    show_default=True)
def main(ddpm_log, fm_log, max_step, smooth_window, output_dir):
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ddpm_points = read_loss(ddpm_log, max_step=max_step)
    fm_points = read_loss(fm_log, max_step=max_step)

    if len(ddpm_points) == 0:
        raise RuntimeError(f'no DDPM train_loss points found in {ddpm_log}')
    if len(fm_points) == 0:
        raise RuntimeError(f'no Flow Matching train_loss points found in {fm_log}')

    write_csv(
        ddpm_points=ddpm_points,
        fm_points=fm_points,
        output_path=output_dir / 'loss_first_10000_steps.csv')
    plot_loss(
        ddpm_points=ddpm_points,
        fm_points=fm_points,
        output_prefix=output_dir / 'loss_first_10000_steps',
        smooth_window=smooth_window)

    print(f'[done] DDPM points: {len(ddpm_points)}')
    print(f'[done] Flow Matching points: {len(fm_points)}')
    print(f'[done] wrote {output_dir / "loss_first_10000_steps.png"}')


if __name__ == '__main__':
    main()
