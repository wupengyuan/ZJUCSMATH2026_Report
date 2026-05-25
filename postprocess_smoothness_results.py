"""
Post-process PushT action smoothness results without re-running rollouts.

The rollout script records raw adjacent-action MSE in PushT pixel coordinates:
    mean_t,d (a[t + 1, d] - a[t, d]) ** 2

This helper derives easier-to-read metrics from the existing CSV:
    - RMSE in pixels
    - normalized MSE after dividing actions by action_scale
and writes compact tables and plots.
"""

import csv
import math
import pathlib

import click


METHOD_LABELS = {
    'ddpm': 'Diffusion Policy',
    'flow_matching': 'Flow Matching',
}


def read_rows(path):
    with open(path, 'r', newline='') as f:
        return list(csv.DictReader(f))


def fvalue(row, key):
    value = row.get(key)
    if value is None or value == '':
        return float('nan')
    return float(value)


def derive_row(row, action_scale):
    out = dict(row)
    for split in ['train', 'test', 'mean']:
        mse_key = f'{split}_action_diff_mse'
        mse = fvalue(row, mse_key)
        out[f'{split}_action_diff_rmse_px'] = math.sqrt(mse)
        out[f'{split}_action_diff_mse_norm'] = mse / (action_scale ** 2)
    return out


def write_full_csv(rows, path):
    fieldnames = [
        'method',
        'num_inference_steps',
        'train_action_diff_mse',
        'test_action_diff_mse',
        'mean_action_diff_mse',
        'train_action_diff_rmse_px',
        'test_action_diff_rmse_px',
        'mean_action_diff_rmse_px',
        'train_action_diff_mse_norm',
        'test_action_diff_mse_norm',
        'mean_action_diff_mse_norm',
        'train_mean_score',
        'test_mean_score',
        'mean_score',
        'checkpoint',
        'output_dir',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def pivot_rows(rows):
    by_step = dict()
    for row in rows:
        step = int(row['num_inference_steps'])
        method = row['method']
        by_step.setdefault(step, {'step': step})
        prefix = 'ddpm' if method == 'ddpm' else 'flow_matching'
        by_step[step][f'{prefix}_mse'] = fvalue(row, 'mean_action_diff_mse')
        by_step[step][f'{prefix}_rmse_px'] = fvalue(row, 'mean_action_diff_rmse_px')
        by_step[step][f'{prefix}_norm_mse'] = fvalue(row, 'mean_action_diff_mse_norm')
        by_step[step][f'{prefix}_score'] = fvalue(row, 'mean_score')
    return [by_step[step] for step in sorted(by_step)]


def write_pivot_csv(rows, path):
    fieldnames = [
        'step',
        'ddpm_mse',
        'ddpm_rmse_px',
        'ddpm_norm_mse',
        'ddpm_score',
        'flow_matching_mse',
        'flow_matching_rmse_px',
        'flow_matching_norm_mse',
        'flow_matching_score',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, path):
    lines = [
        '| Step | DP RMSE(px) | FM RMSE(px) | DP Norm. MSE | FM Norm. MSE | DP Score | FM Score |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            '| {step} | {ddpm_rmse_px:.2f} | {flow_matching_rmse_px:.2f} | '
            '{ddpm_norm_mse:.6f} | {flow_matching_norm_mse:.6f} | '
            '{ddpm_score:.4f} | {flow_matching_score:.4f} |'.format(**row))
    path.write_text('\n'.join(lines) + '\n')


def write_latex(rows, path):
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{PushT action smoothness under different inference steps. RMSE is computed from adjacent action differences in pixel coordinates; normalized MSE divides the raw MSE by $512^2$. Lower smoothness values indicate smoother action sequences.}',
        r'\label{tab:inference_steps_smoothness}',
        r'\begin{tabular}{rcccc}',
        r'\hline',
        r'Inference Steps & DP RMSE(px) & FM RMSE(px) & DP Norm. MSE & FM Norm. MSE \\',
        r'\hline',
    ]
    for row in rows:
        lines.append(
            '{step} & {ddpm_rmse_px:.2f} & {flow_matching_rmse_px:.2f} & '
            '{ddpm_norm_mse:.6f} & {flow_matching_norm_mse:.6f} \\\\'.format(**row))
    lines.extend([
        r'\hline',
        r'\end{tabular}',
        r'\end{table}',
        '',
    ])
    path.write_text('\n'.join(lines))


def plot_metric(pivot, metric_suffix, ylabel, output_prefix):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] failed to import matplotlib, skipping plot: {e}")
        return

    steps = [int(row['step']) for row in pivot]
    plt.figure(figsize=(7.2, 4.6), dpi=180)
    for prefix, label, marker in [
            ('ddpm', METHOD_LABELS['ddpm'], 'o'),
            ('flow_matching', METHOD_LABELS['flow_matching'], 's')]:
        values = [float(row[f'{prefix}_{metric_suffix}']) for row in pivot]
        plt.plot(steps, values, marker=marker, linewidth=2.2, markersize=4.5,
                 label=label)
    plt.xlabel('Inference denoising / integration steps')
    plt.ylabel(ylabel)
    plt.xticks(steps)
    plt.grid(True, alpha=0.28)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_prefix.with_suffix('.png'))
    plt.savefig(output_prefix.with_suffix('.pdf'))
    plt.close()


@click.command()
@click.option(
    '--input-csv',
    default='data/eval_action_smoothness_epoch600/smoothness_summary.csv',
    show_default=True)
@click.option(
    '--output-dir',
    default='data/eval_action_smoothness_epoch600',
    show_default=True)
@click.option(
    '--action-scale',
    default=512.0,
    show_default=True,
    help='Pixel scale used to normalize PushT actions.')
def main(input_csv, output_dir, action_scale):
    input_csv = pathlib.Path(input_csv)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [derive_row(row, action_scale) for row in read_rows(input_csv)]
    pivot = pivot_rows(rows)

    write_full_csv(rows, output_dir / 'smoothness_summary_corrected.csv')
    write_pivot_csv(pivot, output_dir / 'smoothness_by_steps_corrected.csv')
    write_markdown(pivot, output_dir / 'smoothness_by_steps_corrected.md')
    write_latex(pivot, output_dir / 'smoothness_by_steps_corrected.tex')

    plot_metric(
        pivot,
        metric_suffix='rmse_px',
        ylabel='Adjacent action difference RMSE (pixels)',
        output_prefix=output_dir / 'smoothness_rmse_by_steps')
    plot_metric(
        pivot,
        metric_suffix='norm_mse',
        ylabel='Adjacent action difference normalized MSE',
        output_prefix=output_dir / 'smoothness_norm_mse_by_steps')

    print(f"[done] wrote corrected smoothness files to {output_dir}")


if __name__ == '__main__':
    main()
