"""Plot saved uniform-cohort test samples in the original fixed-axis layout.

Run from the repository root with:
    .venv/bin/python reports/reproduction/plot_additional_seed_samples.py 1

Reads completed evaluation exports only; no training or sampling is performed.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


SEED = int(__import__('sys').argv[1])
assert SEED in (1, 2)
ROOT = Path(f'artifacts/experiments-uniform-seeds-20261127/seed{SEED}')
EVALUATION = ROOT / 'final-evaluation'
REPORTS = Path('reports')
SETTINGS = [(2, 256), (8, 256), (16, 256), (512, 256), (512, 1024)]
TARGETS = ['x', 'epsilon', 'v']
COLORS = {'x': '#2060c8', 'epsilon': '#d47b11', 'v': '#15836d'}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol_path = EVALUATION / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert protocol['sample_count'] == 10000 and protocol['web_samples'] == 1000
    assert protocol['steps'] == 800 and protocol['nfe'] == 1600
    assert protocol['delta'] == .001 and protocol['seed'] == SEED
    sources = []
    fig, axes = plt.subplots(5, 4, figsize=(14, 17))
    for row, (dimension, width) in enumerate(SETTINGS):
        reference = None
        initial = None
        for column, target in enumerate(TARGETS):
            phase = 'capacity' if width == 1024 else 'main'
            name = f'uniform-{phase}-D{dimension}-w{width}-{target}-s{SEED}'
            result_path = EVALUATION / 'results' / f'{name}.evaluation.json'
            web_path = EVALUATION / 'web' / f'{name}.json'
            result = json.loads(result_path.read_text())
            web = json.loads(web_path.read_text())
            metrics = result['metrics']
            provenance = result['provenance']
            assert provenance['config']['time']['distribution'] == 'uniform'
            assert provenance['checkpoint_step'] == 50000
            assert provenance['protocol_sha256'] == sha256(protocol_path)
            assert provenance['checkpoint_sha256'] == sha256(ROOT / name / 'last.pt')
            assert metrics['sample_count'] == 10000
            assert result['run_id'] == web['run_id'] == name
            assert web['D'] == dimension and web['width'] == width and web['target'] == target
            assert len(web['frames'][-1]) == len(web['reference']) == 1000
            assert np.isclose(web['times'][-1], 1 - protocol['delta'])
            for key in ('sliced_wasserstein_2d', 'off_subspace_rms', 'diverged_fraction'):
                assert metrics[key] == web['metrics'][key]
            if reference is None:
                reference, initial = web['reference'], web['frames'][0]
            else:
                assert reference == web['reference'] and initial == web['frames'][0]

            # These coordinates are the saved 2D display of raw full-D endpoints.
            # Keep their original order; do not select by quality or move outliers.
            points = np.asarray(web['frames'][-1], dtype=float)
            ax = axes[row, column]
            ax.scatter(points[:, 0], points[:, 1], s=3, alpha=.55,
                       c=COLORS[target], rasterized=True)
            ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect='equal',
                   title=f'D={dimension}, width={width}: {target}')
            ax.text(.03, .97,
                    f"SWD={metrics['sliced_wasserstein_2d']:.3g}\n"
                    f"Perp RMS={metrics['off_subspace_rms']:.3g}\n"
                    f"Diverged={metrics['diverged_fraction']:.2%}",
                    transform=ax.transAxes, va='top', fontsize=9,
                    bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
            sources.append({'run_id': name, 'result_sha256': sha256(result_path),
                            'web_sha256': sha256(web_path),
                            'checkpoint_sha256': provenance['checkpoint_sha256']})
        ax = axes[row, 3]
        ref = np.asarray(reference, dtype=float)
        ax.scatter(ref[:, 0], ref[:, 1], s=3, alpha=.55,
                   c='#40566c', rasterized=True)
        ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect='equal', title='Clean reference, t=1')

    fig.suptitle(
        'Uniform training: t ~ U[0.001, 0.999]\n'
        'Final test: 10,000 samples/model; first 1,000 shown, fixed axes\n'
        f'Full-D Heun: 800 steps / 1,600 NFE, delta=0.001, seed={SEED}', fontsize=13)
    fig.text(.5, .009,
             '2D projections of raw full-D samples; metrics use all 10,000. '
             'Points outside the fixed axes are not visible.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .02, 1, .945))
    REPORTS.mkdir(exist_ok=True)
    prefix = REPORTS / f'uniform-seed{SEED}-evaluation-scatter'
    fig.savefig(prefix.with_suffix('.png'), dpi=150)
    fig.savefig(prefix.with_suffix('.pdf'))
    plt.close(fig)
    prefix.with_suffix('.provenance.json').write_text(json.dumps({
        'protocol_sha256': sha256(protocol_path),
        'script_sha256': sha256(Path(__file__)),
        'display_samples_per_model': 1000, 'metric_samples_per_model': 10000,
        'axis_limits': [-4, 4], 'sources': sources,
    }, indent=2) + '\n')
    print(f'Validated all {len(sources)} final checkpoints and evaluation exports.')
    print(prefix.with_suffix('.png'))
    print(prefix.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
