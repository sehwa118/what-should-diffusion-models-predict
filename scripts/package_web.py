"""Package the completed uniform evaluations, without loading models or evaluating again.

Float64 little-endian trajectory files preserve every exported coordinate exactly.
Small endpoint JSONs load first; the 101-frame files load only on playback.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'web/public/data'
ROOTS = [ROOT / 'artifacts/experiments-uniform-20261127/final-evaluation',
         *[ROOT / f'artifacts/experiments-uniform-seeds-20261127/seed{s}/final-evaluation' for s in (1, 2)]]

def write(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    entries, records, sources = [], [], []
    for seed, root in enumerate(ROOTS):
        paths = sorted(p for p in (root / 'web').glob('*.json') if p.name != 'manifest.json')
        assert len(paths) == 15, (root, len(paths))
        groups = {}
        for path in paths:
            source = json.loads(path.read_text())
            d = source
            assert d['seed'] == seed and d['run_id'].startswith('uniform-')
            assert d['metadata']['steps'] == 800 and d['metadata']['nfe'] == 1600
            assert d['metadata']['sample_count'] == 10000 and d['metadata']['checkpoint_step'] == 50000
            assert len(d['times']) == len(d['frames']) == 101
            assert all(len(f) == 1000 for f in d['frames'])
            key = (d['D'], d['width'])
            paired = (d['frames'][0], d['reference'], d['times'], d['metadata']['initial_conditions_seed'], d['metadata']['protocol_sha256'])
            if key in groups:
                assert groups[key] == paired, (key, 'unpaired streams')
            groups[key] = paired
            binary_name = d['run_id'] + '.bin'
            binary_path = OUTPUT / binary_name
            with binary_path.open('wb') as f:
                for frame in d['frames']:
                    f.write(struct.pack('<' + 'd' * 2000, *[float(c) if c is not None else math.nan for p in frame for c in p]))
            trajectory = {'url': binary_name, 'format': 'float64-le-xy', 'sample_count': 1000,
                          'times': d['times'], 'off_subspace_rms': d['off_subspace_rms'],
                          'sha256': hashlib.sha256(binary_path.read_bytes()).hexdigest()}
            endpoint = {**d, 'times': [d['times'][0], d['times'][-1]],
                        'frames': [d['frames'][0], d['frames'][-1]],
                        'off_subspace_rms': [d['off_subspace_rms'][0], d['off_subspace_rms'][-1]],
                        'trajectory': trajectory, 'metadata': {**d['metadata'], 'delivery': 'Endpoints first; exact Float64 stored frames on demand.'}}
            for key in ('frame_finite_sample_count', 'frame_nonfinite_fraction'):
                endpoint['metadata'][key] = [d['metadata'][key][0], d['metadata'][key][-1]]
            write(OUTPUT / path.name, endpoint)
            entry = {k: d[k] for k in ('run_id', 'D', 'width', 'target', 'seed')}
            entries.append({**entry, 'url': path.name})
            records.append({**entry, 'metrics': d['metrics'], 'checkpoint_sha256': d['metadata']['checkpoint_sha256'],
                            'protocol_sha256': d['metadata']['protocol_sha256']})
            sources.append({'run_id': d['run_id'], 'source': str(path.relative_to(ROOT)),
                            'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'endpoint_sha256': hashlib.sha256((OUTPUT / path.name).read_bytes()).hexdigest(),
                            'trajectory_sha256': trajectory['sha256']})
    expected = {(s, D, w, t) for s in (0,1,2) for D,w in [(2,256),(8,256),(16,256),(512,256),(512,1024)] for t in ('x','epsilon','v')}
    assert {(r['seed'],r['D'],r['width'],r['target']) for r in records} == expected
    summary = json.loads((ROOT / 'artifacts/experiments-uniform-seeds-20261127/seed-summary.json').read_text())
    # Independent check of the delivered aggregate, including failures.
    import statistics
    for row in summary:
        matches = [r for r in records if (r['D'],r['width'],r['target']) == (row['D'],row['width'],row['target'])]
        for metric, stats in row.items():
            if not isinstance(stats, dict) or 'mean' not in stats:
                continue
            values = [r['metrics'][metric] for r in matches]
            for label, value in [('mean',statistics.mean(values)),('sd',statistics.stdev(values)),('min',min(values)),('max',max(values))]:
                assert math.isclose(value, stats[label], rel_tol=1e-10, abs_tol=1e-12), (row, metric)
    write(OUTPUT / 'manifest.json', {'schema_version': 1, 'runs': entries})
    write(OUTPUT / 'catalog.json', {'schema_version': 1, 'runs': records, 'summary': summary})
    write(OUTPUT / 'provenance.json', {'schema_version': 1, 'recipe': 'Uniform[.001,.999]', 'sources': sources})
    for name in ('uniform-seed-results.csv', 'uniform-seed-summary.csv'):
        shutil.copyfile(ROOT / 'reports' / name, OUTPUT / name)
    print(f'Packaged {len(entries)} evaluations; {sum(p.stat().st_size for p in OUTPUT.iterdir()) / 1024**2:.1f} MiB. No model inference performed.')

if __name__ == '__main__':
    main()
