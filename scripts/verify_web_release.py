"""Audit the public release against its frozen evaluation exports; no inference."""
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / 'web/public/data'

def main():
    provenance = json.loads((PUBLIC / 'provenance.json').read_text())
    coordinates = 0
    for source in provenance['sources']:
        path = ROOT / source['source']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source['source_sha256']
        original = json.loads(path.read_text())
        endpoint = json.loads((PUBLIC / (source['run_id'] + '.json')).read_text())
        assert hashlib.sha256((PUBLIC / (source['run_id'] + '.json')).read_bytes()).hexdigest() == source['endpoint_sha256']
        assert endpoint['metrics'] == original['metrics']
        assert endpoint['metadata']['checkpoint_sha256'] == original['metadata']['checkpoint_sha256']
        assert endpoint['metadata']['protocol_sha256'] == original['metadata']['protocol_sha256']
        assert endpoint['frames'] == [original['frames'][0], original['frames'][-1]]
        assert endpoint['reference'] == original['reference']
        assert endpoint['trajectory']['times'] == original['times']
        assert endpoint['trajectory']['off_subspace_rms'] == original['off_subspace_rms']
        binary = (PUBLIC / endpoint['trajectory']['url']).read_bytes()
        assert hashlib.sha256(binary).hexdigest() == source['trajectory_sha256']
        expected = [c for frame in original['frames'] for point in frame for c in point]
        decoded = [v[0] for v in struct.iter_unpack('<d', binary)]
        assert len(expected) == len(decoded)
        assert all((a is None and math.isnan(b)) or a == b for a, b in zip(expected, decoded)), source['run_id']
        coordinates += len(decoded)
    result = {'status': 'passed', 'models': len(provenance['sources']), 'exact_coordinate_values': coordinates,
              'checks': ['source hashes', 'endpoint hashes', 'trajectory hashes', 'all Float64 coordinates',
                         'all saved times', 'all residual series', 'all scalar metrics', 'reference order', 'checkpoint/protocol provenance']}
    destination = ROOT / 'artifacts/web-verification'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'source-audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
