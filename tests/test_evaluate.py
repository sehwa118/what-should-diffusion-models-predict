import json
import math

import pytest
import torch

from src.data import Spiral, embedding
from src.evaluate import distribution_metrics, evaluate, sliced_wasserstein, binned_validation, seeded_generator
from scripts.export_web import json_safe, write_json


def test_identical_distribution_has_zero_sliced_distance():
    a = torch.tensor([[0., 1.], [2., 3.], [-1., 0.]])
    assert sliced_wasserstein(a, a.flip(0)) == 0
    assert sliced_wasserstein(a, a + 2) > 0


def test_off_subspace_failure_and_occupancy_reporting():
    P = torch.eye(4)[:, :2]
    curve = torch.tensor([[0., 0.], [1., 0.], [2., 0.]])
    reference = torch.tensor([[0., 0., 0., 0.], [2., 0., 0., 0.]])
    samples = reference.clone()
    samples[:, 2] = 3
    samples = torch.cat((samples, torch.full((1, 4), math.nan)))
    metrics = distribution_metrics(samples, reference, P, curve, occupancy_bins=3)
    assert metrics['off_subspace_rms'] == 3
    assert metrics['perpendicular_mse_per_coordinate'] == 4.5
    assert metrics['curve_distance_mean'] == 0
    assert metrics['occupancy_total_variation'] == 0
    assert metrics['nonfinite_fraction'] == pytest.approx(1/3)
    assert metrics['offscreen_fraction'] == pytest.approx(1/3)
    assert metrics['finite_sample_count'] == 2


def test_d2_perpendicular_coordinate_metric_is_not_applicable():
    a = torch.zeros(4, 2)
    metrics = distribution_metrics(a, a, torch.eye(2), a)
    assert metrics['off_subspace_rms'] == 0
    assert metrics['perpendicular_mse_per_coordinate'] is None


class ConstantModel(torch.nn.Module):
    def forward(self, z, t):
        return torch.ones_like(z) * .25


def tiny_config():
    return {'dimension': 8, 'width': 256, 'target': 'v', 'seed': 0,
            'kind': 'smoke', 'time': {'delta': .01}}


def test_export_matches_full_d_solution_and_preserves_order(tmp_path):
    config, model, spiral = tiny_config(), ConstantModel(), Spiral()
    P = embedding(8)
    rng = torch.Generator().manual_seed(51001)
    initial = torch.randn((7, 8), generator=rng)
    _, payload = evaluate(config, model, spiral, P, sample_count=7, web_samples=5,
                          batch_size=3, steps=4, curve_nodes=64)
    frames = torch.tensor(payload['frames'])
    times = torch.tensor(payload['times'])
    expected = torch.stack([(initial[:5] + (t - .01) * .25) @ P for t in times])
    torch.testing.assert_close(frames, expected)
    assert payload['metadata']['nfe'] == 8
    assert payload['metadata']['kind'] == 'smoke'
    assert len(payload['off_subspace_rms']) == 5
    path = tmp_path / 'condition.json'
    write_json(path, payload)
    loaded = json.loads(path.read_text())
    assert loaded['times'] == payload['times']
    assert loaded['frames'] == payload['frames']
    assert loaded['reference'] == payload['reference']
    assert model.training


def test_evaluation_batching_and_validation_leave_rng_untouched():
    c, model, spiral, P = tiny_config(), ConstantModel(), Spiral(), embedding(8)
    before = torch.random.get_rng_state()
    a_metrics, a = evaluate(c, model, spiral, P, sample_count=8, web_samples=8,
                            batch_size=3, steps=2, curve_nodes=32)
    _, b = evaluate(c, model, spiral, P, sample_count=8, web_samples=8,
                    batch_size=8, steps=2, curve_nodes=32)
    torch.testing.assert_close(torch.tensor(a['frames']), torch.tensor(b['frames']))
    assert a_metrics['off_subspace_rms'] == pytest.approx(b['metrics']['off_subspace_rms'])
    bins = binned_validation(c, model, spiral, P, count_per_bin=4, bins=3)
    assert len(bins) == 3
    assert bins[0]['t_left'] == pytest.approx(.01)
    assert bins[-1]['t_right'] == pytest.approx(.99)
    assert torch.equal(before, torch.random.get_rng_state())


def test_strict_json_replaces_nonfinite_numbers(tmp_path):
    path = tmp_path / 'failed.json'
    write_json(path, {'frames': [[[math.inf, math.nan]]], 'x': -math.inf})
    assert json.loads(path.read_text()) == {'frames': [[[None, None]]], 'x': None}
    assert 'NaN' not in path.read_text()


def test_finite_time_reference_retains_expected_orthogonal_noise():
    config, model, spiral, P = tiny_config(), ConstantModel(), Spiral(), embedding(8)
    metrics, _ = evaluate(config, model, spiral, P, sample_count=11, web_samples=0,
                          batch_size=4, steps=2, curve_nodes=32)
    ref = spiral.sample(11, seeded_generator(51000, 'cpu')) @ P.T
    noise = torch.randn(ref.shape, generator=seeded_generator(51002, 'cpu'))
    end_state = .99 * ref + .01 * noise
    residual = end_state - (end_state @ P) @ P.T
    expected = residual.square().sum(1).mean().sqrt().item()
    assert metrics['finite_time_reference_off_subspace_rms'] == pytest.approx(expected)
    assert expected > 0


def test_all_failed_samples_have_null_quality_metrics():
    P = torch.eye(4)[:, :2]
    failed = torch.full((3, 4), math.inf)
    ref = torch.zeros(3, 4)
    metrics = distribution_metrics(failed, ref, P, torch.zeros(3, 2))
    assert metrics['finite_sample_count'] == 0
    assert metrics['nonfinite_fraction'] == 1
    assert metrics['diverged_fraction'] == 1
    assert metrics['offscreen_fraction'] == 1
    assert metrics['sliced_wasserstein_2d'] is None
    assert metrics['off_subspace_rms'] is None


def test_export_manifest_provenance_and_repeated_write(tmp_path, monkeypatch):
    from scripts import export_web
    config, model, spiral, P = tiny_config(), ConstantModel(), Spiral(), embedding(8)
    config['phase'] = 'smoke'
    checkpoint = tmp_path / 'last.pt'
    torch.save({'step': 3, 'environment': {'torch': torch.__version__}}, checkpoint)
    monkeypatch.setattr(export_web, 'load_run', lambda path, device: (config, model, spiral, P))
    output = tmp_path / 'web'
    a = export_web.export_checkpoint(checkpoint, output, samples=8, web_samples=5, steps=2)
    b = export_web.export_checkpoint(checkpoint, output, samples=8, web_samples=5, steps=2)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(manifest['runs']) == 1
    assert manifest['runs'][0]['run_id'] == 'smoke-D8-w256-v-s0'
    stored = json.loads((output / manifest['runs'][0]['url']).read_text())
    assert stored['frames'] == a['frames'] == b['frames']
    assert stored['reference'] == a['reference'] == b['reference']
    assert stored['metadata']['checkpoint_sha256'] == export_web.checkpoint_hash(checkpoint)
    assert len(stored['metadata']['projection_sha256']) == 64
    assert stored['metadata']['checkpoint_step'] == 3
    assert stored['metadata']['environment']['torch'] == torch.__version__
    assert stored['metadata']['kind'] == 'smoke'
