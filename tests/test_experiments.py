"""比较器的输入配对、空样本统计、成本分解及防覆盖验证。"""

import csv
from copy import deepcopy
import json

import pytest

from leo_routing.experiment.experiments import _aggregate, run_comparison


def small_config():
    """缩小星座并提高到达率，快速验证真实星座场景的比较流程。"""
    return {
        'scenario': {
            'kind': 'small_constellation',
            'constellation': {'planes': 1, 'satellites_per_plane': 3, 'phase_factor': 0},
            'stations': [
                {'station_name': 'A', 'latitude_deg': 0, 'longitude_deg': 0, 'altitude_km': 0},
                {'station_name': 'B', 'latitude_deg': 0, 'longitude_deg': 10, 'altitude_km': 0},
            ],
            'pairs': [{'pair_name': 'A-B', 'source_station': 'A', 'destination_station': 'B',
                       'arrival_rate_per_second': 0.24}],
        },
        'environment': {'pat_duration': 1.},
    }


def test_pairing_and_artifacts_are_complete(tmp_path):
    result = run_comparison(small_config(), ['shortest', 'persistent_shortest'], [7, 11], 20, tmp_path)
    assert result['status'] == 'complete'
    assert result['run_count'] == 4
    assert result['paired_arrivals_verified']
    for seed in (7, 11):
        paired = [row for row in result['runs'] if row['seed'] == seed]
        assert len({row['actual_arrivals_sha256'] for row in paired}) == 1
        assert len({row['arrivals'] for row in paired}) == 1
    run_dir = tmp_path / 'shortest' / 'seed_7'
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    assert config['scenario']['kind'] == 'small_constellation'
    assert config['environment']['pat_duration'] == 1
    assert sum(summary['mean_cost_components'].values()) == pytest.approx(summary['mean_cost'])
    assert len((run_dir / 'steps.jsonl').read_text(encoding='utf-8').splitlines()) == 20
    with (tmp_path / 'runs.csv').open(encoding='utf-8-sig') as stream:
        assert len(list(csv.DictReader(stream))) == 4
    assert (tmp_path / 'aggregate.csv').exists()


def test_aggregate_preserves_missing_measurements_and_sample_std():
    rows = [{'policy': 'a', 'mean_cost': 1., 'mean_completion_seconds': None},
            {'policy': 'a', 'mean_cost': 3., 'mean_completion_seconds': 4.},
            {'policy': 'b', 'mean_cost': 2., 'mean_completion_seconds': None}]
    aggregate = {(row['policy'], row['metric']): row for row in _aggregate(rows)}
    assert aggregate['a', 'mean_cost']['mean'] == 2
    assert aggregate['a', 'mean_cost']['sample_std'] == pytest.approx(2 ** .5)
    assert aggregate['a', 'mean_completion_seconds']['n'] == 1
    assert aggregate['a', 'mean_completion_seconds']['mean'] == 4
    assert aggregate['a', 'mean_completion_seconds']['sample_std'] is None
    assert aggregate['b', 'mean_completion_seconds']['mean'] is None
    assert aggregate['b', 'mean_completion_seconds']['n'] == 0


def test_invalid_arguments_fail_before_creating_outputs(tmp_path):
    for policies, seeds, steps in [(['unknown_policy'], [7], 2),
                                    (['shortest'], [7], 0),
                                    (['shortest'], [7, 7], 2),
                                    (['shortest', 'shortest'], [7], 2)]:
        target = tmp_path / 'not_created'
        with pytest.raises((ValueError, TypeError)):
            run_comparison(small_config(), policies, seeds, steps, target)
        assert not target.exists()


def test_existing_results_are_not_overwritten(tmp_path):
    existing = tmp_path / 'keep.txt'
    existing.write_text('preserve', encoding='utf-8')
    with pytest.raises(FileExistsError):
        run_comparison(small_config(), ['shortest'], [7], 2, tmp_path)
    assert existing.read_text(encoding='utf-8') == 'preserve'


def test_cost_weights_are_applied_consistently(tmp_path):
    original = small_config()
    weighted = deepcopy(original)
    weighted['environment']['weights'] = {'waiting': 7.}
    first = run_comparison(original, ['persistent_shortest'], [7], 10, tmp_path / 'normal')
    second = run_comparison(weighted, ['persistent_shortest'], [7], 10, tmp_path / 'weighted')
    a, b = first['runs'][0], second['runs'][0]
    assert a['actual_arrivals_sha256'] == b['actual_arrivals_sha256']
    assert b['mean_cost_waiting'] == pytest.approx(7 * a['mean_cost_waiting'])
    assert b['mean_cost'] > a['mean_cost']
