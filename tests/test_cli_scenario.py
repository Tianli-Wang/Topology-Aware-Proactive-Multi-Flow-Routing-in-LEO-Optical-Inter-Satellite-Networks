"""验证场景移除后，命令行和检查点不会悄悄切换物理场景。"""

from types import SimpleNamespace

import pytest

from leo_routing.cli import _make_environment, main


def test_removed_scenario_is_rejected():
    """旧配置不能被误认为当前小星座场景。"""
    with pytest.raises(ValueError, match='仅支持 small_constellation'):
        _make_environment(7, {'scenario': {'kind': 'demo'}})


def test_missing_checkpoint_scenario_requires_explicit_choice(monkeypatch, capsys):
    """缺少场景元数据时应明确失败，而不是静默选取新的星座。"""
    pytest.importorskip('torch')
    from leo_routing.learning import trainer

    # 模拟历史检查点；测试仅关注场景判断，不需要加载真实模型文件。
    monkeypatch.setattr(trainer, 'load_policy', lambda _: SimpleNamespace(
        environment_config={}, scenario_config=None))
    with pytest.raises(SystemExit) as failure:
        main(['evaluate', '--checkpoint', 'old.pt', '--steps', '1'])
    assert failure.value.code == 2
    assert '检查点缺少场景信息' in capsys.readouterr().err
