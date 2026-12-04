# 仿真配置

| 路径 | 用途 |
| --- | --- |
| `webui/medium.json` | Web UI 新建实验的默认模板。基于之前的 `v12_phase3_mega_medium_tuned.json`，保留调优参数，设备设为 CPU。 |
| `v12_phase3_mega_light.json`、`v12_phase3_mega_medium.json`、`v12_phase3_mega_heavy.json` | Phase 3 命令行批量实验的轻、中、重三档正式配置，由 `scripts/run_phase3_server.sh` 等脚本使用。 |
| `v12_phase3_local_smoke.json`、`v12_gate2_two_flow.json`、`v12_rl_small.json` | 本地 Phase 3 冒烟、Gate 2 双流验收、72 星对照。 |
| `constellation_small.json` | `build-constellation` 的默认轨道参数。 |
| `ground_stations_global.csv`、`traffic_pairs_hot36.csv` | 1,584 星场景的 24 个地面站和 36 组 OD。 |
| `ground_stations.csv`、`traffic_pairs.csv`、`traffic_pairs.provenance.json` | 小星座场景的地面站、10 组 OD 及来源。 |

在 Web UI 的 **New Experiment** 里，可直接编辑 medium 模板的 `scenario.traffic_scale`、`training.updates` 等字段。使用步骤见 [Web UI 文档](../webui/README.md#启动-medium-流量实验)。
