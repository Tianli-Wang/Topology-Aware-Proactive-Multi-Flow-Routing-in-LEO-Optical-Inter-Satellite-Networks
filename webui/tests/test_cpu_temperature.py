"""CPU 温度采样与资源接口字段测试。"""

from types import SimpleNamespace

from fastapi.testclient import TestClient


def test_psutil_temperature_and_core_order(monkeypatch):
    from webui.backend import sensors

    monkeypatch.setattr(sensors.os, "name", "posix")
    monkeypatch.setattr(sensors, "_ipmi_temperature", lambda: None)
    monkeypatch.setattr(
        sensors.psutil,
        "sensors_temperatures",
        lambda: {
            "coretemp": [
                SimpleNamespace(label="Core 1", current=53.0),
                SimpleNamespace(label="Package id 0", current=52.0),
                SimpleNamespace(label="Core 0", current=51.0),
            ],
            "nvme": [SimpleNamespace(label="Temperature", current=70.0)],
        },
        raising=False,
    )
    result = sensors.cpu_temperature()
    assert result == {
        "available": True,
        "package": 52.0,
        "cores": [51.0, 53.0],
        "packages": [],
        "source": "psutil",
    }


def test_unavailable_when_no_sensor(monkeypatch):
    from webui.backend import sensors

    monkeypatch.setattr(sensors.os, "name", "posix")
    monkeypatch.setattr(sensors, "_ipmi_temperature", lambda: None)
    monkeypatch.setattr(sensors.psutil, "sensors_temperatures", lambda: {}, raising=False)
    assert sensors.cpu_temperature() == {
        "available": False,
        "package": None,
        "cores": [],
        "packages": [],
        "source": "unavailable",
    }


def test_ipmi_cpu_sensors(monkeypatch):
    from webui.backend import sensors

    monkeypatch.setattr(sensors.os, "name", "posix")
    monkeypatch.setattr(sensors, "_ipmi_cache", {"at": 0.0, "value": None, "ready": False})
    monkeypatch.setattr(
        sensors,
        "_run_ipmi",
        lambda: "\n".join(
            [
                "CPU1 Temperature | 01h | ok  |  3.0 | 71 degrees C",
                "CPU2 Temperature | 02h | ok  |  3.0 | 74 degrees C",
                "TR2 Temperature  | 06h | ok  | 49.0 | 29 degrees C",
                "CPU1_DIMMA1_Temp | 0Ah | ns  |  8.0 | No Reading",
            ]
        ),
    )
    result = sensors.cpu_temperature()
    assert result["source"] == "IPMI"
    assert result["package"] == 74.0
    assert result["cores"] == []
    assert result["packages"] == [
        {"label": "CPU1 Temperature", "value": 71.0},
        {"label": "CPU2 Temperature", "value": 74.0},
    ]


def test_windows_acpi_fallback_and_cache(monkeypatch):
    from webui.backend import sensors

    monkeypatch.setattr(sensors.os, "name", "nt")
    monkeypatch.setattr(sensors, "_cache", {"at": 0.0, "value": None})
    monkeypatch.setattr(sensors, "_ipmi_temperature", lambda: None)
    monkeypatch.setattr(sensors, "_from_librehardwaremonitor", lambda: None)
    calls = []

    def fake_powershell(command):
        calls.append(command)
        return [{"Name": "ACPI\\ThermalZone\\TZ00_0", "Value": 45.0}]

    monkeypatch.setattr(sensors, "_run_powershell", fake_powershell)
    result = sensors.cpu_temperature()
    assert result["package"] == 45.0
    assert result["source"] == "ACPI 热区"
    assert sensors.cpu_temperature()["package"] == 45.0
    assert len(calls) == 1  # 短缓存内不重复拉起 PowerShell


def test_resources_exposes_cpu_temperature(tmp_path, monkeypatch):
    from webui.backend import main, store

    monkeypatch.setenv("RL_STUDIO_DATA", str(tmp_path))
    monkeypatch.setattr(main, "DATA", tmp_path)
    monkeypatch.setattr(store, "DATA", tmp_path)
    monkeypatch.setattr(
        main,
        "cpu_temperature",
        lambda: {
            "available": True,
            "package": 42.0,
            "cores": [41.0, 42.0],
            "packages": [],
            "source": "psutil",
        },
    )
    with TestClient(main.app, base_url="http://localhost") as client:
        body = client.get("/api/system/resources").json()
    assert body["cpu_temp"]["package"] == 42.0
    assert body["cpu_temp"]["cores"] == [41.0, 42.0]
