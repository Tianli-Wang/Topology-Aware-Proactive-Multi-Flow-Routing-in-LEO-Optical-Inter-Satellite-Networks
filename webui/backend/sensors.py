"""CPU 温度采样。优先 IPMI BMC，其次 psutil / LibreHardwareMonitor WMI / ACPI 热区。"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time

import psutil

_CPU_CHIPS = re.compile(
    r"(coretemp|k10temp|zenpower|cpu|package|soc|thermal|acpitz)", re.I
)
_EXCLUDE_CHIPS = re.compile(r"(gpu|nvme|hdd|ssd|wifi|ethernet|battery|pch)", re.I)
_EXCLUDE_LABEL = re.compile(r"(gpu|nvme|hdd|ssd|battery|chipset|pch)", re.I)
_CORE_LABEL = re.compile(r"core\s*#?\s*(\d+)|cpu\s*core\s*(\d+)", re.I)
_PACKAGE_LABEL = re.compile(r"(package|\btctl\b|\btdie\b|socket)", re.I)
_IPMI_CPU = re.compile(r"^\s*cpu[\s_\-0-9]*(temperature|temp|package)\b", re.I)
_IPMI_EXCLUDE = re.compile(r"dimm|memory|tr\d|fan|pch|chipset|voltage", re.I)
_IPMI_VALUE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(?:°|degrees?\s*)?C\b", re.I)
_IPMI_COMMANDS = (
    ("sudo", "-n", "ipmitool", "sdr", "type", "temperature"),
    ("ipmitool", "sdr", "type", "temperature"),
)
_CACHE_TTL = 5.0
_IPMI_TIMEOUT = 8.0
_IPMI_CACHE_TTL = 10.0
_cache: dict[str, object] = {"at": 0.0, "value": None}
_ipmi_cache: dict[str, object] = {"at": 0.0, "value": None, "ready": False}

_LHM_COMMAND = (
    "Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor "
    "-ErrorAction SilentlyContinue | Where-Object { $_.SensorType -eq 'Temperature' "
    "-and $_.Name -match 'CPU|Package' -and $_.Name -notmatch 'GPU' } | "
    "ForEach-Object { [pscustomobject]@{ Name = $_.Name; Value = $_.Value } } "
    "| ConvertTo-Json -Compress"
)
_ACPI_COMMAND = (
    "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature "
    "-ErrorAction SilentlyContinue | ForEach-Object { [pscustomobject]@{ "
    "Name = $_.InstanceName; Value = ($_.CurrentTemperature / 10.0 - 273.15) } } "
    "| ConvertTo-Json -Compress"
)


def _valid(value) -> float | None:
    try:
        temp = float(value)
    except (TypeError, ValueError):
        return None
    return round(temp, 1) if math.isfinite(temp) and 0 <= temp <= 125 else None


def _result(package, cores, source: str, packages=None) -> dict:
    values = [v for v in (_valid(x) for x in cores) if v is not None]
    pkg = _valid(package)
    if pkg is None and values:
        pkg = max(values)
    return {
        "available": pkg is not None,
        "package": pkg,
        "cores": values,
        "packages": packages or [],
        "source": source if pkg is not None else "unavailable",
    }


def _run_ipmi() -> str:
    """读取 BMC SDR 温度表；sudo -n 失败时再尝试普通权限。"""
    for command in _IPMI_COMMANDS:
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=_IPMI_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    return ""


def _from_ipmi() -> dict | None:
    """只取 CPU 插座传感器；内存/DIMM/主板热区不混入 CPU 温度。"""
    readings = []
    for line in _run_ipmi().splitlines():
        if "|" not in line:
            continue
        name = line.split("|", 1)[0].strip()
        if not _IPMI_CPU.match(name) or _IPMI_EXCLUDE.search(name):
            continue
        match = _IPMI_VALUE.search(line)
        temp = _valid(match.group(1)) if match else None
        if temp is not None:
            readings.append({"label": name, "value": temp})
    if not readings:
        return None
    return _result(
        max(item["value"] for item in readings),
        [],
        "IPMI",
        packages=readings,
    )


def _ipmi_temperature() -> dict | None:
    """sudo ipmitool 在远端可能耗时数秒，短缓存避免每次资源轮询都重复查询。"""
    now = time.monotonic()
    if _ipmi_cache["ready"] and now - float(_ipmi_cache["at"]) < _IPMI_CACHE_TTL:
        cached = _ipmi_cache["value"]
        return dict(cached) if isinstance(cached, dict) else None
    value = _from_ipmi()
    _ipmi_cache.update(at=now, value=value, ready=True)
    return dict(value) if isinstance(value, dict) else None


def _from_psutil() -> dict | None:
    reader = getattr(psutil, "sensors_temperatures", None)
    if not callable(reader):
        return None
    try:
        sensors = reader()
    except (OSError, RuntimeError, NotImplementedError, PermissionError):
        return None
    readings: list[tuple[str, float]] = []
    for chip, entries in sensors.items():
        if _EXCLUDE_CHIPS.search(chip) or not _CPU_CHIPS.search(chip):
            continue
        for entry in entries:
            label = getattr(entry, "label", "") or ""
            if _EXCLUDE_LABEL.search(label):
                continue
            temp = _valid(getattr(entry, "current", None))
            if temp is not None:
                readings.append((label, temp))
    if not readings:
        return None
    package = next((t for label, t in readings if _PACKAGE_LABEL.search(label)), None)
    indexed = []
    for label, temp in readings:
        match = _CORE_LABEL.search(label)
        if match:
            index = int(next(g for g in match.groups() if g))
            indexed.append((index, temp))
    cores = [t for _, t in sorted(indexed)] if indexed else [t for _, t in readings]
    return _result(package or max(t for _, t in readings), cores, "psutil")


def _run_powershell(command: str) -> list[dict]:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    try:
        parsed = json.loads(proc.stdout.strip())
    except (json.JSONDecodeError, TypeError):
        return []
    if isinstance(parsed, dict):
        return [parsed]
    return [x for x in parsed if isinstance(x, dict)] if isinstance(parsed, list) else []


def _from_librehardwaremonitor() -> dict | None:
    package = None
    cores = []
    for row in _run_powershell(_LHM_COMMAND):
        name = str(row.get("Name", ""))
        temp = _valid(row.get("Value"))
        if temp is None:
            continue
        match = _CORE_LABEL.search(name)
        if match:
            index = int(next(g for g in match.groups() if g))
            cores.append((index, temp))
        elif "package" in name.lower():
            package = temp
    if package is None and not cores:
        return None
    return _result(
        package,
        [t for _, t in sorted(cores)],
        "LibreHardwareMonitor",
    )


def _from_acpi() -> dict | None:
    temps = [
        t
        for t in (_valid(row.get("Value")) for row in _run_powershell(_ACPI_COMMAND))
        if t is not None
    ]
    return _result(max(temps), [], "ACPI 热区") if temps else None


def cpu_temperature() -> dict:
    """返回 {available, package, cores, packages, source}；异常时降级为不可用。"""
    if os.name == "nt":
        # Windows WMI 查询较慢，资源页每 2.5 秒轮询一次，短缓存避免反复拉起 PowerShell。
        cached = _cache["value"]
        now = time.monotonic()
        if cached is not None and now - float(_cache["at"]) < _CACHE_TTL:
            return dict(cached)  # type: ignore[arg-type]
        value = (
            _ipmi_temperature()
            or _from_librehardwaremonitor()
            or _from_acpi()
            or _result(None, [], "unavailable")
        )
        _cache.update(at=now, value=value)
        return dict(value)
    return _ipmi_temperature() or _from_psutil() or _result(None, [], "unavailable")
