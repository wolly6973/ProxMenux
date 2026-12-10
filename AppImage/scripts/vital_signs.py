"""The host's vital signs, read once and shared by the whole Monitor.

CPU usage is measured only by the vital-signs sampler, from the /proc/stat
counters since its previous reading; everything else takes that reading.
Memory and sensor temperatures go through one shared cache: the sampler
reads them at its own pace, and the dashboard, the health checks and the
exporters reuse the latest reading whenever it is recent enough for them.
"""

import math
import threading
import time

import psutil

import health_thresholds

# How often the sampler reads each value, in seconds.
# Updated at runtime via refresh_intervals() when thresholds change.
CPU_INTERVAL = health_thresholds.CPU_INTERVAL_SPEC.default
TEMPERATURE_INTERVAL = health_thresholds.TEMPERATURE_INTERVAL_SPEC.default
MEMORY_INTERVAL = health_thresholds.MEMORY_INTERVAL_SPEC.default

# What a page that polls every few seconds accepts as current.
LIVE_MAX_AGE = 5

_lock = threading.Lock()
_intervals_lock = threading.Lock()
wake_event = threading.Event()
_readings = {}
_cpu_counters = None

# Intel, AMD (two drivers), generic ARM, then the ACPI thermal zone, which
# is usually the motherboard.
_CPU_SENSORS = ('coretemp', 'k10temp', 'cpu_thermal', 'zenpower', 'acpitz')


def refresh_intervals(thresholds=None):
    """Reload sampling intervals from health_thresholds and wake the sampler on change."""
    global CPU_INTERVAL, TEMPERATURE_INTERVAL, MEMORY_INTERVAL
    ht = thresholds or health_thresholds
    with _intervals_lock:
        try:
            specs = (
                ('cpu', ht.CPU_INTERVAL_SPEC),
                ('temperature', ht.TEMPERATURE_INTERVAL_SPEC),
                ('memory', ht.MEMORY_INTERVAL_SPEC),
            )
            values = tuple(
                max(spec.min, min(spec.max, int(ht.get('sampling_intervals', name, default=spec.default))))
                for name, spec in specs
            )
        except Exception:
            return (CPU_INTERVAL, TEMPERATURE_INTERVAL, MEMORY_INTERVAL)

        if values != (CPU_INTERVAL, TEMPERATURE_INTERVAL, MEMORY_INTERVAL):
            CPU_INTERVAL, TEMPERATURE_INTERVAL, MEMORY_INTERVAL = values
            wake_event.set()
        return values


def samples_for(seconds, interval):
    """How many readings taken every `interval` seconds cover `seconds`."""
    return max(1, math.ceil(seconds / interval))


def _remember(name, value):
    with _lock:
        _readings[name] = (time.monotonic(), value)
    return value


def _recent(name, max_age):
    with _lock:
        entry = _readings.get(name)
    if entry is not None and time.monotonic() - entry[0] <= max_age:
        return entry[1]
    return None


def _usage_between(previous, current):
    """CPU use between two psutil.cpu_times() snapshots, or None."""
    def field(sample, name):
        return getattr(sample, name, 0) or 0

    def total(sample):
        # guest time is already counted in user and nice
        return sum(sample) - field(sample, 'guest') - field(sample, 'guest_nice')

    elapsed = total(current) - total(previous)
    if elapsed <= 0:
        return None

    def share(*names):
        spent = sum(field(current, n) - field(previous, n) for n in names)
        return round(min(100.0, max(0.0, spent * 100.0 / elapsed)), 1)

    return {
        'value': round(100.0 - share('idle', 'iowait'), 1),
        'user': share('user', 'nice'),
        'system': share('system', 'irq', 'softirq'),
    }


def sample_cpu():
    """CPU use since the previous call. Only the sampler calls this."""
    global _cpu_counters
    counters = psutil.cpu_times()
    with _lock:
        previous, _cpu_counters = _cpu_counters, counters
    usage = _usage_between(previous, counters) if previous is not None else None
    return _remember('cpu', usage) if usage else None


def cpu():
    """The latest CPU reading of the sampler. Before its first reading, or
    if it stopped, a short measurement of its own."""
    usage = _recent('cpu', 3 * CPU_INTERVAL)
    if usage is None:
        first = psutil.cpu_times()
        time.sleep(0.1)
        usage = _usage_between(first, psutil.cpu_times()) or {'value': 0.0, 'user': 0.0, 'system': 0.0}
    return usage


def memory(max_age=LIVE_MAX_AGE):
    """(virtual memory, swap) as psutil reports them."""
    reading = _recent('memory', max_age)
    if reading is None:
        reading = _remember('memory', (psutil.virtual_memory(), psutil.swap_memory()))
    return reading


def temperatures(max_age=LIVE_MAX_AGE):
    """psutil.sensors_temperatures(), or {} on a host without sensors."""
    reading = _recent('temperatures', max_age)
    if reading is None:
        try:
            reading = psutil.sensors_temperatures() or {}
        except (AttributeError, OSError):
            reading = {}
        _remember('temperatures', reading)
    return reading


def cpu_temperature(readings=None):
    """The CPU's own sensor, or the first one reported; 0 without sensors."""
    readings = temperatures() if readings is None else readings
    for name in _CPU_SENSORS:
        if readings.get(name):
            return readings[name][0].current
    for entries in readings.values():
        if entries:
            return entries[0].current
    return 0


def _hwmon_sensor_identities(chip):
    """Map psutil's sensor order to stable sysfs device/label identities.

    hwmonN is an enumeration index and can change across boots. The resolved
    device path is used instead, together with the kernel-provided label.
    """
    import glob
    import os

    identities = []
    chip_name = chip.split('-', 1)[0].lower()
    for hwmon in sorted(glob.glob('/sys/class/hwmon/hwmon*')):
        try:
            with open(os.path.join(hwmon, 'name'), encoding='utf-8') as stream:
                name = stream.read().strip().lower()
            if name != chip_name:
                continue
            device_path = os.path.realpath(os.path.join(hwmon, 'device'))
            if device_path == os.path.join(hwmon, 'device'):
                # Without a real device symlink, hwmonN would leak into the
                # ID and make it change when enumeration order changes.
                continue
            labels = {}
            for label_path in glob.glob(os.path.join(hwmon, 'temp*_label')):
                basename = os.path.basename(label_path)
                number = basename[len('temp'):-len('_label')]
                try:
                    with open(label_path, encoding='utf-8') as stream:
                        labels[int(number)] = stream.read().strip()
                except (OSError, ValueError):
                    continue
            identities.append((device_path, labels))
        except OSError:
            continue

    # psutil returns temperature entries in tempN order. Only use sysfs
    # identities when there is one unambiguous matching hwmon device.
    return identities[0] if len(identities) == 1 else None


def _temperature_sensor_rows(readings):
    """Yield sensor IDs based on device paths and kernel tempN channel IDs.

    If sysfs cannot disambiguate duplicate labels, those entries intentionally
    share a chip/label ID so one exclusion applies to the ambiguous group;
    enumeration order is never used to assign a persistent identity.
    """
    for chip in sorted(readings):
        sysfs_identity = _hwmon_sensor_identities(chip)
        for index, entry in enumerate(readings[chip]):
            label = str(getattr(entry, 'label', '') or '').strip()
            identity_label = label or f'Sensor {index + 1}'
            if sysfs_identity:
                device_path, labels = sysfs_identity
                sysfs_label = labels.get(index + 1)
                # Do not attach a sysfs channel identity if psutil's label
                # disagrees with the kernel label.
                if sysfs_label and label and sysfs_label != label:
                    device_path = None
                if device_path and sysfs_label:
                    sensor_id = f'{chip}::{device_path}::temp{index + 1}::{sysfs_label}'
                else:
                    sensor_id = f'{chip}::{identity_label}'
            else:
                sensor_id = f'{chip}::{identity_label}'
            yield sensor_id, chip, identity_label, entry


def temperature_sensor_inventory(readings=None):
    """Return all reported sensors, including invalid readings, for the UI."""
    readings = temperatures() if readings is None else readings
    result = []
    for row_index, (sensor_id, chip, label, entry) in enumerate(_temperature_sensor_rows(readings)):
        values = {}
        for field in ('current', 'high', 'critical'):
            value = getattr(entry, field, None)
            values[field] = (
                float(value) if isinstance(value, (int, float)) and math.isfinite(float(value))
                else None
            )
        result.append({
            'sensor_id': sensor_id, 'sensor_index': row_index,
            'chip_name': chip, 'sensor_label': label, **values
        })
    return result


def highest_temperature(readings=None, excluded_sensors=None):
    """Highest valid, non-excluded sensor temperature, or None."""
    readings = temperatures() if readings is None else readings
    excluded = set(excluded_sensors or ())
    values = []
    for sensor_id, _chip, _label, entry in _temperature_sensor_rows(readings):
        current = getattr(entry, 'current', None)
        if sensor_id in excluded:
            continue
        if (isinstance(current, (int, float)) and math.isfinite(float(current))
                and 0 < current < 150):
            values.append(float(current))
    return max(values) if values else None
