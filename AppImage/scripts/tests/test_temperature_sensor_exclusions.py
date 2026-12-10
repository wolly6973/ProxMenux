import tempfile
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from health_fixture_modules import load_health_persistence, load_source  # noqa: E402

# psutil is not exercised here; match the lightweight import fixture used by
# test_vital_signs.py so this offline test needs no host dependency installed.
with mock.patch.dict(sys.modules, {"psutil": ModuleType("psutil")}):
    vital_signs = load_source("vital_signs")


class TemperatureSensorExclusionTests(unittest.TestCase):
    def setUp(self):
        self.vital_signs = vital_signs
        self.readings = {
            "coretemp": [
                SimpleNamespace(label="Package id 0", current=43.0, high=82.0, critical=92.0),
                SimpleNamespace(label="Core 0", current=38.0, high=82.0, critical=92.0),
            ],
            "nct6792": [
                SimpleNamespace(label="CPUTIN", current=127.5, high=80.0, critical=None),
                SimpleNamespace(label="SYSTIN", current=32.0, high=None, critical=None),
            ],
        }

    def test_excluded_sensor_is_removed_before_maximum_is_calculated(self):
        self.assertEqual(self.vital_signs.highest_temperature(self.readings), 127.5)
        self.assertEqual(self.vital_signs.highest_temperature(
            self.readings, excluded_sensors={"nct6792::CPUTIN"}), 43.0)

    def test_excluding_every_valid_sensor_returns_none(self):
        excluded = {"nct6792::CPUTIN", "coretemp::Package id 0",
                    "coretemp::Core 0", "nct6792::SYSTIN"}
        self.assertIsNone(self.vital_signs.highest_temperature(
            self.readings, excluded_sensors=excluded))

    def test_inventory_keeps_all_sensors_visible(self):
        inventory = self.vital_signs.temperature_sensor_inventory(self.readings)
        by_id = {item["sensor_id"]: item for item in inventory}
        self.assertEqual(by_id["nct6792::CPUTIN"]["current"], 127.5)
        self.assertEqual(by_id["nct6792::SYSTIN"]["current"], 32.0)
        self.assertEqual(len(inventory), 4)

    def test_duplicate_labels_do_not_get_order_dependent_ids(self):
        readings = {"chip": [
            SimpleNamespace(label="Temp", current=30.0),
            SimpleNamespace(label="Temp", current=31.0),
        ]}
        with mock.patch.object(
            self.vital_signs, "_hwmon_sensor_identities", return_value=None
        ):
            inventory = self.vital_signs.temperature_sensor_inventory(readings)
            self.assertEqual(
                [item["sensor_id"] for item in inventory],
                ["chip::Temp", "chip::Temp"],
            )
            # The ambiguous label is treated as one exclusion group rather
            # than assigning fragile #1/#2 identities based on list order.
            self.assertIsNone(self.vital_signs.highest_temperature(
                readings, excluded_sensors={"chip::Temp"}))

    def test_sysfs_identity_uses_device_path_and_kernel_channel(self):
        readings = {"chip": [
            SimpleNamespace(label="Temp", current=30.0),
            SimpleNamespace(label="Temp", current=31.0),
        ]}
        with mock.patch.object(
            self.vital_signs, "_hwmon_sensor_identities",
            return_value=("/sys/devices/platform/chip", {1: "Temp", 2: "Temp"}),
        ):
            inventory = self.vital_signs.temperature_sensor_inventory(readings)
        self.assertEqual(
            [item["sensor_id"] for item in inventory],
            [
                "chip::/sys/devices/platform/chip::temp1::Temp",
                "chip::/sys/devices/platform/chip::temp2::Temp",
            ],
        )

    def test_exclusions_persist_and_can_be_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            module = load_health_persistence(directory)
            db = module.health_persistence
            self.assertTrue(db.exclude_temperature_sensor(
                "nct6792::CPUTIN", "nct6792", "CPUTIN"))
            self.assertEqual({row["sensor_id"] for row in db.get_excluded_temperature_sensors()},
                             {"nct6792::CPUTIN"})
            self.assertTrue(db.remove_temperature_sensor_exclusion("nct6792::CPUTIN"))
            self.assertEqual(db.get_excluded_temperature_sensors(), [])


if __name__ == "__main__":
    unittest.main()
