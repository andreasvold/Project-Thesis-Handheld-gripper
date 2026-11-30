import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spec_bins


class SpectralBandGeneratorTests(unittest.TestCase):
    def test_accelerometer_settings_generate_bands_at_sensor_sample_rate(self):
        config = {
            "labeling": {"window_size": 20},
            "detection": {
                "train": {
                    "spectral_power": {
                        "sample_rate_hz": 2000,
                        "bands": [{"name": "piezo", "low_hz": 100, "high_hz": 200}],
                        "sensor_overrides": {
                            "accel": {
                                "sample_rate_hz": 800,
                                "bands": [
                                    {
                                        "name": "old_accel_band",
                                        "low_hz": 100,
                                        "high_hz": 200,
                                    }
                                ],
                            }
                        },
                    }
                }
            },
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with (
                patch.object(spec_bins, "CONFIG_PATH", config_path),
                patch.object(spec_bins, "SENSOR", "accel"),
                patch.object(spec_bins, "WINDOW_SIZE", 64),
                patch.object(spec_bins, "LOW_HZ", 0),
                patch.object(spec_bins, "HIGH_HZ", 400),
                patch.object(spec_bins, "BINS_PER_BAND", 4),
            ):
                spec_bins.main()

            updated = json.loads(config_path.read_text(encoding="utf-8"))
            spectral = updated["detection"]["train"]["spectral_power"]

        original_piezo_bands = config["detection"]["train"]["spectral_power"]["bands"]
        self.assertEqual(updated["labeling"]["window_size"], 64)
        self.assertEqual(spectral["bands"], original_piezo_bands)
        accelerometer = spectral["sensor_overrides"]["accel"]
        self.assertEqual(accelerometer["sample_rate_hz"], 800)
        self.assertEqual(len(accelerometer["bands"]), 8)
        self.assertEqual(accelerometer["bands"][0]["low_hz"], 0)
        self.assertEqual(accelerometer["bands"][-1]["high_hz"], 400)


if __name__ == "__main__":
    unittest.main()
