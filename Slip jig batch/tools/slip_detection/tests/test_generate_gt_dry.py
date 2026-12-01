import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ground_truth"))
from generate_ground_truth import (
    Frame,
    compute_noise_threshold,
    generate,
    read_aruco_frames,
)


class GenerateGroundTruthTests(unittest.TestCase):
    def test_static_threshold_uses_mean_magnitude_plus_sigma(self):
        frames = [Frame(0, 0, None), Frame(1, 1, None), Frame(2, 1, None)]

        threshold = compute_noise_threshold(frames, 2)

        self.assertAlmostEqual(threshold.mean_abs_velocity, 0.5)
        self.assertAlmostEqual(threshold.std_abs_velocity, 2 ** -0.5)
        self.assertAlmostEqual(threshold.threshold, 0.5 + 2 * (2 ** -0.5))

    def test_reader_preserves_repeated_timestamps_and_latency(self):
        capture_text = (
            "#SENSOR aruco\n"
            "t_ms,dx,dy,dtheta,lat_ms\n"
            "0,0.2,0,0,80\n"
            "0,0.2,0,0,90\n"
            "16,0.3,0,0,85\n"
            "#END\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "capture.txt"
            path.write_text(capture_text, encoding="utf-8")

            frames = read_aruco_frames(path)

        self.assertEqual([frame.time_ms for frame in frames], [0, 0, 16])
        self.assertEqual([frame.latency_ms for frame in frames], [80, 90, 85])

    def test_absolute_threshold_override_controls_frame_label(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            captures = root / "captures"
            output = root / "output"
            captures.mkdir()
            header = "#SENSOR aruco\nt_ms,dx,dy,dtheta,lat_ms\n"
            footer = "#END\n"
            (captures / "Static_Accel_gripper.txt").write_text(
                header + "0,0,0,0,80\n10,0,0,0,80\n20,0,0,0,80\n" + footer,
                encoding="utf-8",
            )
            (captures / "Mov1_groovePLA_Accel_gripper.txt").write_text(
                header
                + "0,0,0,0,80\n0,0,0,0,80\n10,0.02,0,0,80\n20,0.02,0,0,80\n"
                + footer,
                encoding="utf-8",
            )
            (captures / "Mov1_smoothPLA_Accel_gripper.txt").write_text(
                header + "0,0,0,0,80\n10,0.01,0,0,80\n" + footer,
                encoding="utf-8",
            )

            generate(captures, output, 3, 1, 0.001, "groovePLA_Accel_gripper")

            with (output / "groovePLA_Accel_gripper.csv").open(
                encoding="utf-8", newline=""
            ) as generated:
                rows = list(csv.DictReader(generated))

        self.assertEqual(
            [row["label"] for row in rows],
            ["unknown", "unknown", "slip", "no_slip"],
        )
        self.assertEqual(float(rows[2]["threshold_dx_per_ms"]), 0.001)
        self.assertFalse((output / "smoothPLA_Accel_gripper.csv").exists())


if __name__ == "__main__":
    unittest.main()
