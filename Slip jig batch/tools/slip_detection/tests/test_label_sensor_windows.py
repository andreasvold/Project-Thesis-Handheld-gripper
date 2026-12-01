import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "labeling"))
from label_sensor_windows import (
    GroundTruthFrame,
    _ground_truth_timing_statistics,
    _detect_sensor_name,
    generate,
    label_window,
    parse_label,
    read_sensor_block,
)


class SensorWindowLabelTests(unittest.TestCase):
    def test_generate_infers_sensor_from_capture_and_records_it(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            captures = root / "captures"
            captures.mkdir()
            (root / "condition.csv").write_text(
                "trial,frame_index,time_ms,label\n"
                "1,0,0,no_slip\n"
                "1,1,1,slip\n",
                encoding="utf-8",
            )
            (captures / "Mov1_condition.txt").write_text(
                "#SENSOR piezo samples=4\n"
                "t_us,value\n"
                "0,1.0\n"
                "500,2.0\n"
                "1000,3.0\n"
                "1500,4.0\n"
                "#END\n"
                "#SENSOR aruco samples=1\n"
                "t_ms,x\n"
                "1,3\n"
                "#END\n",
                encoding="utf-8",
            )
            output_path = root / "condition_N2.csv"

            row_count = generate(
                root / "condition.csv",
                captures,
                None,
                2,
                output_path,
                0.5,
                0.98,
            )

            with output_path.open(encoding="utf-8", newline="") as output:
                rows = list(csv.DictReader(output))

        self.assertEqual(row_count, 2)
        self.assertEqual([row["sensor"] for row in rows], ["piezo", "piezo"])

    def test_sensor_block_is_detected_without_config_and_ignores_aruco(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            capture_path = Path(temporary_directory) / "capture.txt"
            capture_path.write_text(
                "#SENSOR piezo samples=2\n"
                "t_us,value\n"
                "0,1.5\n"
                "1000,2.5\n"
                "#END\n"
                "#SENSOR aruco samples=1\n"
                "t_ms,x\n"
                "1,3\n"
                "#END\n",
                encoding="utf-8",
            )

            sensor_name = _detect_sensor_name(capture_path)
            channels, samples = read_sensor_block(capture_path)

        self.assertEqual(sensor_name, "piezo")
        self.assertEqual(channels, ["value"])
        self.assertEqual([sample.values for sample in samples], [(1.5,), (2.5,)])

    def test_unknown_gt_frames_are_counted_but_not_discarded(self):
        statistics = _ground_truth_timing_statistics(
            {
                1: [
                    GroundTruthFrame(0, -1),
                    GroundTruthFrame(10, 1),
                    GroundTruthFrame(30, 0),
                ]
            }
        )

        self.assertEqual(statistics["gt_unknown_frame_count"], 1)
        self.assertEqual(statistics["gt_unknown_frames_discarded"], 0)
        self.assertAlmostEqual(statistics["gt_mean_interval_ms_all_frames"], 15)
        self.assertAlmostEqual(
            statistics["gt_mean_interval_ms_known_frames_only"], 20
        )

    def test_gt_words_map_to_numeric_labels(self):
        self.assertEqual(parse_label("slip"), 1)
        self.assertEqual(parse_label("no_slip"), 0)
        self.assertEqual(parse_label("unknown"), -1)

    def test_no_gt_timestamp_inside_uses_latest_previous(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 1),
            GroundTruthFrame(20, 0),
        ]

        result = label_window(11, 12, frames)

        self.assertEqual(result.label, 1)
        self.assertEqual(result.method, "latest_previous_gt")

    def test_no_gt_timestamp_inside_can_use_next_future(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 1),
            GroundTruthFrame(20, 0),
        ]

        result = label_window(
            11,
            12,
            frames,
            no_gt_inside_method="next_future_gt",
        )

        self.assertEqual(result.label, 0)
        self.assertEqual(result.method, "next_future_gt")

    def test_initial_repeated_unknown_aruco_timestamp_makes_window_unknown(self):
        frames = [
            GroundTruthFrame(0, -1),
            GroundTruthFrame(0, -1),
            GroundTruthFrame(10, 0),
            GroundTruthFrame(20, 0),
        ]

        initial_window = label_window(
            0, 15, frames, no_slip_threshold=0.5
        )
        later_window = label_window(
            11, 19, frames, no_slip_threshold=0.5
        )

        self.assertEqual(initial_window.label, -1)
        self.assertEqual(
            initial_window.method, "initial_aruco_timestamp_unknown"
        )
        self.assertEqual(later_window.label, 0)

    def test_one_gt_timestamp_weights_overlapping_neighbor_intervals(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 1),
            GroundTruthFrame(20, 1),
            GroundTruthFrame(30, 0),
        ]

        result = label_window(5, 15, frames, slip_threshold=0.5)

        self.assertEqual(result.inside_count, 1)
        self.assertAlmostEqual(result.slip_fraction, 1.0)
        self.assertEqual(result.label, 1)
        self.assertEqual(result.inside_gt_label, 1)
        self.assertEqual(result.next_future_gt_label, 1)

    def test_one_gt_decision_records_middle_and_future_gt_and_overlap_shares(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 1),
            GroundTruthFrame(20, 0),
        ]

        result = label_window(5, 15, frames)

        self.assertEqual(result.inside_gt_label, 1)
        self.assertEqual(result.next_future_gt_label, 0)
        self.assertAlmostEqual(result.slip_fraction, 0.5)
        self.assertAlmostEqual(result.no_slip_fraction, 0.5)
        self.assertEqual(result.label, -1)
        self.assertEqual(result.inside_gt_label, 1)
        self.assertEqual(result.next_future_gt_label, 1)

    def test_one_gt_decision_records_middle_and_future_gt_and_overlap_shares(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 1),
            GroundTruthFrame(20, 0),
        ]

        result = label_window(5, 15, frames)

        self.assertEqual(result.inside_gt_label, 1)
        self.assertEqual(result.next_future_gt_label, 0)
        self.assertAlmostEqual(result.slip_fraction, 0.5)
        self.assertAlmostEqual(result.no_slip_fraction, 0.5)
        self.assertEqual(result.label, -1)

    def test_unknown_overlap_counts_against_no_slip_threshold(self):
        frames = [
            GroundTruthFrame(0, -1),
            GroundTruthFrame(97, 0),
            GroundTruthFrame(100, -1),
            GroundTruthFrame(110, 0),
        ]

        result = label_window(1, 99, frames, no_slip_threshold=0.98)

        self.assertAlmostEqual(result.no_slip_fraction, 96 / 98)
        self.assertEqual(result.label, -1)

    def test_two_inside_gt_rows_use_second_label_even_if_ambiguous(self):
        frames = [
            GroundTruthFrame(0, 1),
            GroundTruthFrame(10, 0),
            GroundTruthFrame(20, -1),
            GroundTruthFrame(30, 1),
        ]

        result = label_window(9, 21, frames)

        self.assertEqual(result.inside_count, 2)
        self.assertEqual(result.label, -1)
        self.assertEqual(result.method, "two_gt_use_second")

    def test_three_inside_rows_weight_only_inside_gt_intervals(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 0),
            GroundTruthFrame(20, 1),
            GroundTruthFrame(30, 1),
            GroundTruthFrame(40, -1),
            GroundTruthFrame(50, 0),
        ]

        result = label_window(15, 45, frames, slip_threshold=0.5)

        self.assertEqual(result.inside_count, 3)
        self.assertEqual(result.label, 1)
        self.assertEqual(result.method, "three_plus_gt_use_gt2_or_gt3_slip")

    def test_three_plus_gt_uses_gt2_or_gt3_for_slip(self):
        frames = [
            GroundTruthFrame(0, 0),
            GroundTruthFrame(10, 0),
            GroundTruthFrame(20, 1),
            GroundTruthFrame(30, 0),
            GroundTruthFrame(40, 0),
        ]

        gt2_result = label_window(5, 35, frames)
        gt3_result = label_window(5, 35, frames)

        self.assertEqual(gt2_result.label, 1)
        self.assertEqual(gt2_result.method, "three_plus_gt_use_gt2_or_gt3_slip")
        self.assertEqual(gt3_result.label, 1)

    def test_negative_position_change_makes_affected_window_unknown(self):
        frames = [
            GroundTruthFrame(0, 0, 10.0, 1.0),
            GroundTruthFrame(10, 0, 5.0, 1.0),
            GroundTruthFrame(20, 1, 8.0, 1.0),
        ]

        result = label_window(5, 15, frames)

        self.assertEqual(result.label, -1)
        self.assertEqual(result.method, "negative_gt_position_change")

    def test_pairwise_positive_change_without_spike_is_not_unknown(self):
        frames = [
            GroundTruthFrame(0, 0, 10.0, 1.0),
            GroundTruthFrame(10, 1, 11.0, 1.0),
            GroundTruthFrame(20, 1, 12.0, 1.0),
        ]

        result = label_window(5, 15, frames)

        self.assertEqual(result.label, 1)


if __name__ == "__main__":
    unittest.main()
