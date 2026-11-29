import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "labeling"))
from label_sensor_windows import (
    GroundTruthFrame,
    _ground_truth_timing_statistics,
    label_window,
    parse_label,
)


class SensorWindowLabelTests(unittest.TestCase):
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
        self.assertAlmostEqual(result.slip_fraction, 0.6)
        self.assertAlmostEqual(result.overlap_ms, 25)
        self.assertEqual(result.label, 1)
        self.assertEqual(result.method, "multiple_gt_weighted_inside_only")


if __name__ == "__main__":
    unittest.main()
