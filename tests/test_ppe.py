import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from shopfloor import ppe
from shopfloor import states
from shopfloor.pipeline import Pipeline
from shopfloor.ppe_report import safety_dashboard
from shopfloor.profile import PPEConfig, Profile


class PPETest(unittest.TestCase):
    def test_old_profiles_leave_safety_disabled(self):
        self.assertFalse(Profile.from_dict({}).ppe.enabled)
        profile = Profile(ppe=PPEConfig(enabled=True))
        self.assertEqual(Profile.from_dict(profile.to_dict()).ppe, profile.ppe)

    def test_confirmation_expiry_and_track_loss(self):
        config = PPEConfig(confirm_seconds=0.4, max_evidence_gap_seconds=0.6)
        monitor = object.__new__(ppe.PPEMonitor)
        monitor.config = config
        monitor.evidence = {}
        monitor.thresholds = {("helmet", ppe.MISSING): 0.2}
        box = (10, 10, 50, 110)
        detection = ppe._Detection(7, "helmet", ppe.MISSING, 0.8, 0.7, (15, 12, 35, 30))
        with patch.object(monitor, "_predict", return_value={(7, "helmet", ppe.MISSING): detection}):
            self.assertEqual(monitor.update(None, [7], [box], 0, True)[7][0][0], ppe.UNVERIFIED)
            self.assertEqual(monitor.update(None, [7], [box], 0.2, True)[7][0][0], ppe.UNVERIFIED)
            status, regions = monitor.update(None, [7], [box], 0.4, True)[7]
            self.assertEqual(status, (ppe.MISSING, ppe.UNVERIFIED))
            self.assertEqual(regions, ((0.125, 0.02, 0.625, 0.2), None))
            self.assertEqual(monitor.update(None, [7], [box], 0.5, False)[7][1], regions)
            self.assertEqual(monitor.update(None, [7], [box], 1.1, False)[7],
                             ((ppe.UNVERIFIED, ppe.UNVERIFIED), (None, None)))
            monitor.update(None, [7], [box], 1.2, True)
            monitor.update(None, [], [], 1.3, False)
            self.assertEqual(monitor.update(None, [7], [box], 1.7, True)[7][0][0], ppe.UNVERIFIED)

    def test_adjacent_status_changes_merge_only_within_one_missing_episode(self):
        profile = Profile(ppe=PPEConfig(enabled=True), fps=10)
        pipe = Pipeline(profile)
        pipe.ppe_segments[3] = [
            [0, 10, ppe.MISSING, ppe.UNVERIFIED],
            [10, 20, ppe.MISSING, ppe.MISSING],
            [20, 25, ppe.UNVERIFIED, ppe.MISSING],
            [25, 30, ppe.MISSING, ppe.WORN],
            [32, 42, ppe.WORN, ppe.WORN],
        ]
        timeline = pipe.ppe_timeline_df()
        events = pipe.events_df(timeline)
        helmet_events = events[events["event"] == ppe.EVENTS["helmet"]]
        self.assertEqual(helmet_events[["start_s", "end_s"]].values.tolist(),
                         [[0.0, 2.0], [2.5, 3.0]])
        helmet = ppe.summary(timeline, events).set_index("gear").loc["helmet"]
        self.assertEqual(helmet.missing_episodes, 2)
        self.assertEqual(helmet.coverage_pct, 87.5)
        self.assertEqual(helmet.worn_pct_of_verified, 28.57)

    def test_video_marks_use_confirmed_detection_geometry(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        ppe.draw_status(frame, (20, 10, 120, 210), (ppe.MISSING, ppe.UNVERIFIED),
                        ((0.1, 0.05, 0.6, 0.15), None))
        self.assertGreater(frame[20, 45, 2], 200)
        self.assertEqual(frame[80, 45].tolist(), [0, 0, 0])

    def test_ambiguous_equipment_prediction_stays_unverified(self):
        monitor = object.__new__(ppe.PPEMonitor)
        monitor.config = PPEConfig(confidence_margin=0.07)
        monitor.thresholds = {("helmet", ppe.WORN): 0.3, ("helmet", ppe.MISSING): 0.3}
        box = (10, 10, 30, 40)
        assigned = {
            (7, "helmet", ppe.WORN): ppe._Detection(7, "helmet", ppe.WORN, 0.53, 0.51, box),
            (7, "helmet", ppe.MISSING): ppe._Detection(7, "helmet", ppe.MISSING, 0.57, 0.56, box),
        }
        self.assertEqual(monitor._observation(assigned, 7, "helmet"), ppe.UNVERIFIED)

    def test_stabilized_index_preserves_and_expires_evidence_geometry(self):
        pipe = Pipeline(Profile(ppe=PPEConfig(enabled=True)))
        pipe.raw_track_states[3] = [(7, "WORKING"), (8, "WORKING"), (9, "WORKING")]
        pipe.track_boxes[3] = [(f, 0.0, 0.0, 30.0, 100.0) for f in (7, 8, 9)]
        region = (0.1, 0.02, 0.7, 0.17)
        pipe.ppe_segments[3] = [[7, 9, ppe.MISSING, ppe.UNVERIFIED],
                                [9, 10, ppe.UNVERIFIED, ppe.UNVERIFIED]]
        pipe.ppe_regions[3] = [(7, (region, None)), (9, (None, None))]
        index = pipe._stable_frame_index()
        self.assertEqual(index[8][3][2:], ((ppe.MISSING, ppe.UNVERIFIED), (region, None)))
        self.assertEqual(index[9][3][2:], ((ppe.UNVERIFIED, ppe.UNVERIFIED), (None, None)))

    def test_stable_staffing_banner_uses_one_headcount(self):
        pipe = Pipeline(Profile())
        pipe.p.scene.expected_people = 3
        pipe.p.scene.median_window = 3
        pipe.scene_raw = [(0, 2, states.SCENE_UNDERSTAFFED),
                          (1, 4, states.SCENE_STAFFED),
                          (2, 2, states.SCENE_UNDERSTAFFED)]
        self.assertEqual(pipe._stable_scene_index()[1], (2, states.SCENE_UNDERSTAFFED))

    def test_activity_episodes_end_when_a_track_is_lost(self):
        pipe = Pipeline(Profile(fps=10))
        pipe.p.smoothing.enabled = False
        pipe.raw_track_states[1] = [
            (10, states.GROUP_INTERACTION), (11, states.GROUP_INTERACTION),
            (20, states.GROUP_INTERACTION), (21, states.WORKING),
        ]
        self.assertEqual(pipe.events_df()[["start_s", "end_s"]].values.tolist(),
                         [[1.0, 1.2], [2.0, 2.1]])

    def test_dashboard_empty_state_and_seek_offset(self):
        profile = Profile(ppe=PPEConfig(enabled=True), fps=10)
        pipe = Pipeline(profile)
        empty = pipe.ppe_timeline_df()
        self.assertIn("No tracked people", safety_dashboard(empty, pipe.events_df(), 0, str))
        pipe.ppe_segments[3] = [[105, 120, ppe.MISSING, ppe.WORN]]
        timeline = pipe.ppe_timeline_df()
        dashboard = safety_dashboard(timeline, pipe.events_df(timeline), 10, str)
        self.assertIn('data-t="0.500"', dashboard)
        self.assertIn("Helmet missing", dashboard)


if __name__ == "__main__":
    unittest.main()
