import unittest

from app.tracking.final_cup_analysis import build_final_results


def record(frame, cup_id, state="confirmed", x=0):
    return {
        "frame_index": frame,
        "timestamp_seconds": frame / 21,
        "cup_id": cup_id,
        "bbox_xywh": [x, 100, 20, 30],
        "center_xy": [x + 10, 115],
        "visibility_state": "visible" if state == "confirmed" else "uncertain",
        "uncertainty_status": state,
        "identity_confidence": 0.9,
        "tracking_method": "test",
    }


class FinalCupAnalysisTests(unittest.TestCase):
    def test_resolves_ids_from_records_not_screen_order(self):
        records = [record(8, "CUP_C", x=200), record(8, "CUP_A", x=400), record(8, "CUP_B", x=100)]
        frame, cups = build_final_results(records, {"CUP_A": [{"ball_id": "BALL_001"}]})
        by_id = {cup["cup_id"]: cup for cup in cups}
        self.assertEqual(frame, 8)
        self.assertEqual(by_id["CUP_A"]["screen_position"]["center_xy"], [410, 115])
        self.assertEqual(by_id["CUP_B"]["screen_position"]["center_xy"], [110, 115])
        self.assertEqual(by_id["CUP_A"]["associated_balls"][0]["ball_id"], "BALL_001")

    def test_uncertain_final_record_does_not_fall_back_to_old_confirmed_position(self):
        records = [record(7, "CUP_A", x=50), record(8, "CUP_A", state="uncertain", x=90)]
        _, cups = build_final_results(records, {})
        cup_a = next(cup for cup in cups if cup["cup_id"] == "CUP_A")
        self.assertEqual(cup_a["result_status"], "UNCERTAIN")
        self.assertNotIn("screen_position", cup_a)

    def test_missing_cup_at_final_frame_is_unavailable(self):
        _, cups = build_final_results([record(8, "CUP_A"), record(8, "CUP_B")], {})
        cup_c = next(cup for cup in cups if cup["cup_id"] == "CUP_C")
        self.assertEqual(cup_c["result_status"], "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
