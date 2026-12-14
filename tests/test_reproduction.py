import tempfile
import unittest
from pathlib import Path

import numpy as np

from cgmr.common import Processor, REPO, output_root
from cgmr.verify import check
from replication.integrity import publish
from replication.minutiae_restoration import ablation_supervision, image_points, nist_points
from replication.sd302 import histogram_metrics
from replication.sd302b import build_cohort


class FakeNBIS:
    hashes = {"mindtct": "test", "bozorth3": "test"}

    def extract(self, image, destination):
        publish(destination / "template.xyt", b"2 3 90 80\n")


class ReproductionTests(unittest.TestCase):
    def test_result_check_rejects_wrong_units_and_nonfinite_values(self):
        check(18.24121, 18.24, "FRR percent")
        with self.assertRaises(ValueError):
            check(0.1824121, 18.24, "fraction supplied as percent")
        with self.assertRaises(ValueError):
            check(float("nan"), 18.24, "nonfinite")

    def test_outputs_cannot_be_inside_checkout_or_overlap_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            external = Path(directory)
            with self.assertRaises(ValueError):
                output_root(REPO / "outputs", [])
            with self.assertRaises(ValueError):
                output_root(external, [external / "input"])
            self.assertEqual(output_root(external / "out", [external / "input"]), external / "out")

    def test_template_resume_verifies_input_and_existing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "template.xyt"
            processor = Processor("raw", REPO / "models", REPO / "third_party/flare", "cpu")
            image = np.ones((16, 16), dtype=np.float32)
            self.assertEqual(processor.extract(image, path, FakeNBIS()), 1)
            self.assertEqual(processor.extract(image, path, FakeNBIS()), 1)
            changed = image.copy()
            changed[0, 0] = 0
            with self.assertRaises(ValueError):
                processor.extract(changed, path, FakeNBIS())
            path.write_text("2 3 90 81\n")
            with self.assertRaises(ValueError):
                processor.extract(image, path, FakeNBIS())

    def test_nbis_image_coordinate_round_trip(self):
        points = np.array([[12, 30, 359, 85], [4, 10, 180, 60]], dtype=np.int64)
        np.testing.assert_array_equal(nist_points(image_points(points, (64, 48)), (64, 48)), points)

    def test_consensus_and_reference_arms_have_same_full_grid_validity(self):
        confirmed = np.array([[12, 12, 30, 80]], dtype=np.float32)
        reference = np.array([[12, 12, 30, 80], [28, 28, 60, 80]], dtype=np.float32)
        c = ablation_supervision(confirmed, reference, (48, 48), "consensus_full", (32, 40))
        d = ablation_supervision(confirmed, reference, (48, 48), "reference_full", (32, 40))
        np.testing.assert_array_equal(c["valid"], d["valid"])
        self.assertGreater(int(d["positive"].sum()), int(c["positive"].sum()))
        self.assertGreater(int(c["valid"].sum()), int(c["positive"].sum()))

    def test_sd302_errata_changes_labels_without_changing_pixels(self):
        galleries = [{"subject": s, "finger": f, "record": f"{s}_{f}"}
                     for s in ("00002420", "00002534") for f in (1, 6)]
        queries = [{"subject": s, "finger": f, "record": f"{s}_{f}", "device": device,
                    "path": f"external/{s}_{f}.png"}
                   for s, device in (("00002420", "R"), ("00002534", "S")) for f in (1, 6)]
        probes, _, excluded = build_cohort(galleries, queries)
        self.assertEqual(len(excluded), 2)
        self.assertEqual([p["finger"] for p in probes], [6, 1])
        self.assertEqual([p["path"] for p in probes], [p["path"] for p in queries[:2]])

    def test_sd302_ties_are_pessimistic_and_failures_remain_denominators(self):
        scores = np.array([[20, 20], [0, 0]], dtype=np.int32)
        result = histogram_metrics(scores, np.array([12, 0]), np.array([12, 12]),
                                   np.array([0, 1]), np.array([0, 0]), np.ones((2, 1)), 0.1)
        self.assertEqual(float(result["rank"]["rank_1"][0]), 0.0)
        self.assertTrue(np.all(result["frr"] >= 0.5))


if __name__ == "__main__":
    unittest.main()
