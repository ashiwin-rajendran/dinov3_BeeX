"""Run from dinov3_distill_training/: python3 -m unittest tests.test_raw_eval"""

import csv
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_raw_student as evaluator
import live_distillation_mobilevit as trainer
import visualize_distillation_training as visualiser
from tests.test_raw_bayer_mode import StubTeacher, write_frame

SIZE = 64
PROFILE = trainer.load_profile("imx477")


def save_student(path, input_mode, profile=PROFILE):
    channels = 4 if input_mode == "raw_bayer" else 3
    torch.manual_seed(channels)
    model = trainer.mobilevit_s_distill(image_size=(SIZE, SIZE), in_channels=channels)
    torch.save({
        "epoch": 1,
        "avg_loss": 0.5,
        "model_state_dict": model.state_dict(),
        "input_mode": input_mode,
        "train_img_size": SIZE,
        "in_channels": channels,
        "student_normalization": {"mean": [0.3] * channels, "std": [0.1] * channels},
        "sensor_profile": asdict(profile) if input_mode == "raw_bayer" else None,
        "preprocessing_contract": "test",
    }, path)
    return path


class RawEvalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rng = np.random.default_rng(0)
        for name in ("recording_a/0001.png", "recording_a/0002.png", "recording_b/0001.jpg"):
            write_frame(self.root / "val" / name, rng.integers(0, 255, (2 * SIZE, 2 * SIZE + 32, 3), dtype=np.uint8))
        self.raw = save_student(self.root / "raw.pth", "raw_bayer")
        self.rgb = save_student(self.root / "rgb.pth", "rgb")

    def run_main(self, *extra, checkpoint=None):
        argv = ["evaluate_raw_student.py", "--checkpoint", str(checkpoint or self.raw),
                "--image-dir", str(self.root / "val"),
                "--teacher-weights", "unused", "--dinov3-repo", "unused", "--output-dir", str(self.root / "out"),
                "--num-workers", "0", "--batch-size", "2", "--device", "cpu", *extra]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(evaluator, "load_teacher", return_value=StubTeacher().eval()):
            evaluator.main()
        return json.loads((self.root / "out/summary.json").read_text())

    def test_views_are_fixed_by_the_seed(self):
        image = Image.open(next((self.root / "val").rglob("*.png")))
        first = visualiser.raw_bayer_views(image, PROFILE, SIZE, 3)
        again = visualiser.raw_bayer_views(image, PROFILE, SIZE, 3)
        other = visualiser.raw_bayer_views(image, PROFILE, SIZE, 4)
        self.assertEqual((first[0].shape, first[1].shape), ((3, SIZE, SIZE), (4, SIZE, SIZE)))
        self.assertTrue(torch.equal(first[1], again[1]))
        self.assertFalse(torch.equal(first[1], other[1]))
        self.assertTrue(torch.equal(first[0], other[0]))

    def test_small_frames_are_brought_to_the_frame_size(self):
        small = replace(PROFILE, frame_size=[256, 144])
        teacher, student = visualiser.raw_bayer_views(Image.new("RGB", (200, 100)), small, SIZE, 0)
        self.assertEqual((teacher.shape, student.shape), ((3, SIZE, SIZE), (4, SIZE, SIZE)))
        with self.assertRaisesRegex(ValueError, "at least 128"):
            visualiser.raw_bayer_views(Image.new("RGB", (400, 300)), replace(PROFILE, frame_size=[200, 100]), SIZE, 0)

    def test_visualiser_probe_for_a_raw_checkpoint(self):
        args = Namespace(seed=7, mask_threshold=3, mask_close_kernel=21)
        ckpt = visualiser.checkpoint_metadata(self.raw)
        probe = visualiser.prepare_probe(next((self.root / "val").rglob("*.png")), ckpt, args)
        self.assertEqual(tuple(probe["teacher"].shape), (1, 3, SIZE, SIZE))
        self.assertEqual(tuple(probe["student"].shape), (1, 4, SIZE, SIZE))
        self.assertEqual(probe["in_channels"], 4)
        self.assertEqual(len(probe["panels"]), 3)
        self.assertTrue(probe["pixel_support_mask"].all())

    def test_scores_both_students_on_every_frame(self):
        summary = self.run_main("--rgb-checkpoint", str(self.rgb), "--visuals", "2")
        self.assertEqual(summary["frames"], 3)
        for name in ("raw", "rgb"):
            self.assertAlmostEqual(summary[name]["loss"], summary[name]["mse"] + summary[name]["cos"], places=5)
            self.assertTrue(0.0 <= summary[name]["cos"] <= 2.0)
        with (self.root / "out/per_frame.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(sorted(row["frame"] for row in rows),
                         ["recording_a/0001.png", "recording_a/0002.png", "recording_b/0001.jpg"])
        self.assertEqual(len(list((self.root / "out").glob("frame_*.png"))), 2)
        self.assertTrue((self.root / "out/loss_histogram.png").is_file())

    def test_same_seed_gives_the_same_scores(self):
        first = self.run_main("--visuals", "0")["raw"]["loss"]
        second = self.run_main("--visuals", "0")["raw"]["loss"]
        self.assertEqual(first, second)

    def test_max_images_takes_an_evenly_spaced_subset(self):
        self.assertEqual(self.run_main("--max-images", "2", "--visuals", "0")["frames"], 2)

    def test_frame_size_is_only_for_checkpoints_saved_without_one(self):
        old = save_student(self.root / "old.pth", "raw_bayer", replace(PROFILE, frame_size=None))
        self.assertEqual(self.run_main("--visuals", "0", checkpoint=old)["frames"], 3)
        with self.assertRaisesRegex(ValueError, "at least 128"):
            self.run_main("--frame-size", "100", "100", "--visuals", "0", checkpoint=old)
        self.assertEqual(self.run_main("--frame-size", "256", "144", "--visuals", "0", checkpoint=old)["frames"], 3)
        self.assertEqual(self.run_main("--frame-size", "1920", "1080", "--visuals", "0")["frames"], 3)
        with self.assertRaisesRegex(ValueError, "trained at frame_size"):
            self.run_main("--frame-size", "256", "144", "--visuals", "0")

    def test_default_output_dir_names_the_parent_folder(self):
        argv = ["evaluate_raw_student.py", "--checkpoint", str(self.raw), "--image-dir", str(self.root / "val"),
                "--teacher-weights", "unused", "--dinov3-repo", "unused", "--num-workers", "0", "--visuals", "0",
                "--device", "cpu"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(evaluator, "load_teacher", return_value=StubTeacher().eval()):
            evaluator.main()
        self.assertTrue((self.root / "val_eval" / f"{self.root.name}_val" / "summary.json").is_file())

    def test_wrong_input_modes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "expected raw_bayer"):
            evaluator.load_student(self.rgb, "raw_bayer", 0, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "expected rgb"):
            evaluator.load_student(self.raw, "rgb", SIZE, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
