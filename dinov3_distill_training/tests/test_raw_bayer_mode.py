"""Run from dinov3_distill_training/: python3 -m unittest tests.test_raw_bayer_mode"""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_distillation_mobilevit as trainer

STATS = {"student_mean": (0.2, 0.4, 0.4, 0.2), "student_std": (0.05, 0.06, 0.06, 0.06)}


class StubTeacher(torch.nn.Module):
    """Stands in for DINOv3 ViT-L/16: 1024 features per 16x16 patch."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward_features(self, images):
        patches = F.pixel_unshuffle(images, 16).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": patches.repeat(1, 1, 2)[..., :1024] * self.scale}


def write_frame(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def dataset(folder, image_size=64, profile=None):
    return trainer.LiveAugmentationDataset(str(folder), image_size=image_size, input_mode="raw_bayer",
                                           sensor_profile=profile or trainer.load_profile("imx678"))


class RawBayerModeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        torch.manual_seed(0)

    def test_teacher_and_student_see_the_same_crop_and_flip(self):
        rng = np.random.default_rng(0)
        coarse = rng.integers(20, 200, (9, 16, 1), dtype=np.uint8).repeat(3, axis=2)
        write_frame(self.folder / "frames/a.png", np.asarray(Image.fromarray(coarse).resize((320, 180), 0)))
        views = dataset(self.folder / "frames")
        for _ in range(20):
            teacher, student = views[0]
            self.assertEqual((teacher.shape, student.shape), ((3, 64, 64), (4, 64, 64)))
            pair = torch.stack([teacher[1].flatten(), student[1].flatten()])
            self.assertGreater(torch.corrcoef(pair)[0, 1].item(), 0.9)

    def test_flip_keeps_red_on_the_red_plane(self):
        pixels = np.zeros((180, 320, 3), dtype=np.uint8)
        pixels[..., 0] = 200
        write_frame(self.folder / "frames/red.png", pixels)
        for _ in range(10):
            red, green_red, green_blue, blue = dataset(self.folder / "frames")[0][1].mean(dim=(1, 2))
            self.assertGreater(red.item(), 1.5 * max(green_red.item(), green_blue.item(), blue.item()))

    def test_a_frame_size_too_small_for_real_bayer_planes_is_refused(self):
        write_frame(self.folder / "frames/small.png", np.zeros((1080, 1920, 3), dtype=np.uint8))
        small = replace(trainer.load_profile("imx678"), frame_size=[1280, 720])
        with self.assertRaisesRegex(ValueError, "at least 1024"):
            dataset(self.folder / "frames", image_size=512, profile=small)[0]

    def test_every_frame_size_gives_the_same_student_input(self):
        rng = np.random.default_rng(0)
        coarse = Image.fromarray(rng.integers(20, 200, (9, 16, 3), dtype=np.uint8))
        for name, size in (("720p", (1280, 720)), ("1080p", (1920, 1080)), ("small", (400, 300))):
            write_frame(self.folder / name / "a.png", np.asarray(coarse.resize(size, Image.BILINEAR)))
        profile = replace(trainer.load_profile("imx678"), frame_size=[640, 360])
        views = {}
        for name in ("720p", "1080p", "small"):
            torch.manual_seed(5)
            views[name] = dataset(self.folder / name, profile=profile)[0][1]
        for name in ("720p", "small"):
            pair = torch.stack([views[name].flatten(), views["1080p"].flatten()])
            self.assertGreater(torch.corrcoef(pair)[0, 1].item(), 0.95, name)

    def test_rgb_weights_give_the_same_first_layer_on_equal_greens(self):
        colour = trainer.mobilevit_s_distill(image_size=(64, 64), in_channels=3)
        bayer = trainer.mobilevit_s_distill(image_size=(64, 64), in_channels=4)
        bayer.load_state_dict(trainer.adapt_first_conv(colour.state_dict(), 4), strict=True)
        images = torch.rand(1, 3, 64, 64)
        planes = images[:, [0, 1, 1, 2]]
        self.assertTrue(torch.allclose(colour.conv1[0](images), bayer.conv1[0](planes), atol=1e-5))

    def test_raw_mode_needs_a_profile_and_stats(self):
        weights = self.folder / "teacher.pth"
        torch.save(StubTeacher().state_dict(), weights)
        base = dict(image_dir=str(self.folder), weights_path=str(weights), dinov3_repo=str(self.folder), image_size=64)
        with self.assertRaisesRegex(ValueError, "sensor_profile must be set"):
            trainer.live_distillation(**base, input_mode="raw_bayer", **STATS)
        with self.assertRaisesRegex(ValueError, "sensor_profile must be set"):
            trainer.live_distillation(**base, input_mode="rgb", sensor_profile="imx678")
        with self.assertRaisesRegex(ValueError, "needs student_mean"):
            trainer.live_distillation(**base, input_mode="raw_bayer", sensor_profile="imx678")

    def test_train_save_and_resume(self):
        rng = np.random.default_rng(0)
        for index in range(5):
            write_frame(self.folder / f"frames/{index}.png", rng.integers(0, 255, (180, 320, 3), dtype=np.uint8))
        weights = self.folder / "teacher.pth"
        torch.save(StubTeacher().state_dict(), weights)
        run = dict(image_dir=str(self.folder / "frames"), weights_path=str(weights), dinov3_repo=str(self.folder),
                   checkpoint_dir=str(self.folder / "run"), image_size=64, batch_size=2, checkpoint_every=1,
                   input_mode="raw_bayer", sensor_profile="imx678", **STATS)
        with mock.patch.object(trainer.torch.hub, "load", lambda *_, **__: StubTeacher()):
            trainer.live_distillation(**run, epochs=1)
            trainer.live_distillation(**run, epochs=2, resume_from="auto")
            with self.assertRaisesRegex(ValueError, "do not fill one batch of 8"):
                trainer.live_distillation(**{**run, "batch_size": 8}, epochs=3, resume_from="auto")
            with self.assertRaisesRegex(ValueError, "preprocessing contract"):
                trainer.live_distillation(**{**run, "student_mean": (0.3, 0.4, 0.4, 0.2)}, epochs=3, resume_from="auto")
        resolved = json.loads((self.folder / "run/training_config_resolved.json").read_text())
        self.assertEqual(resolved["runtime"]["dataloader_batches"], 2)  # the fifth frame's batch of one is dropped
        saved = torch.load(trainer.get_latest_checkpoint(run["checkpoint_dir"]), weights_only=False)
        self.assertEqual((saved["epoch"], saved["in_channels"], saved["input_mode"]), (2, 4, "raw_bayer"))
        self.assertEqual(saved["sensor_profile"]["black_level"], 200)
        self.assertEqual(saved["model_type"], "mobilevit_distill_raw_bayer")
        self.assertEqual(saved["spatial_mask_config"]["mode"], "none")
        exported = torch.jit.load(str(self.folder / "run/student_mobilevit_2M_dinov3_epoch0002.pt"))
        self.assertEqual(exported(torch.rand(1, 4, 64, 64)).shape, (1, 4, 4, 1024))

        changed = replace(trainer.load_profile("imx678"), black_level=201)
        with mock.patch.object(trainer.torch.hub, "load", lambda *_, **__: StubTeacher()), \
                mock.patch.object(trainer, "load_profile", lambda _: changed):
            with self.assertRaisesRegex(ValueError, "preprocessing contract"):
                trainer.live_distillation(**run, epochs=3, resume_from="auto")

    def test_rgb_checkpoint_starts_a_bayer_student(self):
        colour = trainer.mobilevit_s_distill(image_size=(64, 64), in_channels=3)
        path = self.folder / "rgb.pth"
        torch.save({"model_state_dict": colour.state_dict()}, path)
        bayer = trainer.mobilevit_s_distill(image_size=(64, 64), in_channels=4)
        trainer.load_initial_student_weights(str(path), bayer)
        self.assertTrue(torch.equal(bayer.conv2[0].weight, colour.conv2[0].weight))
        self.assertTrue(torch.equal(bayer.conv1[0].weight[:, 0], colour.conv1[0].weight[:, 0]))


if __name__ == "__main__":
    unittest.main()
