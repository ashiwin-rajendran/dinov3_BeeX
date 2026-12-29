#!/usr/bin/env python3
"""Score a raw_bayer student against the DINOv3 teacher on held-out frames, optionally beside an RGB student.

Every frame is used whole and unflipped, with one ISP and noise draw fixed by --seed and the frame's index, so runs
and checkpoints see identical inputs. The RGB student gets the teacher's colour view of the same frame. Losses are
the training ones: squared error summed over the 1024 features, and 1 - cosine, each averaged over the patch grid.

    python3 evaluate_raw_student.py \
        --checkpoint checkpoints_raw_imx477_512_gpu/student_mobilevit_2M_Dinov3_based_epoch0020.pth \
        --rgb-checkpoint checkpoints_RGB_512_from_448/student_mobilevit_2M_Dinov3_based_epoch0002.pth \
        --image-dir /workspace/home/beex-dgx/DATASETS/RAW_RGB_FRAMES/frames/val \
        --teacher-weights ../weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --dinov3-repo ../dinov3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from live_distillation_mobilevit import TEACHER_MEAN, TEACHER_STD, mobilevit_s_distill
from raw_unprocessing import SensorProfile
from visualize_distillation_training import (
    checkpoint_metadata,
    load_teacher,
    project_rgb,
    raw_bayer_views,
    show_image,
    teacher_pca_basis,
    to_u8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="raw_bayer student .pth")
    parser.add_argument("--rgb-checkpoint", default="", help="Optional rgb student .pth, scored on the colour view")
    parser.add_argument("--image-dir", required=True, help="Held-out frames; searched recursively for jpg and png")
    parser.add_argument("--teacher-weights", required=True)
    parser.add_argument("--dinov3-repo", required=True)
    parser.add_argument("--output-dir", default="", help="Default: CHECKPOINT_DIR/val_eval/PARENT_NAME_IMAGE_DIR_NAME")
    parser.add_argument("--max-images", type=int, default=0, help="0 scores every frame; else an evenly spaced subset")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--visuals", type=int, default=8, help="Evenly spaced frames drawn as comparison figures")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="", help="Default: cuda when available, otherwise cpu")
    parser.add_argument("--frame-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="For a checkpoint saved without a frame_size: resize every frame to this first")
    args = parser.parse_args()
    if args.frame_size and not all(value > 0 and value % 2 == 0 for value in args.frame_size):
        parser.error("--frame-size needs two even positive numbers")
    return args


class HeldOutFrames(Dataset):
    """Colour view and raw planes of each frame, the raw from a draw fixed by seed + index."""

    def __init__(self, paths: list, profile: SensorProfile, image_size: int, seed: int):
        self.paths, self.profile, self.image_size, self.seed = paths, profile, image_size, seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            teacher, planes = raw_bayer_views(image, self.profile, self.image_size, self.seed + index)
        return teacher, planes, index


def frame_paths(image_dir: Path, max_images: int) -> list:
    paths = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise FileNotFoundError(f"No jpg or png frames under {image_dir}")
    if 0 < max_images < len(paths):
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, max_images).round().astype(int)]
    return paths


def load_student(path: Path, input_mode: str, image_size: int, device: torch.device):
    """The student and its (mean, std), refusing a checkpoint of another input mode or size."""
    ckpt = checkpoint_metadata(path)
    if ckpt.get("input_mode", "rgb") != input_mode:
        raise ValueError(f"{path} is input_mode {ckpt.get('input_mode', 'rgb')}, expected {input_mode}")
    if image_size and int(ckpt["train_img_size"]) != image_size:
        raise ValueError(f"{path} was trained at {ckpt['train_img_size']}, the raw student at {image_size}")
    model = mobilevit_s_distill(
        image_size=(int(ckpt["train_img_size"]),) * 2, in_channels=int(ckpt.get("in_channels", 3)))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    norm = ckpt["student_normalization"]
    return model.to(device).eval(), ckpt, (list(norm["mean"]), list(norm["std"]))


def patch_losses(student: torch.Tensor, teacher: torch.Tensor) -> dict:
    """Per image, over the grid: the training MSE and cosine losses, and the cosine's 10th percentile."""
    cosine = F.cosine_similarity(student, teacher, dim=-1).flatten(1)
    mse = (student - teacher).square().sum(dim=-1).flatten(1).mean(dim=1)
    return {"mse": mse, "cos": (1.0 - cosine).mean(dim=1), "cosine_p10": cosine.quantile(0.10, dim=1)}


def summarise(rows: list, prefix: str) -> dict:
    total = np.array([row[f"{prefix}_mse"] + row[f"{prefix}_cos"] for row in rows])
    return {
        "loss": float(total.mean()),
        "mse": float(np.mean([row[f"{prefix}_mse"] for row in rows])),
        "cos": float(np.mean([row[f"{prefix}_cos"] for row in rows])),
        "cosine_p10_mean": float(np.mean([row[f"{prefix}_cosine_p10"] for row in rows])),
        "loss_p50": float(np.percentile(total, 50)),
        "loss_p90": float(np.percentile(total, 90)),
        "worst_frames": [rows[i]["frame"] for i in np.argsort(-total)[:5]],
    }


def draw_frame(path: Path, frame: str, colour: torch.Tensor, planes: torch.Tensor, grids: dict):
    """Input, the teacher's PCA colours, and each student's in the teacher's basis with its per-patch cosine."""
    teacher = grids["teacher"][None]
    valid = torch.ones(teacher.shape[1:3], dtype=torch.bool)
    center, basis = teacher_pca_basis(teacher, valid)
    teacher_rgb, bounds = project_rgb(teacher, center, basis, valid)
    students = [name for name in ("raw", "rgb") if name in grids]
    fig, axes = plt.subplots(2, 2 + len(students), figsize=(5 * (2 + len(students)), 10))
    show_image(axes[0, 0], to_u8(colour.permute(1, 2, 0).numpy()), "teacher / RGB student input")
    show_image(axes[1, 0], to_u8(planes[1].numpy()), "raw student input: Gr plane (sqrt)", cmap="gray")
    show_image(axes[0, 1], teacher_rgb, "teacher patch PCA")
    axes[1, 1].axis("off")
    for column, name in enumerate(students, start=2):
        student = grids[name][None]
        student_rgb, _ = project_rgb(student, center, basis, valid, bounds=bounds)
        cosine = F.cosine_similarity(student, teacher, dim=-1)[0].numpy()
        show_image(axes[0, column], student_rgb, f"{name} student PCA (teacher basis)")
        artist = show_image(axes[1, column], cosine, f"{name} cosine, mean {cosine.mean():.3f}", "viridis", 0, 1)
        fig.colorbar(artist, ax=axes[1, column], fraction=0.046)
    fig.suptitle(frame)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw_histogram(path: Path, rows: list, students: list):
    fig, axis = plt.subplots(figsize=(8, 5))
    for name in students:
        total = [row[f"{name}_mse"] + row[f"{name}_cos"] for row in rows]
        axis.hist(total, bins=50, alpha=0.6, label=f"{name} student, mean {np.mean(total):.4f}")
    axis.set_xlabel("per-frame loss (MSE + cosine, as training)")
    axis.set_ylabel("frames")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    image_dir = Path(args.image_dir).expanduser().resolve()
    output_dir = (Path(args.output_dir).expanduser().resolve() if args.output_dir
                  else checkpoint.parent / "val_eval" / f"{image_dir.parent.name}_{image_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"

    raw_model, raw_ckpt, (raw_mean, raw_std) = load_student(checkpoint, "raw_bayer", 0, device)
    image_size = int(raw_ckpt["train_img_size"])
    profile = SensorProfile(**raw_ckpt["sensor_profile"])
    if args.frame_size:
        if profile.frame_size is not None and list(args.frame_size) != list(profile.frame_size):
            raise ValueError(f"{checkpoint} was trained at frame_size {profile.frame_size}; drop --frame-size")
        profile = replace(profile, frame_size=list(args.frame_size))
    students = {"raw": (raw_model, raw_mean, raw_std)}
    if args.rgb_checkpoint:
        rgb_model, _, (rgb_mean, rgb_std) = load_student(
            Path(args.rgb_checkpoint).expanduser().resolve(), "rgb", image_size, device)
        students["rgb"] = (rgb_model, rgb_mean, rgb_std)
    teacher = load_teacher(Path(args.dinov3_repo).expanduser().resolve(),
                           Path(args.teacher_weights).expanduser().resolve(), device)

    paths = frame_paths(image_dir, args.max_images)
    print(f"Device {device}; {len(paths)} frames at {image_size}; sensor {profile.sensor} ({profile.fingerprint()})")
    count = min(args.visuals, len(paths))
    drawn = set(np.linspace(0, len(paths) - 1, count).round().astype(int).tolist()) if count > 0 else set()
    loader = DataLoader(HeldOutFrames(paths, profile, image_size, args.seed), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=amp)

    rows = []
    for done, (colour, planes, indices) in enumerate(loader, start=1):
        colour, planes = colour.to(device), planes.to(device)
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            tokens = teacher.forward_features(TF.normalize(colour, TEACHER_MEAN, TEACHER_STD))["x_norm_patchtokens"]
            side = int(math.isqrt(tokens.shape[1]))
            grids = {"teacher": F.normalize(tokens.float().reshape(len(colour), side, side, -1), dim=-1)}
            for name, (model, mean, std) in students.items():
                source = planes if name == "raw" else colour
                grids[name] = model.forward_distill(TF.normalize(source, mean, std)).float()
            losses = {name: patch_losses(grids[name], grids["teacher"]) for name in students}
        for position, index in enumerate(indices.tolist()):
            row = {"frame": str(paths[index].relative_to(image_dir))}
            for name in students:
                row.update({f"{name}_{key}": float(value[position]) for key, value in losses[name].items()})
            rows.append(row)
            if index in drawn:
                draw_frame(output_dir / f"frame_{index:05d}.png", row["frame"], colour[position].float().cpu(),
                           planes[position].float().cpu(), {k: v[position].cpu() for k, v in grids.items()})
        if done % 20 == 0 or done == len(loader):
            print(f"  {len(rows)}/{len(paths)} frames")

    with (output_dir / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw_histogram(output_dir / "loss_histogram.png", rows, list(students))
    summary = {
        "checkpoint": str(checkpoint),
        "checkpoint_train_loss": float(raw_ckpt.get("avg_loss", float("nan"))),
        "rgb_checkpoint": args.rgb_checkpoint or None,
        "image_dir": str(image_dir),
        "frames": len(rows),
        "image_size": image_size,
        "seed": args.seed,
        "sensor_profile": f"{profile.sensor} {profile.fingerprint()}",
        "unverified_profile_values": profile.unverified(),
        "note": "Raw inputs are unprocessed from the colour frames with the profile, not real sensor raw.",
        **{name: summarise(rows, name) for name in students},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in students:
        result = summary[name]
        print(f"{name:>4} student: loss {result['loss']:.4f} (mse {result['mse']:.4f}, cos {result['cos']:.4f}), "
              f"p90 {result['loss_p90']:.4f}, cosine p10 {result['cosine_p10_mean']:.3f}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
