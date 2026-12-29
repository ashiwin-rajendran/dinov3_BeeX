#!/usr/bin/env python3
"""Split evaluate_raw_student.py scores by how much structure each frame has, to separate plain water from objects.

    python3 structure_breakdown.py \
        --eval-dir checkpoints_raw_imx477_512_mixed/val_eval/val checkpoints_raw_imx477_512_gpu/val_eval/beex_720p_e20 \
        --output-dir structure_breakdown/beex_720p

Every evaluation must have scored the same frames (same --image-dir and --max-images). The structure score is the
mean gradient magnitude of the blurred grayscale frame: plain water is smooth, objects and seabed have edges. Frames
are split into quintiles of that score, and each quintile gets a sheet of sample frames to check what it holds.
"""

import argparse
import csv
import json
import re
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageFilter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BUCKETS = 5
SCORE_WIDTH = 320
SHEET_FRAMES = 8


def structure_score(frame: str, image_dir: Path) -> float:
    image = Image.open(image_dir / frame).convert("L")
    image = image.resize((SCORE_WIDTH, round(image.height * SCORE_WIDTH / image.width)), Image.BILINEAR)
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    grad_y, grad_x = np.gradient(pixels)
    return float(np.hypot(grad_x, grad_y).mean())


def load_eval(folder: Path):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "per_frame.csv").open(newline="") as handle:
        losses = {row["frame"]: float(row["raw_mse"]) + float(row["raw_cos"]) for row in csv.DictReader(handle)}
    checkpoint = Path(summary["checkpoint"])
    epoch = re.search(r"epoch(\d+)", checkpoint.name)
    name = f"{checkpoint.parent.name} e{int(epoch.group(1))}" if epoch else checkpoint.stem
    return name, summary["image_dir"], losses


def draw_sheet(path: Path, title: str, frames: list, image_dir: Path, scores: dict, evals: list):
    columns = SHEET_FRAMES // 2
    figure, axes = plt.subplots(2, columns, figsize=(4 * columns, 6))
    for axis in axes.flat:
        axis.axis("off")
    for axis, frame in zip(axes.flat, frames):
        axis.imshow(Image.open(image_dir / frame).convert("RGB"))
        losses = " / ".join(f"{losses[frame]:.3f}" for _, _, losses in evals)
        axis.set_title(f"{frame.split('/')[0][-28:]}\nstructure {scores[frame]:.2f}  loss {losses}", fontsize=8)
    figure.suptitle(f"{title}\nloss: {' / '.join(name for name, _, _ in evals)}", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", type=Path, nargs="+", required=True, help="evaluate_raw_student.py outputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, default=None, help="Default: the image_dir in summary.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    evals = [load_eval(folder) for folder in args.eval_dir]
    if len({image_dir for _, image_dir, _ in evals}) > 1:
        raise ValueError(f"The evaluations used different image dirs: {sorted({d for _, d, _ in evals})}")
    if len({frozenset(losses) for _, _, losses in evals}) > 1:
        raise ValueError("The evaluations scored different frames; use the same --image-dir and --max-images")
    image_dir = args.image_dir or Path(evals[0][1])
    frames = sorted(evals[0][2])

    with Pool(args.workers) as pool:
        scores = dict(zip(frames, pool.map(partial(structure_score, image_dir=image_dir), frames, chunksize=16)))
    values = np.array([scores[frame] for frame in frames])
    edges = np.quantile(values, np.linspace(0, 1, BUCKETS + 1)[1:-1])
    buckets = {frame: int(np.searchsorted(edges, scores[frame], side="right")) for frame in frames}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = [name for name, _, _ in evals]
    with (args.output_dir / "structure_per_frame.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "structure", "bucket", *names])
        for frame in frames:
            writer.writerow([frame, f"{scores[frame]:.4f}", buckets[frame] + 1,
                             *(f"{losses[frame]:.6f}" for _, _, losses in evals)])

    def row(label, members):
        cells = "".join(f"{np.mean([losses[f] for f in members]):>12.4f}" for _, _, losses in evals)
        return f"{label:<44}{len(members):>7}{cells}"

    header = f"{'':<44}{'frames':>7}" + "".join(f"{f'[{i + 1}]':>12}" for i in range(len(evals)))
    lines = [f"[{i + 1}] {name}" for i, name in enumerate(names)]
    lines += ["", "Mean loss by structure quintile (1 = smoothest, plain water; 5 = most edges)", header]
    for bucket in range(BUCKETS):
        members = [frame for frame in frames if buckets[frame] == bucket]
        low, high = min(scores[f] for f in members), max(scores[f] for f in members)
        lines.append(row(f"{bucket + 1}  structure {low:.2f}-{high:.2f}", members))
        picks = [members[i] for i in np.linspace(0, len(members) - 1, min(SHEET_FRAMES, len(members))).round()
                 .astype(int)] if len(members) > 1 else members
        picks = sorted(picks, key=scores.get)
        draw_sheet(args.output_dir / f"quintile_{bucket + 1}.png", f"Quintile {bucket + 1}: structure {low:.2f}-"
                   f"{high:.2f}", picks, image_dir, scores, evals)
    lines.append(row("all", frames))
    lines += ["", "Mean loss by recording (median structure in brackets)", header]
    for recording in sorted({frame.split("/")[0] for frame in frames}):
        members = [frame for frame in frames if frame.split("/")[0] == recording]
        lines.append(row(f"{recording[-34:]} ({np.median([scores[f] for f in members]):.2f})", members))
    report = "\n".join(lines)
    print(report)
    (args.output_dir / "report.txt").write_text(report + "\n")
    print(f"\nResults: {args.output_dir}")


if __name__ == "__main__":
    main()
