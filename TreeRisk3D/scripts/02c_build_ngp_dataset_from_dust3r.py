import argparse
import json
import math
import shutil
from pathlib import Path

from PIL import Image
import numpy as np


def flatten_focal(value):
    if isinstance(value, list):
        if not value:
            return 0.0
        return float(value[0])
    return float(value)


def normalize_poses(poses, target_radius=4.0):
    poses = np.asarray(poses, dtype=np.float32)
    centers = poses[:, :3, 3]
    center_mean = centers.mean(axis=0, keepdims=True)
    centers = centers - center_mean
    poses[:, :3, 3] = centers

    radii = np.linalg.norm(centers, axis=1)
    max_radius = float(radii.max()) if len(radii) else 1.0
    scale = target_radius / max(max_radius, 1e-6)
    poses[:, :3, 3] *= scale
    return poses, center_mean.squeeze(0).tolist(), scale


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dust3r_poses_json", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--aabb_scale", type=int, default=4)
    ap.add_argument("--target_radius", type=float, default=4.0)
    args = ap.parse_args()

    poses_path = Path(args.dust3r_poses_json)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_images = out_dir / "images"

    payload = json.loads(poses_path.read_text(encoding="utf-8"))
    image_paths = [Path(p) for p in payload["image_paths"]]
    poses = payload["poses"]
    focals = [flatten_focal(f) for f in payload["focals"]]

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_images.mkdir(parents=True, exist_ok=True)

    matrices, center_mean, scale = normalize_poses(poses, target_radius=args.target_radius)
    frames = []
    widths = []
    heights = []
    focal_x_values = []
    focal_y_values = []

    for image_path, matrix, focal in zip(image_paths, matrices, focals):
        src = images_dir / image_path.name if not image_path.exists() else image_path
        dst = out_images / src.name
        shutil.copy2(src, dst)

        with Image.open(dst) as im:
            width, height = im.size

        fl_x = float(focal)
        fl_y = float(focal)
        cx = width / 2.0
        cy = height / 2.0
        widths.append(width)
        heights.append(height)
        focal_x_values.append(fl_x)
        focal_y_values.append(fl_y)

        frames.append(
            {
                "file_path": f"images/{dst.name}",
                "transform_matrix": matrix.tolist(),
                "fl_x": fl_x,
                "fl_y": fl_y,
                "cx": cx,
                "cy": cy,
                "w": width,
                "h": height,
            }
        )

    w0 = float(widths[0])
    h0 = float(heights[0])
    fl0 = float(focal_x_values[0])
    camera_angle_x = 2.0 * math.atan(w0 / (2.0 * fl0))
    camera_angle_y = 2.0 * math.atan(h0 / (2.0 * focal_y_values[0]))

    out_payload = {
        "camera_angle_x": camera_angle_x,
        "camera_angle_y": camera_angle_y,
        "fl_x": focal_x_values[0],
        "fl_y": focal_y_values[0],
        "cx": w0 / 2.0,
        "cy": h0 / 2.0,
        "w": w0,
        "h": h0,
        "aabb_scale": args.aabb_scale,
        "frames": frames,
        "generator": "dust3r_to_instant_ngp",
        "normalization": {
            "subtracted_center": center_mean,
            "translation_scale": scale,
        },
    }
    (out_dir / "transforms.json").write_text(
        json.dumps(out_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved Instant-NGP dataset from DUSt3R: {out_dir}")
