import argparse
import json
import math
import shutil
from pathlib import Path


def normalize(v):
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0:
        return [0.0, 0.0, 0.0]
    return [x / norm for x in v]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def look_at_matrix(eye, target=(0.0, 0.0, 0.0), world_up=(0.0, 0.0, 1.0)):
    forward = normalize([target[i] - eye[i] for i in range(3)])
    right = normalize(cross(forward, world_up))
    if right == [0.0, 0.0, 0.0]:
        right = [1.0, 0.0, 0.0]
    up = normalize(cross(right, forward))
    return [
        [right[0], up[0], -forward[0], eye[0]],
        [right[1], up[1], -forward[1], eye[1]],
        [right[2], up[2], -forward[2], eye[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def angle_schedule(count):
    if count == 2:
        return [-20.0, 20.0]
    if count == 3:
        return [-30.0, 0.0, 30.0]
    if count == 4:
        return [-40.0, -10.0, 10.0, 40.0]
    step = 80.0 / max(1, count - 1)
    return [-40.0 + i * step for i in range(count)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--camera_angle_x", type=float, default=0.857)
    ap.add_argument("--radius", type=float, default=4.0)
    ap.add_argument("--height", type=float, default=0.2)
    ap.add_argument("--aabb_scale", type=int, default=4)
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_images = out_dir / "images"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_images.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in images_dir.iterdir() if p.is_file()])
    if len(images) < 2:
        raise SystemExit(f"Need at least 2 images in {images_dir}")

    frames = []
    for image_path, angle_deg in zip(images, angle_schedule(len(images))):
        dst = out_images / image_path.name
        shutil.copy2(image_path, dst)
        angle = math.radians(angle_deg)
        eye = [
            args.radius * math.sin(angle),
            -args.radius * math.cos(angle),
            args.height,
        ]
        frames.append(
            {
                "file_path": f"images/{dst.name}",
                "rotation": 0.0,
                "transform_matrix": look_at_matrix(eye),
                "meta": {"source_image": str(image_path.resolve()), "angle_deg": angle_deg},
            }
        )

    payload = {
        "camera_angle_x": args.camera_angle_x,
        "aabb_scale": args.aabb_scale,
        "frames": frames,
        "generator": "pseudo_poses_for_few_views",
        "notes": "Synthetic camera poses generated from 2-3 sparse tree images.",
    }
    (out_dir / "transforms.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved pseudo-pose dataset: {out_dir}")
