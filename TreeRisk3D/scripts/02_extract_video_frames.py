import argparse
from pathlib import Path

import cv2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_frames", type=int, default=300)
    args = ap.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(int(round(source_fps / max(args.fps, 1e-6))), 1)
    saved = 0
    index = 0
    while saved < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if index % frame_step == 0:
            out_path = out_dir / f"frame_{saved:05d}.png"
            cv2.imwrite(str(out_path), frame)
            saved += 1
        index += 1
    cap.release()
    print(f"Saved {saved} frames to {out_dir}")
