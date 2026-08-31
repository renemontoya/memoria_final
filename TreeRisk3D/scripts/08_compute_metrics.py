import argparse
import json
from pathlib import Path

import numpy as np


def load_points(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    raise SystemExit(f"Unsupported point format: {path}")


def pairwise_distances(a, b):
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(a2 + b2 - 2 * (a @ b.T), 0.0))


def chamfer(a, b):
    d = pairwise_distances(a, b)
    return float(d.min(axis=1).mean() + d.min(axis=0).mean())


def hausdorff(a, b):
    d = pairwise_distances(a, b)
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def fscore(a, b, threshold):
    d = pairwise_distances(a, b)
    precision = float((d.min(axis=1) < threshold).mean())
    recall = float((d.min(axis=0) < threshold).mean())
    if precision + recall == 0:
        return 0.0, precision, recall
    return float(2 * precision * recall / (precision + recall)), precision, recall


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_points", required=True)
    ap.add_argument("--gt_points", required=True)
    ap.add_argument("--threshold", type=float, default=0.01)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    pred = load_points(args.pred_points)
    gt = load_points(args.gt_points)
    score, precision, recall = fscore(pred, gt, args.threshold)
    payload = {
        "pred_points": str(Path(args.pred_points).resolve()),
        "gt_points": str(Path(args.gt_points).resolve()),
        "chamfer_distance": chamfer(pred, gt),
        "hausdorff_distance": hausdorff(pred, gt),
        "fscore": score,
        "precision": precision,
        "recall": recall,
        "threshold": args.threshold,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics: {out_path}")
