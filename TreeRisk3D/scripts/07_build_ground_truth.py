import argparse
import json
from pathlib import Path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree_dir", required=True)
    ap.add_argument("--video_frames_dir", required=True)
    ap.add_argument("--ground_truth_method", default="colmap_dense")
    ap.add_argument("--reference_model", default="")
    args = ap.parse_args()

    tree_dir = Path(args.tree_dir)
    payload = {
        "tree_dir": str(tree_dir.resolve()),
        "video_frames_dir": str(Path(args.video_frames_dir).resolve()),
        "ground_truth_method": args.ground_truth_method,
        "reference_model": args.reference_model,
    }
    out_path = tree_dir / "ground_truth_plan.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved ground-truth plan: {out_path}")
