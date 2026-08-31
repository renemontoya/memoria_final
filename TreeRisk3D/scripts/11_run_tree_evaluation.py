import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(" ".join(str(c) for c in cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_points", required=True)
    ap.add_argument("--gt_points", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.01)
    ap.add_argument("--target_reduction", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = out_dir / "geometry_metrics.json"
    print_json = out_dir / "printability_metrics.json"
    decimated_mesh = out_dir / "decimated_mesh.obj"
    decimation_json = out_dir / "decimation_metrics.json"

    run([
        sys.executable,
        str(Path(__file__).with_name("08_compute_metrics.py")),
        "--pred_points", args.pred_points,
        "--gt_points", args.gt_points,
        "--threshold", str(args.threshold),
        "--out_json", str(metrics_json),
    ])
    run([
        sys.executable,
        str(Path(__file__).with_name("09_printability_metrics.py")),
        "--mesh", args.mesh,
        "--out_json", str(print_json),
    ])
    run([
        sys.executable,
        str(Path(__file__).with_name("10_decimation_metric.py")),
        "--mesh", args.mesh,
        "--target_reduction", str(args.target_reduction),
        "--out_mesh", str(decimated_mesh),
        "--out_json", str(decimation_json),
    ])

    summary = {
        "geometry_metrics": str(metrics_json),
        "printability_metrics": str(print_json),
        "decimation_metrics": str(decimation_json),
        "decimated_mesh": str(decimated_mesh),
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary: {out_dir / 'evaluation_summary.json'}")
