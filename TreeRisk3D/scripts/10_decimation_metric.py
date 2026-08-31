import argparse
import json
from pathlib import Path

import open3d as o3d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--target_reduction", type=float, default=0.5)
    ap.add_argument("--out_mesh", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    if mesh.is_empty():
        raise SystemExit(f"Failed to read mesh: {args.mesh}")

    initial_faces = len(mesh.triangles)
    target_faces = max(int(initial_faces * (1.0 - args.target_reduction)), 4)
    simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
    o3d.io.write_triangle_mesh(args.out_mesh, simplified)

    payload = {
        "input_mesh": str(Path(args.mesh).resolve()),
        "output_mesh": str(Path(args.out_mesh).resolve()),
        "initial_faces": initial_faces,
        "target_faces": target_faces,
        "output_faces": len(simplified.triangles),
        "decimation_percent": 100.0 * (1.0 - len(simplified.triangles) / max(initial_faces, 1)),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved decimation metrics: {out_path}")
