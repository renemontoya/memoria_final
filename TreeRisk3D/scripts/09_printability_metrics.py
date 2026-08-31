import argparse
import json
from pathlib import Path

import trimesh


def connected_components_count(mesh):
    try:
        return int(len(mesh.split(only_watertight=False)))
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    if mesh is None or mesh.is_empty:
        raise SystemExit(f"Failed to load mesh: {args.mesh}")

    payload = {
        "mesh": str(Path(args.mesh).resolve()),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number) if mesh.euler_number is not None else None,
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "components": connected_components_count(mesh),
        "direct_printability_proxy": bool(mesh.is_watertight and mesh.is_winding_consistent),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved printability metrics: {out_path}")
