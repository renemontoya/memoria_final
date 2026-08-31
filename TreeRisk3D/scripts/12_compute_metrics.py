import argparse
import json
from pathlib import Path
import numpy as np
import open3d as o3d
import copy

def load_and_sample(path, num_points=100000):
    try:
        pcd = o3d.io.read_point_cloud(str(path))
        if pcd.is_empty():
            mesh = o3d.io.read_triangle_mesh(str(path))
            if mesh.is_empty():
                raise ValueError("Archivo vacio o no soportado.")
            pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        else:
            if len(pcd.points) > num_points:
                pcd = pcd.random_down_sample(num_points / len(pcd.points))
        return pcd
    except Exception as e:
        print(f"Error cargando {path}: {e}")
        return None

def normalize_scale(pcd):
    pcd_norm = copy.deepcopy(pcd)
    center = pcd_norm.get_center()
    pcd_norm.translate(-center)
    max_bound = pcd_norm.get_max_bound()
    min_bound = pcd_norm.get_min_bound()
    scale = max(max_bound - min_bound)
    if scale > 0:
        pcd_norm.scale(1.0 / scale, center=(0, 0, 0))
    return pcd_norm

def compute_metrics(source, target):
    d_a_to_b = np.asarray(source.compute_point_cloud_distance(target))
    d_b_to_a = np.asarray(target.compute_point_cloud_distance(source))
    
    chamfer = float(d_a_to_b.mean() + d_b_to_a.mean())
    hausdorff = float(max(d_a_to_b.max(), d_b_to_a.max()))
    
    threshold = 0.01 
    precision = float((d_a_to_b < threshold).mean())
    recall = float((d_b_to_a < threshold).mean())
    fscore = 0.0
    if precision + recall > 0:
        fscore = float(2 * precision * recall / (precision + recall))
        
    return chamfer, hausdorff, fscore, precision, recall

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    pred = load_and_sample(args.pred)
    gt = load_and_sample(args.gt)
    
    if pred is None or gt is None:
        raise ValueError("Could not load pred or gt")

    pred = normalize_scale(pred)
    gt = normalize_scale(gt)
    
    chamfer, hausdorff, fscore, precision, recall = compute_metrics(pred, gt)
    
    payload = {
        "chamfer_distance": chamfer,
        "hausdorff_distance": hausdorff,
        "f_score": fscore,
        "precision": precision,
        "recall": recall
    }
    
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved metrics: {out_path}")
