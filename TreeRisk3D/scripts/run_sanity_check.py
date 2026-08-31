import os
import subprocess
from pathlib import Path

def main():
    base_python = r"C:\Users\Arboc\miniconda3\envs\dust3r\python.exe"
    results_dir = r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales\thesis_results_autonomous_75186 [id=5894]"
    
    script_content = """
import open3d as o3d
import numpy as np
from pathlib import Path
from sklearn.neighbors import KDTree
import traceback

def compute_metrics(pcd_test, pcd_gt):
    points_test = np.asarray(pcd_test.points)
    points_gt = np.asarray(pcd_gt.points)
    
    tree_gt = KDTree(points_gt)
    distances_to_gt, _ = tree_gt.query(points_test, k=1)
    
    tree_test = KDTree(points_test)
    distances_to_test, _ = tree_test.query(points_gt, k=1)
    
    chamfer = np.mean(distances_to_gt) + np.mean(distances_to_test)
    hausdorff = max(np.max(distances_to_gt), np.max(distances_to_test))
    
    threshold = 0.5 
    precision = np.mean(distances_to_gt < threshold)
    recall = np.mean(distances_to_test < threshold)
    
    if precision + recall == 0:
        f_score = 0
    else:
        f_score = 2 * (precision * recall) / (precision + recall)
        
    return chamfer, hausdorff, f_score, precision, recall

gt_path = Path(r"C:\\Users\\Arboc\\Documents\\Memoria_Rene_Montoya\\TreeRisk3D\\resultados_finales\\thesis_results_autonomous_75186 [id=5894]\\model_colmap_gt\\colmap_mesh.ply")
if not gt_path.exists():
    gt_path = Path(r"C:\\Users\\Arboc\\Documents\\Memoria_Rene_Montoya\\TreeRisk3D\\resultados_finales\\thesis_results_autonomous_75186 [id=5894]\\model_colmap_gt\\colmap_mesh.obj")

try:
    mesh_gt = o3d.io.read_triangle_mesh(str(gt_path))
    if not mesh_gt.has_vertices():
        print(f"Error: mesh at {gt_path} has no vertices")
    else:
        pcd_gt = mesh_gt.sample_points_uniformly(number_of_points=100000)
        chamfer, hausdorff, fscore, precision, recall = compute_metrics(pcd_gt, pcd_gt)
        print(f"Sanity Check Results (GT vs GT):")
        print(f"Chamfer: {chamfer:.6f}")
        print(f"Hausdorff: {hausdorff:.6f}")
        print(f"Precision: {precision:.6f}")
        print(f"Recall: {recall:.6f}")
        print(f"F-Score: {fscore:.6f}")
except Exception as e:
    print(f"Error loading mesh: {e}")
    traceback.print_exc()
"""
    
    script_path = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\scripts\sanity_check_temp.py")
    script_path.write_text(script_content)
        
    print("Ejecutando Sanity Check...")
    subprocess.check_call([base_python, str(script_path)])

if __name__ == "__main__":
    main()