import argparse
import csv
from pathlib import Path
import numpy as np
import open3d as o3d
import copy


def load_and_sample(path, num_points=100000):
    """Loads a mesh or point cloud and returns a downsampled point cloud."""
    print(f"  Loading {path.name}...")
    try:
        # Intenta cargar como point cloud
        pcd = o3d.io.read_point_cloud(str(path))
        if pcd.is_empty():
            # Intenta cargar como mesh
            mesh = o3d.io.read_triangle_mesh(str(path))
            if mesh.is_empty():
                raise ValueError("Archivo vacío o formato no soportado.")
            print(f"  Sampling {num_points} points from mesh...")
            pcd = mesh.sample_points_uniformly(number_of_points=num_points)
        else:
            if len(pcd.points) > num_points:
                pcd = pcd.random_down_sample(num_points / len(pcd.points))
        return pcd
    except Exception as e:
        print(f"  Error cargando {path}: {e}")
        return None


def normalize_scale(pcd):
    """Centra la nube y normaliza su escala máxima a 1.0 para hacer la comparación justa."""
    pcd_norm = copy.deepcopy(pcd)
    center = pcd_norm.get_center()
    pcd_norm.translate(-center)
    max_bound = pcd_norm.get_max_bound()
    min_bound = pcd_norm.get_min_bound()
    scale = max(max_bound - min_bound)
    if scale > 0:
        pcd_norm.scale(1.0 / scale, center=(0, 0, 0))
    return pcd_norm


def preprocess_point_cloud(pcd, voxel_size):
    """Calcula normales y características FPFH para registro global."""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return pcd_down, pcd_fpfh


def execute_global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size):
    """Registro global (RANSAC) para alinear rotaciones arbitrarias."""
    distance_threshold = voxel_size * 1.5
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
    )
    return result


def compute_metrics(source, target):
    """Calcula Chamfer, Hausdorff y F-Score usando KDTree para evitar OOM."""
    # Distancias de A hacia B
    d_a_to_b = np.asarray(source.compute_point_cloud_distance(target))
    # Distancias de B hacia A
    d_b_to_a = np.asarray(target.compute_point_cloud_distance(source))
    
    chamfer = float(d_a_to_b.mean() + d_b_to_a.mean())
    hausdorff = float(max(d_a_to_b.max(), d_b_to_a.max()))
    
    # F-Score al 1% de la caja delimitadora (ya que la caja es 1.0)
    threshold = 0.01 
    precision = float((d_a_to_b < threshold).mean())
    recall = float((d_b_to_a < threshold).mean())
    fscore = 0.0
    if precision + recall > 0:
        fscore = float(2 * precision * recall / (precision + recall))
        
    return chamfer, hausdorff, fscore, precision, recall


def evaluate_pair(test_path, gt_path):
    print(f"\nEvaluando:\n  Test: {test_path.parent.name}\n  GT:   {gt_path.parent.name}")
    
    source = load_and_sample(test_path)
    target = load_and_sample(gt_path)
    
    if source is None or target is None:
        return None
        
    print("  Normalizando escalas...")
    source = normalize_scale(source)
    target = normalize_scale(target)
    
    print("  Extrayendo características para alineación (ICP)...")
    voxel_size = 0.05  # En espacio normalizado a 1.0
    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    
    print("  Ejecutando RANSAC Global Registration...")
    reg_global = execute_global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size)
    
    print("  Afinando con ICP...")
    reg_icp = o3d.pipelines.registration.registration_icp(
        source_down, target_down, voxel_size, reg_global.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    
    source.transform(reg_icp.transformation)
    
    print("  Calculando métricas 3D...")
    chamfer, hausdorff, fscore, precision, recall = compute_metrics(source, target)
    print(f"  -> Chamfer: {chamfer:.5f} | Hausdorff: {hausdorff:.5f} | F-Score: {fscore:.5f}")
    
    return {
        "Test Model": test_path.parent.name,
        "GT Model": gt_path.parent.name,
        "Chamfer Distance (↓)": round(chamfer, 5),
        "Hausdorff Distance (↓)": round(hausdorff, 5),
        "F-Score (↑)": round(fscore, 5),
        "Precision": round(precision, 5),
        "Recall": round(recall, 5)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Directorio principal thesis_results_...")
    args = ap.parse_args()
    
    base_dir = Path(args.results_dir)
    if not base_dir.exists():
        print(f"Error: {base_dir} no existe.")
        return
        
    # Encontrar archivos válidos (.obj o .ply)
    def find_model(model_name):
        model_dir = base_dir / model_name
        if not model_dir.exists():
            return None
        # Preferir OBJ limpio si existe
        obj = list(model_dir.glob("*.obj"))
        if obj:
            return obj[0]
        ply = list(model_dir.rglob("*.ply"))
        if ply:
            return ply[0]
        return None

    gt_names = ["model_colmap_gt", "model_dust3r_gt", "model_instant-ngp_gt"]
    test_dirs = [d.name for d in base_dir.iterdir() if d.is_dir() and "_test" in d.name]
    
    gts = {name: find_model(name) for name in gt_names if find_model(name)}
    tests = {name: find_model(name) for name in test_dirs if find_model(name)}
    
    if not gts:
        print("Error: No se encontró ningún Ground Truth (.obj o .ply).")
        return
    if not tests:
        print("Error: No se encontró ningún Test (.obj o .ply).")
        return
        
    print(f"Se encontraron {len(gts)} GT y {len(tests)} Tests.")
    
    results = []
    
    # Estrategia:
    # 1. Comparar cada Test contra su propio GT (si existe)
    # 2. Si COLMAP GT existe, comparar todos los Tests contra COLMAP GT (Gold Standard)
    
    pairs_to_run = []
    colmap_gt_path = gts.get("model_colmap_gt")
    
    for t_name, t_path in tests.items():
        # t_name será algo como model_colmap_test_100
        tool = "colmap" if "colmap" in t_name else ("dust3r" if "dust3r" in t_name else "instant-ngp")
        gt_name = f"model_{tool}_gt"
        
        # Contra su propio GT
        if gt_name in gts:
            pairs_to_run.append((t_path, gts[gt_name]))
            
        # Contra COLMAP GT (si es diferente)
        if colmap_gt_path and gt_name != "model_colmap_gt":
            pairs_to_run.append((t_path, colmap_gt_path))
            
    # Eliminar duplicados en caso de que solo exista COLMAP GT
    pairs_to_run = list(set(pairs_to_run))
    
    for t_path, gt_path in pairs_to_run:
        metrics = evaluate_pair(t_path, gt_path)
        if metrics:
            results.append(metrics)
            
    if not results:
        print("No se pudo calcular ninguna métrica.")
        return
        
    out_csv = base_dir / "metricas_resultados.csv"
    keys = results[0].keys()
    with open(out_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
        
    print(f"\n==================================================")
    print(f"Métricas exportadas exitosamente a:")
    print(f" -> {out_csv}")
    print(f"==================================================")

if __name__ == "__main__":
    main()
