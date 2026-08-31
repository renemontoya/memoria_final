import argparse
from pathlib import Path
import open3d as o3d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input pointcloud (.ply, .pcd, etc)")
    ap.add_argument("--output", required=True, help="Output mesh (.ply, .obj, etc)")
    ap.add_argument("--depth", type=int, default=9, help="Poisson depth")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    
    print(f"Reading point cloud {in_path}...")
    pcd = o3d.io.read_point_cloud(str(in_path))
    if pcd.is_empty():
        raise SystemExit(f"Empty or invalid point cloud: {in_path}")
        
    print(f"Original points: {len(pcd.points)}")
    max_points = 1000000
    if len(pcd.points) > max_points:
        ratio = max_points / len(pcd.points)
        print(f"Point cloud is too large. Downsampling to {max_points} points to avoid MemoryError...")
        pcd = pcd.random_down_sample(ratio)
        
    import numpy as np

    print("Enderezando el modelo (rotación 180°)...")
    R = pcd.get_rotation_matrix_from_xyz((np.pi, 0, 0))
    pcd.rotate(R, center=(0, 0, 0))

    print("Filtering noise (Statistical Outlier Removal)...")
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.0)
    pcd = pcd.select_by_index(ind)

    if not pcd.has_normals():
        print("Estimating normals because point cloud has none...")
        pcd.estimate_normals()
        try:
            pcd.orient_normals_consistent_tangent_plane(50)
        except Exception as e:
            print(f"Warning: orient_normals_consistent_tangent_plane failed ({e}). Proceeding without consistent orientation.")
    else:
        print("Point cloud already has normals (e.g. from COLMAP dense reconstruction). Keeping them.")
    print("Reconstructing surface using Poisson...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=args.depth)
    
    print("Filtering low density vertices (removing Poisson bubble artifacts)...")
    densities = np.asarray(densities)
    # Usar un quantil muy bajo (0.01) para no borrar ramas o partes reales del árbol
    density_threshold = np.quantile(densities, 0.01)
    vertices_to_remove = densities < density_threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out_path), mesh)
    print(f"Saved cleaned mesh to {out_path}")

if __name__ == "__main__":
    main()
