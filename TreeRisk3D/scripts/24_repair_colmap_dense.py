import os
import subprocess
from pathlib import Path
import sys

def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)

def main():
    base_dir = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales")
    project_root = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D")
    colmap_bin = str(project_root / "models" / "colmap" / "bin" / "colmap.exe")
    dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    mesh_script = str(project_root / "scripts" / "09_pointcloud_to_mesh.py")
    metrics_script = str(project_root / "scripts" / "17_compute_metrics.py")
    
    trees = sorted([d for d in base_dir.iterdir() if d.is_dir() and "thesis_results_autonomous" in d.name])[:5]
    
    for tree in trees:
        print(f"\n========== Reparando árbol: {tree.name} ==========")
        colmap_dirs = sorted([d for d in tree.iterdir() if d.is_dir() and "model_colmap" in d.name])
        
        for colmap_dir in colmap_dirs:
            print(f"\n--- Procesando {colmap_dir.name} ---")
            sparse_0 = colmap_dir / "sparse" / "0"
            dense_dir = colmap_dir / "dense"
            dense_ply = dense_dir / "fused.ply"
            mesh_obj = colmap_dir / "colmap_mesh.obj"
            
            # Nombre del subset original (para image_undistorter)
            # El nombre es model_colmap_test_100 -> subset_colmap_test_100
            subset_name = colmap_dir.name.replace("model_colmap", "subset_colmap")
            images_dir = tree / subset_name
            
            if not sparse_0.exists():
                print("No existe sparse/0, saltando.")
                continue
                
            # 1. Run Dense if missing
            if not dense_ply.exists():
                print("Ejecutando reconstrucción densa (MVS)...")
                dense_dir.mkdir(parents=True, exist_ok=True)
                
                if images_dir.exists():
                    run([
                        colmap_bin, "image_undistorter",
                        "--image_path", str(images_dir),
                        "--input_path", str(sparse_0),
                        "--output_path", str(dense_dir),
                        "--output_type", "COLMAP",
                        "--max_image_size", "2000"
                    ])
                    run([
                        colmap_bin, "patch_match_stereo",
                        "--workspace_path", str(dense_dir),
                        "--workspace_format", "COLMAP",
                        "--PatchMatchStereo.geom_consistency", "true"
                    ])
                    run([
                        colmap_bin, "stereo_fusion",
                        "--workspace_path", str(dense_dir),
                        "--workspace_format", "COLMAP",
                        "--input_type", "geometric",
                        "--output_path", str(dense_ply)
                    ])
                else:
                    print(f"Warning: no se encontró images_dir {images_dir}")
            
            # 2. Run Mesh generation if dense exists
            if dense_ply.exists():
                print(f"Generando malla desde {dense_ply}...")
                if mesh_obj.exists():
                    mesh_obj.unlink() # Borrar la malla plana mala
                run([
                    dust3r_python, mesh_script,
                    "--input", str(dense_ply),
                    "--output", str(mesh_obj),
                    "--depth", "9"
                ])
                
        # 3. Borrar metricas y recalcular para el arbol
        csv_path = tree / "metricas_resultados.csv"
        if csv_path.exists():
            csv_path.unlink()
            print("Borradas métricas antiguas.")
            
        print("Recalculando métricas con las nuevas mallas...")
        run([
            dust3r_python, metrics_script,
            "--results_dir", str(tree)
        ])
        
    print("\n========== Actualizando gráficos y LaTeX ==========")
    graficos_script = str(project_root / "scripts" / "22_generar_graficos_tesis.py")
    latex_script = str(project_root / "scripts" / "23_generar_latex_resultados.py")
    
    run([dust3r_python, graficos_script])
    run([dust3r_python, latex_script])
    
    print("\n¡Reparación de COLMAP y actualización de resultados completada!")

if __name__ == "__main__":
    main()
