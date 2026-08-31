import os
import subprocess
from pathlib import Path
import sys

def run(cmd, cwd=None):
    print(f"Ejecutando: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=cwd)

def main():
    project_root = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D")
    base_python = str(Path.home() / "miniconda3" / "python.exe")
    
    out_dir = project_root / "resultados_finales" / "thesis_results_autonomous_75186 [id=5894]"
    
    if not out_dir.exists():
        print("Directorio de resultados no existe.")
        return
        
    counts = [5, 10, 20, 50, 70, 90]
    
    for count in counts:
        print(f"\n=========================================")
        print(f"Procesando Instant-NGP para {count} frames")
        print(f"=========================================")
        
        subset_dir = out_dir / f"subset_test_{count}"
        if not subset_dir.exists():
            print(f"No existe el subset {subset_dir.name}, omitiendo.")
            continue
            
        model_out = out_dir / f"model_instant-ngp_test_{count}"
        ngp_dataset = out_dir / f"ngp_dataset_test_{count}"
        
        if not model_out.exists():
            model_out.mkdir(parents=True, exist_ok=True)
            
        if not ngp_dataset.exists():
            print("Generando poses con colmap2nerf...")
            ngp_dataset.mkdir(parents=True, exist_ok=True)
            run([
                base_python,
                str(project_root / "scripts" / "06_colmap2nerf.py"),
                "--video_in", "",
                "--images", str(subset_dir),
                "--run_colmap",
                "--out", str(ngp_dataset / "transforms.json")
            ], cwd=project_root)
            
        print("Entrenando Instant-NGP...")
        try:
            run([
                base_python,
                str(project_root / "scripts" / "05_run_instant_ngp.py"),
                "--repo_root", str(project_root / "models" / "instant-ngp"),
                "--dataset", str(ngp_dataset),
                "--out_dir", str(model_out),
                "--scene_name", f"ngp_test_{count}"
            ], cwd=project_root)
            print(f"Terminado NGP para {count} frames.")
        except Exception as e:
            print(f"Fallo NGP para {count} frames: {e}")

if __name__ == "__main__":
    main()