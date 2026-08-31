import argparse
import sys
import shutil
import subprocess
from pathlib import Path

def run(cmd, cwd=None):
    print(f"\n>>> EJECUTANDO: {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=cwd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--frames", type=int, default=100)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    seg_dir = out_dir / "02_segmented_frames"
    frames_count = args.frames
    
    if not seg_dir.exists():
        print("Error: No hay imágenes segmentadas.")
        return

    all_frames = sorted(list(seg_dir.glob("*.png")))
    total_frames = len(all_frames)
    if total_frames < frames_count:
        frames_count = total_frames

    project_root = Path(__file__).resolve().parents[1]
    scripts_dir = project_root / "scripts"
    
    base_python = sys.executable
    dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    if not Path(dust3r_python).exists():
        dust3r_python = base_python

    # 1. Preparar Subset 100
    subset_dir = out_dir / f"subset_dust3r_eval_{frames_count}"
    if not subset_dir.exists():
        print(f"\nPreparando subset de {frames_count} imágenes...")
        subset_dir.mkdir(parents=True)
        step = max(1, total_frames // frames_count)
        selected = all_frames[::step][:frames_count]
        for idx, img in enumerate(selected):
            shutil.copy2(img, subset_dir / f"{idx:04d}_{img.name}")

    # 2. Correr DUSt3R
    model_out = out_dir / f"model_dust3r_eval_{frames_count}"
    dust3r_ply = model_out / "dust3r_pointcloud.ply"
    if not dust3r_ply.exists():
        print("\nEjecutando DUSt3R...")
        run([
            dust3r_python, str(scripts_dir / "04_run_dust3r.py"),
            "--repo_root", str(project_root / "models" / "dust3r"),
            "--images_dir", str(subset_dir),
            "--out_dir", str(model_out),
            "--image_size", "224",
            "--schedule", "cosine"
        ], cwd=project_root)

    # 3. Meshing
    dust3r_mesh = model_out / f"dust3r_mesh_eval_{frames_count}.obj"
    if not dust3r_mesh.exists() and dust3r_ply.exists():
        print("\nGenerando Malla de prueba...")
        run([
            dust3r_python, str(scripts_dir / "09_pointcloud_to_mesh.py"),
            "--input", str(dust3r_ply),
            "--output", str(dust3r_mesh)
        ], cwd=project_root)

    # 4. Evaluación de Métricas
    gt_mesh = out_dir / "model_dust3r_gt" / "dust3r_mesh_gt.obj"
    if not gt_mesh.exists():
        print("\nError: No se encontró el Ground Truth de DUSt3R para comparar.")
        return

    print("\nCalculando métricas 3D...")
    # Importar modulo de métricas
    sys.path.append(str(scripts_dir))
    import importlib.util
    spec = importlib.util.spec_from_file_location("metrics", str(scripts_dir / "17_compute_metrics.py"))
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)

    res = metrics.evaluate_pair(dust3r_mesh, gt_mesh)
    if res:
        print("\n" + "="*50)
        print(" RESULTADOS FINALES: DUSt3R 100 vs DUSt3R GT")
        print("="*50)
        print(f" Chamfer Distance (menor es mejor): {res['Chamfer Distance (↓)']}")
        print(f" F-Score (mayor es mejor):          {res['F-Score (↑)']}")
        print(f" Hausdorff Distance:                {res['Hausdorff Distance (↓)']}")
        print(f" Precision:                         {res['Precision']}")
        print(f" Recall:                            {res['Recall']}")
        print("="*50)
        print("\n(Toma una captura de pantalla de estos resultados para tu presentación)")

if __name__ == "__main__":
    main()
