import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd))
    subprocess.check_call(cmd, cwd=cwd)

def copy_selected_views(selected_views, target_dir):
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in selected_views:
        src = Path(src)
        dst = target_dir / src.name
        if dst.exists():
            dst = target_dir / f"{src.stem}__{src.parent.name}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree_dir", required=True)
    ap.add_argument("--num_views", type=int, default=3, choices=[2, 3])
    ap.add_argument("--python_bin", default=sys.executable)
    ap.add_argument("--triposr_python", default="")
    args = ap.parse_args()

    tree_dir = Path(args.tree_dir).resolve()
    project_root = Path(__file__).resolve().parents[1]
    
    # Clean previous reconstructions for a fresh start
    recon_root = tree_dir / "reconstructions"
    if recon_root.exists():
        shutil.rmtree(recon_root)
    recon_root.mkdir(parents=True, exist_ok=True)

    # 1. Select Views
    print("\n=== Seleccionando Vistas ===")
    select_cmd = [
        args.python_bin,
        str(Path(__file__).with_name("01_select_views.py")),
        "--tree_dir",
        str(tree_dir),
        "--num_views",
        str(args.num_views),
    ]
    run(select_cmd, cwd=project_root)
    
    selected_path = tree_dir / "selected_views.json"
    selected_payload = json.loads(selected_path.read_text(encoding="utf-8"))
    selected_views = selected_payload["selected_views"]

    input_views_dir = recon_root / "input_views"
    copied_views = copy_selected_views(selected_views, input_views_dir)

    # 2. Segment Views
    print("\n=== Segmentando Vistas (Eliminando Fondo) ===")
    segmented_views_dir = recon_root / "input_views_segmented"
    run([
        args.python_bin, # We can use the default env for segmentation as before
        str(Path(__file__).with_name("01b_segment_views.py")),
        "--images_dir", str(input_views_dir),
        "--out_dir", str(segmented_views_dir)
    ], cwd=project_root)
    
    # 3. TripoSR
    print("\n=== Reconstruyendo 3D con TripoSR ===")
    segmented_images = sorted([str(p) for p in segmented_views_dir.glob("*.png")])
    if not segmented_images:
        raise SystemExit("No se encontraron imágenes segmentadas.")
    
    # TripoSR is single image, we take the first one
    input_img = segmented_images[0]
    triposr_out = recon_root / "triposr"
    triposr_repo = project_root / "models" / "TripoSR"
    
    triposr_python = args.triposr_python or str(Path.home() / "miniconda3" / "envs" / "triposr" / "python.exe")
    
    if triposr_repo.exists():
        try:
            run([
                triposr_python,
                str(triposr_repo / "run.py"),
                input_img,
                "--output-dir", str(triposr_out)
            ], cwd=triposr_repo)
            
            # TripoSR saves as output_dir/0/mesh.obj
            generated_mesh = triposr_out / "0" / "mesh.obj"
            if generated_mesh.exists():
                final_mesh = recon_root / "triposr_mesh.obj"
                shutil.copy2(generated_mesh, final_mesh)
                print(f"\n[ÉXITO] Malla 3D generada con TripoSR en: {final_mesh}")
            else:
                raise FileNotFoundError("TripoSR terminó pero no se encontró el archivo mesh.obj")
                
        except Exception as e:
            print("\n[ALERTA CRÍTICA] Falló la ejecución de TripoSR.")
            raise SystemExit(str(e))
    else:
        raise SystemExit("No se encontró el repositorio de TripoSR en models/TripoSR")
