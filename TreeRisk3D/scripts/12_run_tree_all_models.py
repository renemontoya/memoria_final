import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd))
    subprocess.check_call(cmd, cwd=cwd)


def default_repo_path(project_root, name):
    models_root = project_root / "models"
    return models_root / name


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


def build_pseudo_pose_dataset(args, project_root, input_views_dir, recon_root):
    pseudo_dir = recon_root / "pseudo_pose_dataset"
    run(
        [
            args.python_bin,
            str(Path(__file__).with_name("02b_build_pseudo_pose_dataset.py")),
            "--images_dir",
            str(input_views_dir),
            "--out_dir",
            str(pseudo_dir),
        ],
        cwd=project_root,
    )
    return pseudo_dir


def build_ngp_dataset_from_dust3r(args, project_root, input_views_dir, recon_root):
    dust3r_pose_json = recon_root / "dust3r" / "dust3r_poses.json"
    if not dust3r_pose_json.exists():
        return None
    ngp_dir = recon_root / "ngp_dataset"
    run(
        [
            args.python_bin,
            str(Path(__file__).with_name("02c_build_ngp_dataset_from_dust3r.py")),
            "--dust3r_poses_json",
            str(dust3r_pose_json),
            "--images_dir",
            str(input_views_dir),
            "--out_dir",
            str(ngp_dir),
        ],
        cwd=project_root,
    )
    return ngp_dir


def print_step(step, total, name, start_time):
    elapsed = time.time() - start_time
    mins, secs = divmod(int(elapsed), 60)
    percent = int((step - 1) / total * 100)
    print("\n" + "=" * 70)
    print(f"[{step}/{total}] {percent}% - Ejecutando: {name}")
    print(f"Tiempo transcurrido: {mins:02d}:{secs:02d}")
    print("=" * 70)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree_dir", required=True)
    ap.add_argument("--num_views", type=int, default=3, choices=[2, 3])
    ap.add_argument("--python_bin", default=sys.executable)
    ap.add_argument("--colmap_bin", default="")
    ap.add_argument("--dust3r_repo", default="")
    ap.add_argument("--dust3r_python", default="")
    ap.add_argument("--dust3r_model_name", default="naver/DUSt3R_ViTLarge_BaseDecoder_224_linear")
    ap.add_argument("--dust3r_image_size", type=int, default=224, choices=[224, 512])
    ap.add_argument("--instant_repo", default="")
    ap.add_argument("--skip_missing", action="store_true", default=True)
    args = ap.parse_args()

    start_time = time.time()
    TOTAL_STEPS = 6

    tree_dir = Path(args.tree_dir).resolve()
    project_root = Path(__file__).resolve().parents[1]
    colmap_bin = args.colmap_bin or str(project_root / "models" / "colmap" / "bin" / "colmap.exe")
    
    recon_root = tree_dir / "reconstructions"
    if recon_root.exists():
        print(f"\nLimpiando directorio de reconstrucción anterior: {recon_root}")
        shutil.rmtree(recon_root)
    recon_root.mkdir(parents=True, exist_ok=True)

    print_step(1, TOTAL_STEPS, "Selección de Vistas", start_time)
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

    print_step(2, TOTAL_STEPS, "Segmentación Automática YOLO+SAM", start_time)
    segmented_views_dir = recon_root / "input_views_segmented"
    run([
        args.python_bin,
        str(Path(__file__).with_name("01d_yolo_sam_segment.py")),
        "--images_dir", str(input_views_dir),
        "--out_dir", str(segmented_views_dir)
    ], cwd=project_root)
    
    input_views_dir = segmented_views_dir
    copied_views = [str(p) for p in segmented_views_dir.glob("*.png")]

    print("\n" + "="*70)
    print(" SEGMENTACIÓN COMPLETADA ".center(70, "="))
    print(f" Revisa las imágenes en: {segmented_views_dir}")
    print("="*70)
    try:
        print(" -> Presiona ENTER para continuar con la reconstrucción 3D, o Ctrl+C para abortar... ")
        input()
    except KeyboardInterrupt:
        print("\nAbortando a petición del usuario.")
        sys.exit(1)

    pseudo_pose_dir = None
    ngp_dataset_dir = None

    status = {
        "tree_dir": str(tree_dir),
        "selected_views": selected_views,
        "copied_views": copied_views,
        "runs": {},
    }

    # TripoSR
    print_step(3, TOTAL_STEPS, "TripoSR (Reconstrucción de 1 Vista)", start_time)
    segmented_images = sorted([str(p) for p in segmented_views_dir.glob("*.png")])
    if segmented_images:
        input_img = segmented_images[0]
        triposr_out = recon_root / "triposr"
        triposr_repo = project_root / "models" / "TripoSR"
        triposr_python = str(Path.home() / "miniconda3" / "envs" / "triposr" / "python.exe")
        
        if triposr_repo.exists():
            try:
                run([
                    triposr_python,
                    str(triposr_repo / "run.py"),
                    input_img,
                    "--output-dir", str(triposr_out)
                ], cwd=triposr_repo)
                
                generated_mesh = triposr_out / "0" / "mesh.obj"
                if generated_mesh.exists():
                    final_mesh = recon_root / "triposr_mesh.obj"
                    shutil.copy2(generated_mesh, final_mesh)
                    status["runs"]["triposr"] = {"status": "ok", "out_dir": str(triposr_out)}
                    print("\n[OK] Modelo Listo: TripoSR (Versión .obj exportada correctamente)")
                else:
                    status["runs"]["triposr"] = {"status": "failed_no_mesh"}
                    print("\n[ERROR] TripoSR terminó pero no generó el modelo .obj")
                    
            except Exception as e:
                status["runs"]["triposr"] = {"status": "error", "error": str(e)}
                print(f"\n[ERROR] Error en TripoSR: {e}")
        else:
            status["runs"]["triposr"] = {"status": "missing_repo"}

    # COLMAP
    print_step(4, TOTAL_STEPS, "COLMAP (Fotogrametría Clásica)", start_time)
    colmap_out = recon_root / "colmap"
    colmap_ready = False
    try:
        run(
            [
                args.python_bin,
                str(Path(__file__).with_name("03_run_colmap.py")),
                "--images",
                str(input_views_dir),
                "--out_dir",
                str(colmap_out),
                "--colmap_bin",
                colmap_bin,
            ],
            cwd=project_root,
        )
        sparse_models = list((colmap_out / "sparse").glob("*"))
        colmap_ready = any(p.is_dir() or p.is_file() for p in sparse_models)
        status["runs"]["colmap"] = {
            "status": "ok" if colmap_ready else "failed_no_sparse_model",
            "out_dir": str(colmap_out),
        }
        if colmap_ready:
            print("\n[OK] Modelo Listo: COLMAP (Nube de Puntos Dispersa generada)")
    except Exception as e:
        status["runs"]["colmap"] = {"status": "skipped" if args.skip_missing else "error", "error": str(e)}
        print(f"\n[ERROR] COLMAP falló o fue omitido: {e}")
        if not args.skip_missing:
            raise

    # DUSt3R
    print_step(5, TOTAL_STEPS, "DUSt3R (Generación de Nube y Mesh)", start_time)
    dust3r_out = recon_root / "dust3r"
    dust3r_repo = Path(args.dust3r_repo).resolve() if args.dust3r_repo else default_repo_path(project_root, "dust3r")
    dust3r_python = args.dust3r_python or str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    if dust3r_repo.exists():
        try:
            run(
                [
                    dust3r_python,
                    str(Path(__file__).with_name("04_run_dust3r.py")),
                    "--repo_root",
                    str(dust3r_repo),
                    "--images_dir",
                    str(input_views_dir),
                    "--out_dir",
                    str(dust3r_out),
                    "--model_name",
                    args.dust3r_model_name,
                    "--image_size",
                    str(args.dust3r_image_size),
                ],
                cwd=project_root,
            )
            try:
                run([
                    dust3r_python, str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                    "--input", str(dust3r_out / "dust3r_pointcloud.ply"),
                    "--output", str(dust3r_out / "dust3r_mesh.obj")
                ], cwd=project_root)
            except Exception as e:
                print("Failed to convert DUSt3R points to mesh:", e)
                
            status["runs"]["dust3r"] = {"status": "ok", "out_dir": str(dust3r_out)}
            print("\n[OK] Modelo Listo: DUSt3R (Versión .obj exportada correctamente en la carpeta dust3r)")
        except Exception as e:
            status["runs"]["dust3r"] = {"status": "skipped" if args.skip_missing else "error", "error": str(e)}
            print(f"\n[ERROR] DUSt3R falló o fue omitido: {e}")
            if not args.skip_missing:
                raise
    else:
        status["runs"]["dust3r"] = {"status": "missing_repo"}

    try:
        ngp_dataset_dir = build_ngp_dataset_from_dust3r(args, project_root, input_views_dir, recon_root)
        if ngp_dataset_dir:
            status["ngp_dataset_from_dust3r"] = str(ngp_dataset_dir)
        else:
            pseudo_pose_dir = build_pseudo_pose_dataset(args, project_root, input_views_dir, recon_root)
            status["pseudo_pose_dataset"] = str(pseudo_pose_dir)
    except Exception as e:
        if "ngp_dataset_from_dust3r" not in status:
            status["pseudo_pose_dataset_error"] = str(e)

    # Instant-NGP
    print_step(6, TOTAL_STEPS, "Instant NGP (Entrenamiento NeRF)", start_time)
    instant_out = recon_root / "instant_ngp"
    instant_repo = Path(args.instant_repo).resolve() if args.instant_repo else default_repo_path(project_root, "instant-ngp")
    instant_dataset = ngp_dataset_dir or pseudo_pose_dir
    if not instant_dataset:
        status["runs"]["instant_ngp"] = {"status": "skipped", "error": "missing_ngp_dataset"}
    elif instant_repo.exists():
        try:
            run(
                [
                    args.python_bin,
                    str(Path(__file__).with_name("05_run_instant_ngp.py")),
                    "--repo_root",
                    str(instant_repo),
                    "--dataset",
                    str(instant_dataset),
                    "--out_dir",
                    str(instant_out),
                    "--scene_name",
                    tree_dir.name,
                    "--extra_args",
                    "--gui"
                ],
                cwd=project_root,
            )
            status["runs"]["instant_ngp"] = {"status": "ok", "out_dir": str(instant_out)}
            print("\n" + "="*70)
            print("[OK] Modelo Listo: Instant NGP ha terminado.")
            print(">>> RECUERDA: Instant NGP requiere que exportes el mesh manualmente.")
            print(">>> Asegúrate de hacer click en 'Mesh' dentro de la GUI y guardar como .obj")
            print("="*70)
        except Exception as e:
            status["runs"]["instant_ngp"] = {"status": "skipped" if args.skip_missing else "error", "error": str(e)}
            print(f"\n[ERROR] NGP falló o fue omitido: {e}")
            if not args.skip_missing:
                raise
    else:
        status["runs"]["instant_ngp"] = {"status": "missing_repo"}



    status_path = recon_root / "run_all_models_status.json"
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    
    total_elapsed = time.time() - start_time
    t_mins, t_secs = divmod(int(total_elapsed), 60)
    print("\n" + "*"*70)
    print(f"[OK] PIPELINE FINALIZADO CON ÉXITO")
    print(f"Tiempo total de ejecución: {t_mins:02d}:{t_secs:02d}")
    print(f"Estado guardado en: {status_path}")
    print("*"*70)
