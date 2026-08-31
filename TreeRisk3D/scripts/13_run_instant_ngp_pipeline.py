import argparse
import json
import shutil
import subprocess
import sys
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree_dir", required=True)
    ap.add_argument("--num_views", type=int, default=3, choices=[2, 3])
    ap.add_argument("--python_bin", default=sys.executable)
    ap.add_argument("--dust3r_repo", default="")
    ap.add_argument("--dust3r_python", default="")
    ap.add_argument("--dust3r_model_name", default="naver/DUSt3R_ViTLarge_BaseDecoder_224_linear")
    ap.add_argument("--dust3r_image_size", type=int, default=224, choices=[224, 512])
    ap.add_argument("--instant_repo", default="")
    ap.add_argument("--skip_missing", action="store_true", default=True)
    args = ap.parse_args()

    tree_dir = Path(args.tree_dir).resolve()
    project_root = Path(__file__).resolve().parents[1]
    recon_root = tree_dir / "reconstructions"
    if recon_root.exists():
        shutil.rmtree(recon_root)
    recon_root.mkdir(parents=True, exist_ok=True)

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

    segmented_views_dir = recon_root / "input_views_segmented"
    dust3r_python = args.dust3r_python or str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    print("Running automatic high-precision tree segmentation (Alpha Matting)...")
    run([
        dust3r_python,
        str(Path(__file__).with_name("01b_segment_views.py")),
        "--images_dir", str(input_views_dir),
        "--out_dir", str(segmented_views_dir)
    ], cwd=project_root)
    
    input_views_dir = segmented_views_dir
    copied_views = [str(p) for p in segmented_views_dir.glob("*.png")]

    pseudo_pose_dir = None
    ngp_dataset_dir = None

    status = {
        "tree_dir": str(tree_dir),
        "selected_views": selected_views,
        "copied_views": copied_views,
        "runs": {},
    }

    # DUSt3R
    dust3r_out = recon_root / "dust3r"
    dust3r_repo = Path(args.dust3r_repo).resolve() if args.dust3r_repo else default_repo_path(project_root, "dust3r")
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
                print("\n[ALERTA CRÍTICA] DUSt3R falló al convertir la nube de puntos a OBJ.")
                print("Probablemente la nube de puntos estaba vacía por falta de coincidencias entre las imágenes.")
                raise SystemExit("Deteniendo el pipeline: No se generó la geometría inicial.")
                
            status["runs"]["dust3r"] = {"status": "ok", "out_dir": str(dust3r_out)}
        except Exception as e:
            status["runs"]["dust3r"] = {"status": "skipped" if args.skip_missing else "error", "error": str(e)}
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
    instant_out = recon_root / "instant_ngp"
    instant_repo = Path(args.instant_repo).resolve() if args.instant_repo else default_repo_path(project_root, "instant-ngp")
    instant_dataset = ngp_dataset_dir or pseudo_pose_dir
    if not instant_dataset:
        status["runs"]["instant_ngp"] = {"status": "skipped", "error": "missing_ngp_dataset"}
    elif instant_repo.exists():
        try:
            print("\n\n=== RUNNING INSTANT-NGP IN GUI MODE ===")
            print("The Instant-NGP window will open automatically so you can see the model.")
            print("Close the window when you are done to finish the script.\n")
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
                    "--gui",
                ],
                cwd=project_root,
            )
            status["runs"]["instant_ngp"] = {"status": "ok", "out_dir": str(instant_out)}
        except Exception as e:
            status["runs"]["instant_ngp"] = {"status": "skipped" if args.skip_missing else "error", "error": str(e)}
            if not args.skip_missing:
                raise
    else:
        status["runs"]["instant_ngp"] = {"status": "missing_repo"}

    status_path = recon_root / "run_instant_ngp_pipeline_status.json"
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved status: {status_path}")
