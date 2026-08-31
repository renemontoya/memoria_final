import argparse
import subprocess
import sys
import shutil
from pathlib import Path

def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd))
    subprocess.check_call(cmd, cwd=cwd)

def print_header(text):
    print("\n" + "=" * 70)
    print(f" {text} ".center(70, "="))
    print("=" * 70)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Ruta al video de prueba")
    ap.add_argument("--out_dir", required=True, help="Directorio de salida para el experimento")
    ap.add_argument("--max_frames", type=int, default=200, help="Total de frames a extraer")
    ap.add_argument("--colmap_bin", default="", help="Ruta a colmap.exe")
    ap.add_argument("--python_bin", default=sys.executable)
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    colmap_bin = args.colmap_bin or str(project_root / "models" / "colmap" / "bin" / "colmap.exe")
    
    # Python con dependencias ML (OpenCV, YOLO, SAM)
    ml_python_bin = str(Path.home() / "miniconda3" / "python.exe")
    if not Path(ml_python_bin).exists():
        ml_python_bin = args.python_bin

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "all_frames"
    segmented_dir = out_dir / "all_frames_segmented"

    # Fase 1: Extracción
    print_header(f"Fase 1: Extrayendo hasta {args.max_frames} frames del video")
    if not frames_dir.exists() or len(list(frames_dir.glob("*.png"))) < 10:
        run([
            ml_python_bin,
            str(Path(__file__).with_name("02_extract_video_frames.py")),
            "--video", args.video,
            "--out_dir", str(frames_dir),
            "--fps", "10", 
            "--max_frames", str(args.max_frames)
        ], cwd=project_root)
    else:
        print("Frames ya extraídos. Saltando...")

    # Fase 2: Segmentación Rápida YOLO+SAM
    print_header("Fase 2: Segmentación Automática (YOLO + SAM)")
    if not segmented_dir.exists() or len(list(segmented_dir.glob("*.png"))) < 10:
        run([
            ml_python_bin,
            str(Path(__file__).with_name("01d_yolo_sam_segment.py")),
            "--images_dir", str(frames_dir),
            "--out_dir", str(segmented_dir)
        ], cwd=project_root)
    else:
        print("Frames ya segmentados. Saltando...")

    all_frames = sorted(list(segmented_dir.glob("*.png")))
    total_frames = len(all_frames)
    if total_frames == 0:
        print("[ERROR] No hay frames segmentados. Abortando.")
        return

    test_counts = [20, 50, 100, total_frames]
    test_counts = sorted(list(set([c for c in test_counts if c <= total_frames])))

    for count in test_counts:
        print_header(f"Fase 3: Evaluando modelos con {count} imágenes segmentadas")
        test_dir = out_dir / f"test_{count}_imgs"
        test_dir.mkdir(exist_ok=True)
        
        test_images_dir = test_dir / "images"
        if not test_images_dir.exists():
            test_images_dir.mkdir()
            step = max(1, total_frames // count)
            selected_frames = all_frames[::step][:count]
            for idx, img in enumerate(selected_frames):
                shutil.copy2(img, test_images_dir / f"{idx:04d}_{img.name}")

        # COLMAP
        colmap_out = test_dir / "colmap_out"
        if not (colmap_out / "sparse" / "0" / "cameras.bin").exists():
            try:
                print(f"-> Ejecutando COLMAP ({count} imágenes)...")
                run([
                    args.python_bin,
                    str(Path(__file__).with_name("03_run_colmap.py")),
                    "--images", str(test_images_dir),
                    "--out_dir", str(colmap_out),
                    "--colmap_bin", colmap_bin
                ], cwd=project_root)
            except Exception as e:
                print(f"[ERROR] COLMAP falló: {e}")

        # DUSt3R
        dust3r_out = test_dir / "dust3r_out"
        if not (dust3r_out / "dust3r_pointcloud.ply").exists():
            try:
                print(f"-> Ejecutando DUSt3R ({count} imágenes)...")
                run([
                    str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe"),
                    str(Path(__file__).with_name("04_run_dust3r.py")),
                    "--repo_root", str(project_root / "models" / "dust3r"),
                    "--images_dir", str(test_images_dir),
                    "--out_dir", str(dust3r_out),
                    "--model_name", "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
                    "--image_size", "224"
                ], cwd=project_root)
            except Exception as e:
                print(f"[ERROR] DUSt3R falló: {e}")

        # Instant NGP
        ngp_out = test_dir / "instant_ngp_out"
        ngp_dataset = test_dir / "ngp_dataset"
        if not ngp_out.exists():
            try:
                print(f"-> Preparando Dataset NGP desde DUSt3R...")
                run([
                    args.python_bin,
                    str(Path(__file__).with_name("02c_build_ngp_dataset_from_dust3r.py")),
                    "--dust3r_poses_json", str(dust3r_out / "dust3r_poses.json"),
                    "--images_dir", str(test_images_dir),
                    "--out_dir", str(ngp_dataset)
                ], cwd=project_root)

                print(f"-> Ejecutando Instant NGP ({count} imágenes)...")
                run([
                    args.python_bin,
                    str(Path(__file__).with_name("05_run_instant_ngp.py")),
                    "--repo_root", str(project_root / "models" / "instant-ngp"),
                    "--dataset", str(ngp_dataset),
                    "--out_dir", str(ngp_out),
                    "--scene_name", f"test_{count}",
                    "--extra_args", "--gui"
                ], cwd=project_root)
            except Exception as e:
                print(f"[ERROR] NGP falló: {e}")

    print_header("Experimento Multi-modelo finalizado. Resultados guardados.")

if __name__ == "__main__":
    main()
