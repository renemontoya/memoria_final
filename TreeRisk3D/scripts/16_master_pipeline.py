import argparse
import subprocess
import sys
import shutil
from pathlib import Path

def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)

def print_header(text):
    print("\n" + "=" * 70, flush=True)
    print(f" {text} ".center(70, "="), flush=True)
    print("=" * 70, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_path", required=True, help="Video o carpeta con imágenes")
    ap.add_argument("--out_dir", required=True, help="Directorio de salida para los resultados")
    ap.add_argument("--test_frames", type=int, default=100, help="Cantidad de frames para los modelos de prueba")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    
    # Resolviendo Python Binaries
    base_python = str(Path.home() / "miniconda3" / "python.exe")
    if not Path(base_python).exists():
        base_python = sys.executable

    dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    colmap_bin = str(project_root / "models" / "colmap" / "bin" / "colmap.exe")
    
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    raw_dir = out_dir / "01_raw_frames"
    seg_dir = out_dir / "02_segmented_frames"
    
    input_path = Path(args.input_path).resolve()

    # Fase 1: Extracción
    print_header("Fase 1: Preparación de Frames")
    if input_path.is_dir():
        print(f"Entrada es directorio. Usando imágenes de: {input_path}", flush=True)
        if not raw_dir.exists():
            shutil.copytree(input_path, raw_dir)
    else:
        print(f"Entrada es video. Extrayendo frames (máx 2000)...", flush=True)
        if not raw_dir.exists() or len(list(raw_dir.glob("*.png"))) < 10:
            run([
                base_python,
                str(Path(__file__).with_name("02_extract_video_frames.py")),
                "--video", str(input_path),
                "--out_dir", str(raw_dir),
                "--fps", "10", 
                "--max_frames", "2000"
            ], cwd=project_root)
        else:
            print("Frames ya extraídos. Saltando...", flush=True)

    # Fase 2: Segmentación
    print_header("Fase 2: Segmentación Automática (YOLO + SAM)")
    if not seg_dir.exists() or len(list(seg_dir.glob("*.png"))) < 10:
        run([
            base_python,
            str(Path(__file__).with_name("01d_yolo_sam_segment.py")),
            "--images_dir", str(raw_dir),
            "--out_dir", str(seg_dir)
        ], cwd=project_root)
    else:
        print("Frames ya segmentados. Saltando...", flush=True)

    # Fase 3: Pausa para Verificación
    print_header("Fase 3: Verificación Manual")
    print("El sistema se pausará ahora.", flush=True)
    print(f"[PAUSE_FOR_VERIFICATION]{seg_dir}", flush=True)
    
    # Esperar señal del GUI para continuar
    input()
    print("Reanudando ejecución post-verificación...", flush=True)

    all_frames = sorted(list(seg_dir.glob("*.png")))
    total_frames = len(all_frames)
    if total_frames == 0:
        print("[ERROR] No hay frames segmentados. Abortando.", flush=True)
        return
        
    print(f"Total de frames limpios: {total_frames}", flush=True)

    # Límites seguros para Ground Truth
    gt_limits = {
        "colmap": min(total_frames, 2000),
        "dust3r": min(total_frames, 200),
        "ngp": min(total_frames, 500)
    }

    test_frames = min(total_frames, args.test_frames)

    # Helper para preparar carpetas de frames
    def prepare_subset(count, name):
        subset_dir = out_dir / f"subset_{name}_{count}"
        if not subset_dir.exists():
            subset_dir.mkdir(parents=True)
            step = max(1, total_frames // count)
            selected = all_frames[::step][:count]
            for idx, img in enumerate(selected):
                shutil.copy2(img, subset_dir / f"{idx:04d}_{img.name}")
        return subset_dir

    print_header("Fase 4: Ejecución de Modelos (Ground Truth y Test)")
    
    runs = [
        ("COLMAP", "gt", gt_limits["colmap"]),
        ("COLMAP", "test", test_frames),
        ("DUSt3R", "gt", gt_limits["dust3r"]),
        ("DUSt3R", "test", test_frames),
        ("Instant-NGP", "gt", gt_limits["ngp"]),
        ("Instant-NGP", "test", test_frames),
    ]

    for model, mode, count in runs:
        print(f"\n--- Ejecutando {model} ({mode.upper()}: {count} imágenes) ---", flush=True)
        subset_dir = prepare_subset(count, f"{model.lower()}_{mode}")
        model_out = out_dir / f"model_{model.lower()}_{mode}"
        
        if model == "COLMAP":
            sparse_bin = model_out / "sparse" / "0" / "cameras.bin"
            sparse_ply = model_out / "sparse" / "0" / "points3D.ply"
            colmap_mesh = model_out / "colmap_mesh.obj"
            
            if not sparse_bin.exists():
                try:
                    run([
                        base_python,
                        str(Path(__file__).with_name("03_run_colmap.py")),
                        "--images", str(subset_dir),
                        "--out_dir", str(model_out),
                        "--colmap_bin", colmap_bin,
                        "--dense"
                    ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] COLMAP {mode} falló: {e}")
            else:
                print(f"COLMAP {mode} ya existe.")
                
            dense_ply = model_out / "dense" / "fused.ply"
            if dense_ply.exists() and not colmap_mesh.exists():
                print(f"Generando malla con caras para COLMAP {mode}...")
                try:
                    run([
                        dust3r_python if Path(dust3r_python).exists() else sys.executable,
                        str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                        "--input", str(dense_ply),
                        "--output", str(colmap_mesh),
                        "--depth", "9"
                    ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] Conversión de nube a malla COLMAP falló: {e}")
                
        elif model == "DUSt3R":
            dust3r_ply = model_out / "dust3r_pointcloud.ply"
            dust3r_mesh = model_out / "dust3r_mesh.obj"
            if not dust3r_ply.exists():
                try:
                    run([
                        dust3r_python if Path(dust3r_python).exists() else sys.executable,
                        str(Path(__file__).with_name("04_run_dust3r.py")),
                        "--repo_root", str(project_root / "models" / "dust3r"),
                        "--images_dir", str(subset_dir),
                        "--out_dir", str(model_out),
                        "--model_name", "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
                        "--image_size", "224"
                    ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] DUSt3R {mode} falló: {e}")
            else:
                print(f"DUSt3R {mode} ya existe.")
                
            if dust3r_ply.exists() and not dust3r_mesh.exists():
                print(f"Generando malla con caras para DUSt3R {mode}...")
                try:
                    run([
                        dust3r_python if Path(dust3r_python).exists() else sys.executable,
                        str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                        "--input", str(dust3r_ply),
                        "--output", str(dust3r_mesh),
                        "--depth", "9"
                    ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] Conversión de nube a malla DUSt3R falló: {e}")
                
        elif model == "Instant-NGP":
            if not model_out.exists():
                try:
                    # NGP requiere dataset de poses
                    ngp_dataset = out_dir / f"ngp_dataset_{mode}"
                    if not ngp_dataset.exists():
                        # Usar DUSt3R para sacar las poses rápidamente
                        dust3r_out = out_dir / f"model_dust3r_{mode}"
                        dust3r_poses = dust3r_out / "dust3r_poses.json"
                        if not dust3r_poses.exists():
                            print(f"[ERROR] No se puede ejecutar NGP {mode}: Faltan las poses generadas por DUSt3R ({dust3r_poses.name}).", flush=True)
                            continue
                            
                        run([
                            base_python,
                            str(Path(__file__).with_name("02c_build_ngp_dataset_from_dust3r.py")),
                            "--dust3r_poses_json", str(dust3r_poses),
                            "--images_dir", str(subset_dir),
                            "--out_dir", str(ngp_dataset)
                        ], cwd=project_root)

                    run([
                        base_python,
                        str(Path(__file__).with_name("05_run_instant_ngp.py")),
                        "--repo_root", str(project_root / "models" / "instant-ngp"),
                        "--dataset", str(ngp_dataset),
                        "--out_dir", str(model_out),
                        "--scene_name", f"ngp_{mode}_{count}",
                        "--extra_args", "--save_mesh", str(model_out / "ngp_mesh.obj"), "--marching_cubes_res", "256"
                    ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] NGP {mode} falló: {e}")
            else:
                print(f"Instant-NGP {mode} ya existe.")

    print_header("Pipeline Completado")
    print("Todos los modelos generados y guardados.", flush=True)

if __name__ == "__main__":
    main()
