import os
import argparse
import subprocess
import sys
import shutil
import time
from pathlib import Path

def run(cmd, cwd=None):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)

def print_header(text):
    print("\n" + "=" * 80, flush=True)
    print(f" {text} ".center(80, "="), flush=True)
    print("=" * 80, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True, help="Carpeta con los videos .MOV o .mp4")
    ap.add_argument("--out_dir", required=True, help="Directorio base donde se guardaran los resultados de todos los arboles")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    
    # Paths base
    base_python = str(Path.home() / "miniconda3" / "python.exe")
    if not Path(base_python).exists():
        base_python = sys.executable

    dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    colmap_bin = str(project_root / "models" / "colmap" / "bin" / "colmap.exe")
    
    videos_dir = Path(args.videos_dir).resolve()
    base_out_dir = Path(args.out_dir).resolve()
    base_out_dir.mkdir(parents=True, exist_ok=True)
    
    videos = sorted(list(videos_dir.glob("*.MOV")) + list(videos_dir.glob("*.mp4")))
    
    print_header(f"Se encontraron {len(videos)} videos para procesar")
    
    # Definición de las muestras
    sample_sizes = [1, 5, 10, 20, 50, 70, 90, 100, 120, 150, 200]
    
    # Límites
    max_gt_frames = 2000
    dust3r_max = 150 # Límite superior para evitar OOM de CUDA
    
    for video_path in videos:
        # El nombre del archivo se usa como ID (ej. "74877 [id=5923]")
        tree_id = video_path.stem 
        print_header(f"Iniciando procesamiento del árbol: {tree_id}")
        
        # Cada árbol tiene su propia carpeta de resultados (thesis_results_autonomous_XXX)
        tree_out_dir = base_out_dir / f"thesis_results_autonomous_{tree_id}"
        tree_out_dir.mkdir(exist_ok=True)
        
        raw_dir = tree_out_dir / "01_raw_frames"
        seg_dir = tree_out_dir / "02_segmented_frames"
        
        # =====================================================================
        # Fase 1: Extracción
        # =====================================================================
        if not raw_dir.exists() or len(list(raw_dir.glob("*.png"))) < 10:
            print(f"-> Extrayendo frames del video {video_path.name}...", flush=True)
            run([
                base_python,
                str(Path(__file__).with_name("02_extract_video_frames.py")),
                "--video", str(video_path),
                "--out_dir", str(raw_dir),
                "--fps", "10", 
                "--max_frames", str(max_gt_frames)
            ], cwd=project_root)
        else:
            print(f"-> Frames ya extraídos para {tree_id}. Saltando extracción.", flush=True)
        
        # =====================================================================
        # Fase 2: Segmentación Automática
        # =====================================================================
        if not seg_dir.exists() or len(list(seg_dir.glob("*.png"))) < 10:
            print(f"-> Segmentando frames (YOLO+SAM) de forma autónoma...", flush=True)
            run([
                base_python,
                str(Path(__file__).with_name("01d_yolo_sam_segment.py")),
                "--images_dir", str(raw_dir),
                "--out_dir", str(seg_dir)
            ], cwd=project_root)
        else:
            print(f"-> Frames ya segmentados para {tree_id}. Saltando segmentación.", flush=True)
            
        all_frames = sorted(list(seg_dir.glob("*.png")))
        total_frames = len(all_frames)
        if total_frames == 0:
            print(f"[ERROR] No hay frames segmentados para {tree_id}. Abortando este árbol.", flush=True)
            continue
            
        print(f"-> Total de frames segmentados disponibles para {tree_id}: {total_frames}", flush=True)
        
        def prepare_subset(count, name):
            subset_dir = tree_out_dir / f"subset_{name}_{count}"
            if not subset_dir.exists():
                subset_dir.mkdir(parents=True)
                step = max(1, total_frames // count)
                selected = all_frames[::step][:count]
                for idx, img in enumerate(selected):
                    shutil.copy2(img, subset_dir / f"{idx:04d}_{img.name}")
            return subset_dir

        # =====================================================================
        # Fase 3: GROUND TRUTH (COLMAP Oro)
        # =====================================================================
        gt_frames = min(total_frames, max_gt_frames)
        colmap_gt_dir = tree_out_dir / "model_colmap_gt"
        subset_gt = prepare_subset(gt_frames, "colmap_gt")
        colmap_gt_mesh = colmap_gt_dir / "colmap_mesh.obj"
        
        if not colmap_gt_mesh.exists():
            print(f"\n---> Generando Ground Truth COLMAP para {tree_id} ({gt_frames} imgs)", flush=True)
            try:
                run([
                    base_python,
                    str(Path(__file__).with_name("03_run_colmap.py")),
                    "--images", str(subset_gt),
                    "--out_dir", str(colmap_gt_dir),
                    "--colmap_bin", colmap_bin
                ], cwd=project_root)
                
                sparse_ply = colmap_gt_dir / "sparse" / "0" / "points3D.ply"
                if sparse_ply.exists():
                    run([
                        dust3r_python if Path(dust3r_python).exists() else base_python,
                        str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                        "--input", str(sparse_ply),
                        "--output", str(colmap_gt_mesh),
                        "--depth", "10" # Mayor resolución octree para el GT (Gold Standard)
                    ], cwd=project_root)
            except Exception as e:
                print(f"[ERROR] Falló GT COLMAP para {tree_id}: {e}", flush=True)
        else:
            print(f"\n---> Ground Truth COLMAP ya existe para {tree_id}.", flush=True)
        
        # =====================================================================
        # Fase 4: EVALUACIÓN FEW-SHOT (Iterar por todas las muestras)
        # =====================================================================
        valid_samples = [s for s in sample_sizes if s <= total_frames]
        
        for count in valid_samples:
            print_header(f"Evaluando muestra de {count} frames para {tree_id}")
            subset_dir = prepare_subset(count, "test")
            
            # -------------------------------------------------------------
            # Modelo: COLMAP TEST
            # -------------------------------------------------------------
            colmap_out = tree_out_dir / f"model_colmap_test_{count}"
            colmap_mesh = colmap_out / "colmap_mesh.obj"
            if not colmap_mesh.exists():
                print(f"--> Ejecutando COLMAP ({count} frames)...", flush=True)
                try:
                    run([
                        base_python,
                        str(Path(__file__).with_name("03_run_colmap.py")),
                        "--images", str(subset_dir),
                        "--out_dir", str(colmap_out),
                        "--colmap_bin", colmap_bin
                    ], cwd=project_root)
                    sparse_ply = colmap_out / "sparse" / "0" / "points3D.ply"
                    if sparse_ply.exists():
                        run([
                            dust3r_python if Path(dust3r_python).exists() else base_python,
                            str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                            "--input", str(sparse_ply),
                            "--output", str(colmap_mesh),
                            "--depth", "9"
                        ], cwd=project_root)
                except Exception as e:
                    print(f"[ERROR] COLMAP test {count} falló para {tree_id}: {e}", flush=True)

            # -------------------------------------------------------------
            # Modelo: DUSt3R TEST
            # -------------------------------------------------------------
            dust3r_poses = tree_out_dir / f"model_dust3r_test_{count}" / "dust3r_poses.json"
            if count <= dust3r_max:
                dust3r_out = tree_out_dir / f"model_dust3r_test_{count}"
                dust3r_mesh = dust3r_out / "dust3r_mesh.obj"
                if not dust3r_mesh.exists():
                    print(f"--> Ejecutando DUSt3R ({count} frames)...", flush=True)
                    try:
                        run([
                            dust3r_python if Path(dust3r_python).exists() else base_python,
                            str(Path(__file__).with_name("04_run_dust3r.py")),
                            "--repo_root", str(project_root / "models" / "dust3r"),
                            "--images_dir", str(subset_dir),
                            "--out_dir", str(dust3r_out),
                            "--model_name", "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
                            "--image_size", "224"
                        ], cwd=project_root)
                        dust3r_ply = dust3r_out / "dust3r_pointcloud.ply"
                        if dust3r_ply.exists():
                            run([
                                dust3r_python if Path(dust3r_python).exists() else base_python,
                                str(Path(__file__).with_name("09_pointcloud_to_mesh.py")),
                                "--input", str(dust3r_ply),
                                "--output", str(dust3r_mesh),
                                "--depth", "9"
                            ], cwd=project_root)
                    except Exception as e:
                        print(f"[ERROR] DUSt3R test {count} falló para {tree_id}: {e}", flush=True)
            else:
                print(f"--> Saltando DUSt3R para {count} frames (excede el máximo seguro de {dust3r_max}).", flush=True)

            # -------------------------------------------------------------
            # Modelo: Instant-NGP TEST (Headless)
            # -------------------------------------------------------------
            if count <= dust3r_max:
                ngp_out = tree_out_dir / f"model_instant-ngp_test_{count}"
                ngp_dataset = tree_out_dir / f"ngp_dataset_test_{count}"
                ngp_mesh = ngp_out / f"test_{count}.obj"
                
                if not ngp_mesh.exists() and dust3r_poses.exists():
                    print(f"--> Ejecutando Instant-NGP ({count} frames) en modo HEADLESS...", flush=True)
                    try:
                        if not ngp_dataset.exists():
                            run([
                                base_python,
                                str(Path(__file__).with_name("02c_build_ngp_dataset_from_dust3r.py")),
                                "--dust3r_poses_json", str(dust3r_poses),
                                "--images_dir", str(subset_dir),
                                "--out_dir", str(ngp_dataset)
                            ], cwd=project_root)
                        
                        ngp_out.mkdir(exist_ok=True)
                        
                        # Ejecutar NGP exportando snapshot y malla sin GUI
                        run([
                            base_python,
                            str(project_root / "models" / "instant-ngp" / "scripts" / "run.py"),
                            "--scene", str(ngp_dataset),
                            "--n_steps", "3500",
                            "--save_mesh", str(ngp_mesh),
                            "--marching_cubes_res", "256",
                            "--save_snapshot", str(ngp_out / f"test_{count}.msgpack")
                        ], cwd=project_root)
                        
                    except Exception as e:
                        print(f"[ERROR] NGP test {count} falló para {tree_id}: {e}", flush=True)
                elif not dust3r_poses.exists():
                    print(f"--> Saltando NGP test {count} porque faltan las poses calculadas por DUSt3R.", flush=True)
                        
        # =====================================================================
        # Fase 5: CALCULO CONSOLIDADO DE METRICAS
        # =====================================================================
        print_header(f"Calculando y Consolidando Métricas para {tree_id}")
        csv_out = tree_out_dir / "metricas_resultados.csv"
        if not csv_out.exists():
            try:
                run([
                    dust3r_python if Path(dust3r_python).exists() else base_python,
                    str(Path(__file__).with_name("17_compute_metrics.py")),
                    "--results_dir", str(tree_out_dir)
                ], cwd=project_root)
            except Exception as e:
                print(f"[ERROR] Falla al calcular métricas para {tree_id}: {e}", flush=True)
        else:
            print(f"Métricas ya calculadas para {tree_id}.", flush=True)
            
    print_header("PROCESAMIENTO MASIVO AUTÓNOMO COMPLETADO")
    print("Por favor revise las carpetas 'thesis_results_autonomous_XXX' para los resultados y archivos CSV.")

if __name__ == "__main__":
    main()
