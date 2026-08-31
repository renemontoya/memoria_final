import argparse
import subprocess
import sys
import shutil
from pathlib import Path

def run(cmd, cwd=None, env=None):
    print(f"\n>>> EJECUTANDO: {' '.join(str(c) for c in cmd)}")
    subprocess.check_call(cmd, cwd=cwd, env=env)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_path", required=True, help="Archivo de video o carpeta de imágenes")
    ap.add_argument("--out_dir", required=True, help="Carpeta de resultados")
    ap.add_argument("--dust3r_max_frames", type=int, default=150, help="Máximo de frames para DUSt3R (evitar OOM)")
    ap.add_argument("--force_reextract", action="store_true", help="Forzar re-extracción y segmentación")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    scripts_dir = project_root / "scripts"
    
    # Resolviendo Python Binaries (Conda)
    base_python = str(Path.home() / "miniconda3" / "python.exe")
    if not Path(base_python).exists():
        base_python = sys.executable
        
    dust3r_python = str(Path.home() / "miniconda3" / "envs" / "dust3r" / "python.exe")
    if not Path(dust3r_python).exists():
        dust3r_python = "conda run -n dust3r python"  # Fallback

    out_dir = Path(args.out_dir)
    input_path = Path(args.input_path)
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # ------------------------------------------------------------------
    # 0. Extracción y Segmentación
    # ------------------------------------------------------------------
    frames_dir = out_dir / "01_raw_frames"
    segmented_dir = out_dir / "02_segmented_frames"
    
    if args.force_reextract:
        print("Borrando frames y segmentación anterior por petición del usuario...")
        if frames_dir.exists(): shutil.rmtree(frames_dir, ignore_errors=True)
        if segmented_dir.exists(): shutil.rmtree(segmented_dir, ignore_errors=True)
    
    if not segmented_dir.exists() or len(list(segmented_dir.glob("*.*"))) == 0:
        print("\n==================================================")
        print("0. EXTRACCIÓN Y SEGMENTACIÓN")
        print("==================================================")
        if input_path.is_file():
            print(f"Extrayendo frames del video: {input_path.name}")
            run([
                base_python, str(scripts_dir / "02_extract_video_frames.py"),
                "--video", str(input_path),
                "--out_dir", str(frames_dir),
                "--fps", "10",
                "--max_frames", "2000"
            ], cwd=project_root)
            input_for_segmentation = frames_dir
        else:
            input_for_segmentation = input_path
            
        print("Ejecutando Segmentación YOLO+SAM...")
        run([
            base_python, str(scripts_dir / "01d_yolo_sam_segment.py"),
            "--images_dir", str(input_for_segmentation),
            "--out_dir", str(segmented_dir)
        ], cwd=project_root)
        
        # Pausar para que la GUI intercepte y le pida al usuario verificar
        print(f"\n[PAUSE_FOR_VERIFICATION]{segmented_dir}\n", flush=True)
        # Esperar input de la GUI para continuar
        sys.stdin.readline()

    images_dir = segmented_dir

    # 1. Preparar subset para DUSt3R (ya que no soporta todas las imágenes)
    dust3r_images_dir = out_dir / f"subset_dust3r_gt_{args.dust3r_max_frames}"
    if not dust3r_images_dir.exists():
        print(f"Creando subset de {args.dust3r_max_frames} imágenes para DUSt3R...")
        dust3r_images_dir.mkdir(parents=True)
        all_frames = sorted(list(images_dir.glob("*.png")))
        total_frames = len(all_frames)
        if total_frames > 0:
            count = min(total_frames, args.dust3r_max_frames)
            step = max(1, total_frames // count)
            selected = all_frames[::step][:count]
            for idx, img in enumerate(selected):
                shutil.copy2(img, dust3r_images_dir / f"{idx:04d}_{img.name}")

    # ------------------------------------------------------------------
    # 1. COLMAP GT (Todas las imágenes - Denso)
    # ------------------------------------------------------------------
    colmap_gt_dir = out_dir / "model_colmap_gt"
    colmap_obj = colmap_gt_dir / "colmap_mesh_gt.obj"
    colmap_ply = colmap_gt_dir / "dense" / "fused.ply"
    
    if not colmap_ply.exists():
        print("\n==================================================")
        print("1. GENERANDO COLMAP GT (Todas las imágenes - Densa)")
        print("==================================================")
        colmap_exe = project_root / "models" / "colmap" / "bin" / "colmap.exe"
        run([
            base_python, str(scripts_dir / "03_run_colmap.py"),
            "--images", str(images_dir),
            "--out_dir", str(colmap_gt_dir),
            "--colmap_bin", str(colmap_exe),
            "--dense"
        ], cwd=project_root)
        
    if not colmap_obj.exists() and colmap_ply.exists():
        print("\n=== INTERACTIVO: Limpieza y Rellenado COLMAP GT ===")
        run([
            dust3r_python, str(scripts_dir / "09b_interactive_mesher.py"),
            "--input", str(colmap_ply),
            "--output", str(colmap_obj)
        ], cwd=scripts_dir)

    # ------------------------------------------------------------------
    # 2. DUSt3R GT (Máximo seguro)
    # ------------------------------------------------------------------
    dust3r_gt_dir = out_dir / "model_dust3r_gt"
    dust3r_obj = dust3r_gt_dir / "dust3r_mesh_gt.obj"
    dust3r_ply = dust3r_gt_dir / "dust3r_pointcloud.ply"
    
    if not dust3r_ply.exists():
        print("\n==================================================")
        print("2. GENERANDO DUSt3R GT (Máx 150 imágenes)")
        print("==================================================")
        run([
            dust3r_python, str(scripts_dir / "04_run_dust3r.py"),
            "--repo_root", str(project_root / "models" / "dust3r"),
            "--images_dir", str(dust3r_images_dir),
            "--out_dir", str(dust3r_gt_dir),
            "--model_name", "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
            "--image_size", "224"
        ], cwd=project_root)
        
    if not dust3r_obj.exists() and dust3r_ply.exists():
        print("\n=== INTERACTIVO: Limpieza y Rellenado DUSt3R GT ===")
        run([
            dust3r_python, str(scripts_dir / "09b_interactive_mesher.py"),
            "--input", str(dust3r_ply),
            "--output", str(dust3r_obj)
        ], cwd=scripts_dir)

    # ------------------------------------------------------------------
    # 3. Instant-NGP GT (Todas las imágenes)
    # ------------------------------------------------------------------
    ngp_gt_dir = out_dir / "model_instant-ngp_gt"
    ngp_dataset = out_dir / "ngp_dataset_gt"
    ngp_obj_raw = ngp_gt_dir / "ngp_raw.obj"
    ngp_obj_final = ngp_gt_dir / "ngp_mesh_gt.obj"
    
    # Paso A: Obtener Poses de COLMAP para NGP
    if not (ngp_dataset / "transforms.json").exists() or not (ngp_dataset / "images").exists():
        print("\n==================================================")
        print("3A. PREPARANDO DATASET NGP DESDE COLMAP GT")
        print("==================================================")
        ngp_dataset.mkdir(parents=True, exist_ok=True)
        
        colmap_sparse_dir = colmap_gt_dir / "sparse" / "0"
        cameras_txt = colmap_sparse_dir / "cameras.txt"
        
        # Convertir .bin a .txt si no existe
        if not cameras_txt.exists():
            colmap_exe = project_root / "models" / "colmap" / "bin" / "colmap.exe"
            print("  Convirtiendo modelo COLMAP .bin a .txt...")
            run([
                str(colmap_exe), "model_converter",
                "--input_path", str(colmap_sparse_dir),
                "--output_path", str(colmap_sparse_dir),
                "--output_type", "TXT"
            ])
            
        ngp_images_dir = ngp_dataset / "images"
        if not ngp_images_dir.exists():
            print("  Copiando imágenes para dataset de NGP...")
            import shutil
            shutil.copytree(images_dir, ngp_images_dir)
            
        # Ejecutar colmap2nerf.py de Instant-NGP usando las poses exportadas
        ngp_repo = project_root / "models" / "instant-ngp"
        run([
            base_python, str(ngp_repo / "scripts" / "colmap2nerf.py"),
            "--images", "images",
            "--text", str(colmap_sparse_dir),
            "--aabb_scale", "16",
            "--out", "transforms.json"
        ], cwd=ngp_dataset)
        
        # FIX: colmap2nerf.py a veces escribe rutas absolutas rotas basadas en el texto de COLMAP.
        # Vamos a forzar que todas las rutas sean relativas ("images/nombre.png")
        import json
        import os
        transforms_path = ngp_dataset / "transforms.json"
        if transforms_path.exists():
            with open(transforms_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            for frame in data.get("frames", []):
                basename = os.path.basename(frame["file_path"])
                frame["file_path"] = f"images/{basename}"
                
            with open(transforms_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            print("  Rutas en transforms.json corregidas a formato relativo.")
        
    # Paso B: Entrenar NGP interactivamente y exportar malla
    if not ngp_obj_raw.exists() and (ngp_dataset / "transforms.json").exists():
        print("\n==================================================")
        print("3B. ENTRENANDO INSTANT-NGP GT")
        print("==================================================")
        print("!!! ATENCIÓN !!!")
        print("La interfaz de Instant-NGP se abrirá.")
        print("1. Deja que el modelo entrene hasta que se vea nítido.")
        print(f"2. Haz clic en 'Export Mesh' y guárdala como: {ngp_obj_raw}")
        print("3. Cierra la ventana de Instant-NGP para continuar.")
        run([
            base_python, str(scripts_dir / "05_run_instant_ngp.py"),
            "--repo_root", str(project_root / "models" / "instant-ngp"),
            "--dataset", str(ngp_dataset),
            "--out_dir", str(ngp_gt_dir),
            "--gui"
        ], cwd=project_root)
        
        # Check if user saved the mesh
        if not ngp_obj_raw.exists():
            print(f"[ERROR] No guardaste el archivo como {ngp_obj_raw}. Por favor, renombra el archivo que guardaste o vuelve a intentarlo.")

    # Paso C: Limpiar Malla de NGP interactiva
    if not ngp_obj_final.exists() and ngp_obj_raw.exists():
        print("\n=== INTERACTIVO: Limpieza y Rellenado Instant-NGP GT ===")
        # NGP outputs a very messy mesh, we can treat it as a point cloud, crop it, and remesh with Poisson to make it printable.
        run([
            dust3r_python, str(scripts_dir / "09b_interactive_mesher.py"),
            "--input", str(ngp_obj_raw),
            "--output", str(ngp_obj_final)
        ], cwd=scripts_dir)

    print("\n==================================================")
    print("¡PIPELINE DE GROUND TRUTH FINALIZADO!")
    print("Los modelos imprimibles finales son:")
    print(f" - {colmap_obj}")
    print(f" - {dust3r_obj}")
    print(f" - {ngp_obj_final}")
    print("==================================================")

if __name__ == "__main__":
    main()
