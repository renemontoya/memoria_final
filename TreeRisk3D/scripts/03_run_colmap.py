import argparse
import subprocess
from pathlib import Path


def run(cmd):
    print(" ".join(str(c) for c in cmd))
    subprocess.check_call(cmd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--colmap_bin", default="colmap")
    ap.add_argument("--camera_model", default="SIMPLE_RADIAL")
    ap.add_argument("--dense", action="store_true", help="Run dense reconstruction (MVS)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    sparse_dir = out_dir / "sparse"
    dense_dir = out_dir / "dense"
    db_path = out_dir / "database.db"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)
    
    if db_path.exists():
        db_path.unlink()

    run([
        args.colmap_bin,
        "feature_extractor",
        "--database_path", db_path,
        "--image_path", Path(args.images),
        "--ImageReader.camera_model", args.camera_model,
        "--SiftExtraction.estimate_affine_shape", "1",
        "--SiftExtraction.domain_size_pooling", "1",
    ])
    run([
        args.colmap_bin,
        "exhaustive_matcher",
        "--database_path", db_path,
    ])
    run([
        args.colmap_bin,
        "mapper",
        "--database_path", db_path,
        "--image_path", Path(args.images),
        "--output_path", sparse_dir,
    ])
    
    # Convertir el modelo .bin a .ply para poder verlo en 3D
    model_0_dir = sparse_dir / "0"
    if model_0_dir.exists():
        ply_out = model_0_dir / "points3D.ply"
        run([
            args.colmap_bin,
            "model_converter",
            "--input_path", model_0_dir,
            "--output_path", ply_out,
            "--output_type", "PLY"
        ])
        print(f"COLMAP sparse reconstruido y convertido a PLY en {ply_out}")
        
        if args.dense:
            print("\nIniciando Reconstrucción Densa (esto tomará bastante tiempo)...")
            run([
                args.colmap_bin,
                "image_undistorter",
                "--image_path", Path(args.images),
                "--input_path", model_0_dir,
                "--output_path", dense_dir,
                "--output_type", "COLMAP",
                "--max_image_size", "1000"
            ])
            run([
                args.colmap_bin,
                "patch_match_stereo",
                "--workspace_path", dense_dir,
                "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency", "true"
            ])
            dense_ply = dense_dir / "fused.ply"
            run([
                args.colmap_bin,
                "stereo_fusion",
                "--workspace_path", dense_dir,
                "--workspace_format", "COLMAP",
                "--input_type", "geometric",
                "--output_path", dense_ply
            ])
            print(f"COLMAP dense reconstruido en {dense_ply}")
    else:
        print("COLMAP no logró generar el modelo (carpeta 0 no existe).")

