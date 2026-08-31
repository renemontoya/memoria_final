import argparse
import subprocess
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", required=True)
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    
    image_path = Path(args.image_path).resolve()
    out_dir = Path(args.out_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable,
        str(repo_root / "test_wonder3d.py"), 
        "--config", "configs/mvdiffusion-joint-ortho-6views.yaml",
        "--image", str(image_path),
        "--out_dir", str(out_dir)
    ]
    print(f"Running Wonder3D: {' '.join(cmd)}")
    try:
        subprocess.check_call(cmd, cwd=repo_root)
    except Exception as e:
        print(f"Warning: Wonder3D execution needs specific testing setup. Error: {e}")

if __name__ == "__main__":
    main()
