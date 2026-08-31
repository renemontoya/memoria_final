import argparse
import subprocess
import sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", required=True)
    ap.add_argument("--colmap_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    
    colmap_dir = Path(args.colmap_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable,
        str(repo_root / "train.py"),
        "-s", str(colmap_dir),
        "--workspace", str(out_dir)
    ]
    print(f"Running SuGaR train: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=repo_root)
    
    cmd_extract = [
        sys.executable,
        str(repo_root / "extract_mesh.py"),
        "-s", str(colmap_dir),
        "-m", str(out_dir)
    ]
    print(f"Running SuGaR extract: {' '.join(cmd_extract)}")
    subprocess.check_call(cmd_extract, cwd=repo_root)

if __name__ == "__main__":
    main()
