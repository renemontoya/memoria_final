import argparse
import json
import os
import subprocess
from pathlib import Path


def resolve_executable(repo_root: Path) -> Path:
    candidates = [
        repo_root / "build" / "testbed.exe",
        repo_root / "build" / "instant-ngp.exe",
        repo_root / "build" / "Instant-NGP-for-RTX-3000-and-4000" / "instant-ngp.exe",
        repo_root / "build" / "Instant-NGP-for-RTX-2000" / "instant-ngp.exe",
        repo_root / "build" / "Instant-NGP-for-GTX-1000" / "instant-ngp.exe",
        repo_root / "build" / "Instant-NGP-for-RTX-5000" / "instant-ngp.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No Instant-NGP executable found under build/")


def has_pyngp_binding(repo_root: Path) -> bool:
    candidates = list((repo_root / "build").glob("pyngp*.pyd")) + list((repo_root / "build").glob("pyngp*.so"))
    return len(candidates) > 0


def write_manual_launcher(exe: Path, dataset: Path, out_dir: Path):
    launcher = out_dir / "launch_instant_ngp_manual.bat"
    launcher.write_text(
        "\n".join(
            [
                "@echo off",
                f"cd /d \"{exe.parent}\"",
                f"\"{exe}\" \"{dataset}\"",
            ]
        ),
        encoding="utf-8",
    )
    return launcher


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scene_name", default="tree_scene")
    ap.add_argument("--n_steps", type=int, default=3500)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--extra_args", nargs="*", default=[])
    args, unknown = ap.parse_known_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(args.repo_root)
    dataset = Path(args.dataset)
    exe = resolve_executable(repo_root)

    launcher = write_manual_launcher(exe, dataset, out_dir)

    if args.gui or "--gui" in args.extra_args:
        print("\n\n>>> AUTO-LAUNCHING INSTANT-NGP GUI <<<", flush=True)
        print("Please train it manually, click 'Export Mesh', and close the window to continue the pipeline.", flush=True)
        subprocess.Popen([str(launcher)], shell=True).wait()
        
        status = {
            "status": "manual_binary_launched",
            "mode": "gui_forced",
            "launcher": str(launcher),
            "dataset": str(dataset),
            "executable": str(exe),
            "note": "GUI was auto-launched and ran interactively.",
        }
    elif has_pyngp_binding(repo_root):
        cmd = [
            os.fspath(Path(args.repo_root).resolve().parent.parent / ".venv" / "Scripts" / "python.exe"),
            str(repo_root / "scripts" / "run.py"),
            "--scene", str(dataset),
            "--save_snapshot", str(out_dir / f"{args.scene_name}.msgpack"),
            "--n_steps", str(args.n_steps),
        ]
        cmd.extend(args.extra_args)
        print(" ".join(str(c) for c in cmd))
        subprocess.check_call(cmd, cwd=args.repo_root)
        status = {"status": "trained", "mode": "python_bindings", "snapshot": str(out_dir / f"{args.scene_name}.msgpack")}
    else:
        print("\n\n>>> AUTO-LAUNCHING INSTANT-NGP GUI <<<", flush=True)
        print("Please train it manually, click 'Export Mesh', and close the window to continue the pipeline.", flush=True)
        subprocess.Popen([str(launcher)], shell=True).wait()
        
        status = {
            "status": "manual_binary_launched",
            "mode": "prebuilt_executable_only",
            "launcher": str(launcher),
            "dataset": str(dataset),
            "executable": str(exe),
            "note": "GUI was auto-launched and ran interactively.",
        }

    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (out_dir / "run_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
