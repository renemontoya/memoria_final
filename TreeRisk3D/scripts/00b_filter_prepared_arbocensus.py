import argparse
import json
import shutil
from pathlib import Path


def image_count(tree_dir):
    images_dir = tree_dir / "images"
    if not images_dir.exists():
        return 0
    return len([p for p in images_dir.iterdir() if p.is_file()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees_root", required=True)
    ap.add_argument("--delete_empty", action="store_true")
    args = ap.parse_args()

    trees_root = Path(args.trees_root).resolve()
    if not trees_root.exists():
        raise SystemExit(f"trees_root not found: {trees_root}")

    kept = []
    removed = []
    for tree_dir in trees_root.iterdir():
        if not tree_dir.is_dir():
            continue
        count = image_count(tree_dir)
        if count <= 0:
            removed.append(str(tree_dir))
            if args.delete_empty:
                shutil.rmtree(tree_dir, ignore_errors=True)
            continue

        manifest_path = tree_dir / "manifest.json"
        payload = {
            "tree_id": tree_dir.name,
            "image_count": count,
        }
        if manifest_path.exists():
            try:
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
                payload.update(previous)
                payload["image_count"] = count
            except Exception:
                pass
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        kept.append(payload)

    filtered_manifest = trees_root.parent / "arbocensus_manifest_filtered.json"
    filtered_manifest.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Trees kept: {len(kept)}")
    print(f"Trees removed or empty: {len(removed)}")
    print(f"Filtered manifest: {filtered_manifest}")
