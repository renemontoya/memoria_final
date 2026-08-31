import argparse
import json
from pathlib import Path


def evenly_spaced(items, count):
    if len(items) <= count:
        return items
    if count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (count - 1)
    indices = [round(i * step) for i in range(count)]
    return [items[i] for i in indices]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree_dir", required=True)
    ap.add_argument("--num_views", type=int, default=3, choices=[2, 3])
    ap.add_argument("--out_name", default="selected_views.json")
    args = ap.parse_args()

    tree_dir = Path(args.tree_dir)
    images = sorted((tree_dir / "images").glob("*"))
    images = [p.resolve() for p in images if p.is_file()]
    if len(images) < args.num_views:
        raise SystemExit(f"Tree only has {len(images)} images, need {args.num_views}")

    selected = evenly_spaced(images, args.num_views)
    payload = {
        "tree_dir": str(tree_dir.resolve()),
        "num_views": args.num_views,
        "selected_views": [str(p) for p in selected],
    }
    out_path = tree_dir / args.out_name
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved selected views: {out_path}")
