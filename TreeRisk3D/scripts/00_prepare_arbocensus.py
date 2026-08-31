import argparse
import csv
import json
import re
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".wmv"}


def normalize_tree_id(value):
    return str(value).strip()


def sanitize_tree_id(value):
    value = normalize_tree_id(value)
    match = re.match(r"^\d+", value)
    return match.group(0) if match else ""


def parse_media_name(path):
    stem = Path(path).stem
    parts = stem.split("-")
    tree_id = normalize_tree_id(parts[0])
    media_index = 0
    if len(parts) > 1:
        try:
            media_index = int(parts[1])
        except ValueError:
            media_index = 0
    return tree_id, media_index


def load_metadata(metadata_path, id_column):
    rows = {}
    path_obj = Path(metadata_path)
    csv_files = path_obj.glob("*.csv") if path_obj.is_dir() else [path_obj]

    for csv_file in csv_files:
        sample = csv_file.read_text(encoding="utf-8-sig", errors="replace")[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel

        with open(csv_file, newline="", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f, dialect=dialect)
            if not reader.fieldnames:
                continue
            normalized_names = {name.strip(): name for name in reader.fieldnames if name}
            chosen_id_column = normalized_names.get(id_column, id_column)
            for row in reader:
                tree_id = sanitize_tree_id(row.get(chosen_id_column, ""))
                if tree_id:
                    rows[tree_id] = row
    return rows


def collect_files(root, exts):
    if not root:
        return {}
    root = Path(root)
    grouped = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        tree_id, media_index = parse_media_name(path)
        grouped.setdefault(tree_id, []).append((media_index, path.parent.name, path.resolve()))

    ordered = {}
    for tree_id, items in grouped.items():
        ordered[tree_id] = [path for _, _, path in sorted(items, key=lambda item: (item[0], item[1], str(item[2])))]
    return ordered


def unique_flat_destination(images_dir, src_path):
    src_path = Path(src_path)
    candidate = images_dir / src_path.name
    if not candidate.exists():
        return candidate
    return images_dir / f"{src_path.stem}__{src_path.parent.name}{src_path.suffix.lower()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_csv", required=True, help="Ruta al CSV o a la carpeta con CSVs")
    ap.add_argument("--id_column", default="Id", help="Nombre de la columna del ID en tu CSV")
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--video_root", default="")
    ap.add_argument("--out_root", default="../data/arbocensus/trees")
    args = ap.parse_args()

    metadata = load_metadata(args.metadata_csv, args.id_column)
    image_map = collect_files(args.image_root, IMAGE_EXTS)
    video_map = collect_files(args.video_root, VIDEO_EXTS)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    tree_ids = sorted(set(image_map.keys()) | set(video_map.keys()))

    for tree_id in tree_ids:
        row = metadata.get(tree_id, {})
        tree_dir = out_root / tree_id
        images_dir = tree_dir / "images"
        video_dir = tree_dir / "video"
        images_dir.mkdir(parents=True, exist_ok=True)
        video_dir.mkdir(parents=True, exist_ok=True)

        entry = {
            "tree_id": tree_id,
            "species": row.get("species", row.get("species_name", row.get("Especie", ""))),
            "metadata": row,
            "images": [],
            "videos": [],
        }

        for idx, img_path in enumerate(image_map.get(tree_id, [])):
            img_path = Path(img_path)
            dest_img = unique_flat_destination(images_dir, img_path)
            if not dest_img.exists():
                shutil.copy2(img_path, dest_img)
            entry["images"].append(
                {
                    "source": str(img_path),
                    "prepared": str(dest_img),
                    "view_index": idx,
                    "source_group": img_path.parent.name,
                }
            )

        for idx, vid_path in enumerate(video_map.get(tree_id, [])):
            vid_path = Path(vid_path)
            source_group = vid_path.parent.name
            dest_vid = video_dir / vid_path.name
            if dest_vid.exists():
                dest_vid = video_dir / f"{vid_path.stem}__{source_group}{vid_path.suffix.lower()}"
            if not dest_vid.exists():
                shutil.copy2(vid_path, dest_vid)
            entry["videos"].append(
                {
                    "source": str(vid_path),
                    "prepared": str(dest_vid),
                    "view_index": idx,
                    "source_group": source_group,
                }
            )

        (tree_dir / "metadata.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        (tree_dir / "manifest.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest.append(entry)

    (out_root.parent / "arbocensus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Prepared {len(manifest)} trees in {out_root}")
