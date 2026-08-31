import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh


def add_repo_to_path(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    croco_root = repo_root / "croco"
    if croco_root.exists():
        sys.path.insert(0, str(croco_root))


def flatten_scene_points(scene):
    pts3d = scene.get_pts3d()
    masks = scene.get_masks()
    imgs = scene.imgs

    all_points = []
    all_colors = []
    for pts, mask, img in zip(pts3d, masks, imgs):
        pts_np = pts.detach().cpu().numpy() if hasattr(pts, "detach") else np.asarray(pts)
        mask_np = mask.detach().cpu().numpy().astype(bool) if hasattr(mask, "detach") else np.asarray(mask).astype(bool)
        img_np = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if img_np.ndim == 3 and img_np.shape[0] == 3 and img_np.shape[-1] != 3:
            img_np = np.moveaxis(img_np, 0, -1)
        img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        if img_np.shape[:2] != mask_np.shape:
            raise RuntimeError(f"Image/mask shape mismatch: {img_np.shape} vs {mask_np.shape}")

        all_points.append(pts_np[mask_np])
        all_colors.append(img_np[mask_np])

    if not all_points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    return np.concatenate(all_points, axis=0), np.concatenate(all_colors, axis=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_name", default="naver/DUSt3R_ViTLarge_BaseDecoder_224_linear")
    ap.add_argument("--image_size", type=int, default=224, choices=[224, 512])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--schedule", default="cosine")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    add_repo_to_path(repo_root)

    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

    image_paths = sorted([str(p) for p in images_dir.iterdir() if p.is_file()])
    if len(image_paths) < 2:
        raise SystemExit(f"Need at least 2 images in {images_dir}")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model = AsymmetricCroCo3DStereo.from_pretrained(args.model_name).to(device)
    imgs = load_images(image_paths, size=args.image_size, verbose=True, patch_size=model.patch_size, square_ok=False)
    
    # Para ahorrar memoria RAM/VRAM en grandes cantidades de imágenes, usamos sliding window (swin-8)
    scene_graph_type = "complete" if len(imgs) <= 15 else "swin-8"
    print(f"Generando pares de imágenes usando el grafo: {scene_graph_type}")
    pairs = make_pairs(imgs, scene_graph=scene_graph_type, prefilter=None, symmetrize=True)
    
    output = inference(pairs, model, device, batch_size=args.batch_size, verbose=True)

    mode = GlobalAlignerMode.PointCloudOptimizer if len(imgs) > 2 else GlobalAlignerMode.PairViewer
    
    # Para evitar CUDA Out Of Memory en el Global Aligner, forzamos CPU si hay muchas imágenes
    aligner_device = "cpu" if len(imgs) > 30 else device
    print(f"Ejecutando global_aligner en {aligner_device.upper()}...")
    
    scene = global_aligner(output, device=aligner_device, mode=mode, verbose=True)
    loss = None
    if mode == GlobalAlignerMode.PointCloudOptimizer:
        loss = float(scene.compute_global_alignment(init="mst", niter=args.niter, schedule=args.schedule, lr=0.01))

    points, colors = flatten_scene_points(scene)
    pointcloud = trimesh.PointCloud(points, colors=colors)
    ply_path = out_dir / "dust3r_pointcloud.ply"
    pointcloud.export(ply_path)

    poses = scene.get_im_poses().detach().cpu().numpy().tolist()
    focals = scene.get_focals().detach().cpu().numpy().tolist()
    np.savez_compressed(out_dir / "dust3r_points.npz", points=points, colors=colors)
    (out_dir / "dust3r_poses.json").write_text(
        json.dumps(
            {
                "image_paths": image_paths,
                "poses": poses,
                "focals": focals,
                "mode": str(mode),
                "loss": loss,
                "model_name": args.model_name,
                "image_size": args.image_size,
                "device": device,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved DUSt3R output: {ply_path}")
