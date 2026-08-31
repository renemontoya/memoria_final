import argparse
from pathlib import Path
from rembg import remove
from PIL import Image

def process_directory(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    images = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png')) + list(input_dir.glob('*.jpeg'))
    
    if not images:
        print(f"Skipping segmentation, no images found in {input_dir}")
        return
        
    for img_path in images:
        out_path = output_dir / (img_path.stem + ".png")
        print(f"Segmenting {img_path.name}...")
        try:
            input_image = Image.open(img_path)
            # Remove background using U2Net general use model and strict alpha matting for trees
            output_image = remove(
                input_image, 
                alpha_matting=True, 
                alpha_matting_foreground_threshold=240, 
                alpha_matting_background_threshold=10, 
                alpha_matting_erode_size=5
            )
            output_image.save(out_path)
        except Exception as e:
            print(f"Warning: Failed to segment {img_path.name}: {e}")
        
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    
    process_directory(Path(args.images_dir), Path(args.out_dir))
    print(f"Saved segmented images to {args.out_dir}")
