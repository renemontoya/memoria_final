import argparse
import shutil
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO, SAM

def process_directory(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    images = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png')) + list(input_dir.glob('*.jpeg'))
    
    if not images:
        print(f"Skipping segmentation, no images found in {input_dir}")
        return
        
    print("Loading YOLO OpenImages (for Tree detection) and MobileSAM (for segmentation)...")
    yolo_model = YOLO('yolov8n-oiv7.pt')
    sam_model = SAM('mobile_sam.pt')
        
    for img_path in images:
        out_path = output_dir / (img_path.stem + ".png")
        print(f"Segmenting {img_path.name}...")
        try:
            # Read image
            orig_img = cv2.imread(str(img_path))
            orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            h, w = orig_img.shape[:2]
            
            # Detect objects using YOLO
            yolo_results = yolo_model(orig_img_rgb, verbose=False)
            
            # Find the highest confidence bounding box for the "Tree" class
            # In yolov8n-oiv7.pt, class 553 is 'Tree', 364 is 'Palm tree', 112 is 'Christmas tree'
            tree_classes = [112, 364, 553, 554] 
            
            best_box = None
            best_conf = -1
            
            if len(yolo_results) > 0 and yolo_results[0].boxes is not None:
                boxes = yolo_results[0].boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    if cls_id in tree_classes and conf > best_conf:
                        best_conf = conf
                        best_box = box.xyxy[0].cpu().numpy().tolist() # [x1, y1, x2, y2]
            
            # If no tree is detected, fallback to center point prompt
            if best_box is None:
                print(f"  -> YOLO did not detect a tree. Falling back to center point prompt.")
                center_x, center_y = int(w / 2), int(h / 2)
                sam_results = sam_model(
                    source=orig_img_rgb, 
                    points=[center_x, center_y], 
                    labels=[1],
                    device='cpu',
                    retina_masks=True,
                    verbose=False
                )
            else:
                print(f"  -> YOLO detected tree with confidence {best_conf:.2f}. Using bounding box prompt.")
                sam_results = sam_model(
                    source=orig_img_rgb, 
                    bboxes=best_box,
                    device='cpu',
                    retina_masks=True,
                    verbose=False
                )
            
            # Extract the mask
            if len(sam_results) > 0 and sam_results[0].masks is not None:
                mask_data = sam_results[0].masks.data
                mask = mask_data[0].cpu().numpy()
                mask = (mask * 255).astype(np.uint8)
                
                # Resize mask to original image size if needed
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    
                # Create RGBA image with transparent background
                rgba_img = np.dstack((orig_img_rgb, mask))
                Image.fromarray(rgba_img).save(out_path)
            else:
                print(f"Warning: No mask found for {img_path.name}")
                # Fallback: copy original image
                shutil.copy2(img_path, out_path)
                
        except Exception as e:
            print(f"Warning: Failed to segment {img_path.name}: {e}")
            import traceback
            traceback.print_exc()
        
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    
    process_directory(Path(args.images_dir), Path(args.out_dir))
    print(f"Saved segmented images to {args.out_dir}")
