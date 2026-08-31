import cv2
import numpy as np
import argparse
from pathlib import Path

# Global variables for mouse interactions
rect = (0, 0, 1, 1)
drawing = False
rect_over = False

def draw_rect(event, x, y, flags, param):
    global rect, drawing, rect_over
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        rect = (x, y, 1, 1)
        rect_over = False
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            rect = (rect[0], rect[1], x - rect[0], y - rect[1])
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        rect = (rect[0], rect[1], x - rect[0], y - rect[1])
        x_min = min(rect[0], rect[0] + rect[2])
        y_min = min(rect[1], rect[1] + rect[3])
        w = abs(rect[2])
        h = abs(rect[3])
        # Ensure minimum size to prevent OpenCV crashes
        rect = (max(0, x_min), max(0, y_min), max(5, w), max(5, h))
        rect_over = True

def process_directory(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    images = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png')) + list(input_dir.glob('*.jpeg'))
    
    if not images:
        print(f"[{__file__}] Skipping segmentation, no images found in {input_dir}")
        return

    print("\n" + "="*50)
    print("=== ASISTENTE VISUAL GRABCUT ===")
    print("INSTRUCCIONES PARA LA VENTANA POP-UP:")
    print("1. HAZ CLIC y ARRASTRA para dibujar el RECTANGULO sobre el arbol.")
    print("2. Presiona LA TECLA 'g' para aislar el fondo.")
    print("3. Presiona LA TECLA 's' para Guardar y pasar a la siguiente foto.")
    print("4. Presiona LA TECLA 'n' si deseas saltar la foto (evacua sin cortar).")
    print("5. Presiona LA TECLA 'q' para Cerrar todo en emergencia.")
    print("="*50 + "\n")

    for img_path in images:
        out_path = output_dir / (img_path.stem + ".png")
        if out_path.exists():
            print(f"Skipping {img_path.name}, already segmented.")
            continue
            
        print(f"[PREPARANDO] Abriendo -> {img_path.name}...")
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        win_name = f"Asistente DUST3R - {img_path.name}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 800, 600)  # Safe initial display resolution
        cv2.setMouseCallback(win_name, draw_rect)
        
        global rect, drawing, rect_over
        rect = (0, 0, 1, 1)
        drawing = False
        rect_over = False
        
        mask = np.zeros(img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        output_img = img.copy()
        
        print(">> Ventana mostrada en el escritorio. Esperando recorte.")
        cutout_mode = False
        viz_img = img.copy()
        
        while True:
            if drawing and cutout_mode:
                cutout_mode = False
                
            if cutout_mode:
                display = viz_img.copy()
            else:
                display = img.copy()
                if drawing or rect_over:
                    x, y, w, h = rect
                    cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 3)
            
            cv2.imshow(win_name, display)
            k = cv2.waitKey(10) & 0xFF
            
            if k == ord('q'):
                cv2.destroyAllWindows()
                return
            elif k == ord('n'):
                break
            elif k == ord('g'):
                if rect_over:
                    print("Recortando con Inteligencia (Espera unos segundos)...")
                    try:
                        rx, ry, rw, rh = rect
                        rx = max(0, min(rx, img.shape[1]-2))
                        ry = max(0, min(ry, img.shape[0]-2))
                        rw = max(1, min(rw, img.shape[1] - rx - 1))
                        rh = max(1, min(rh, img.shape[0] - ry - 1))
                        safe_rect = (rx, ry, rw, rh)
                        
                        cv2.grabCut(img, mask, safe_rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
                        mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
                        
                        b, g, r = cv2.split(img)
                        rgba = cv2.merge((b, g, r, mask2 * 255))
                        output_img = rgba
                        
                        viz_img = img.copy()
                        viz_img = viz_img * mask2[:,:,np.newaxis]
                        cutout_mode = True
                        print("!Recorte listo! Si se ve bien, presiona 's'. Si quieres redibujar la caja, haz click sobre la imagen de nuevo y presiona 'g'.")
                    except Exception as e:
                        print(f"Error procesando el corte computacional: {e}")
            elif k == ord('s'):
                if output_img.shape[2] == 4:
                    cv2.imwrite(str(out_path), output_img)
                    print(f"[GUARDADO] Imagen alfa perfecta creada: {out_path.name}")
                    break
                else:         
                    print("!PRECAUCION! Oprime 'g' primero para borrar el fondo. Luego podras apretar 's'.")
                    
        cv2.destroyAllWindows()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    
    process_directory(Path(args.images_dir), Path(args.out_dir))
