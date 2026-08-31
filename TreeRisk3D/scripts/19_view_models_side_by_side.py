import argparse
from pathlib import Path
import open3d as o3d
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, help="Directorio principal de resultados")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.exists():
        print(f"No existe el directorio: {out_dir}")
        return

    # Buscar todas las mallas .obj en las carpetas de modelos
    obj_files = []
    for model_dir in out_dir.glob("model_*"):
        if model_dir.is_dir():
            for obj in model_dir.glob("*.obj"):
                if "raw" not in obj.name:
                    obj_files.append(obj)

    if not obj_files:
        print("No se encontraron modelos 3D (.obj) para visualizar.")
        return

    print(f"Se encontraron {len(obj_files)} modelos. Cargando...")

    geometries = []
    offset_x = 0.0
    spacing = 1.5  # Espacio entre modelos normalizados

    colors = [
        [0.8, 0.4, 0.4], # Rojo pastel
        [0.4, 0.8, 0.4], # Verde pastel
        [0.4, 0.4, 0.8], # Azul pastel
        [0.8, 0.8, 0.4], # Amarillo pastel
    ]

    for idx, obj_path in enumerate(obj_files):
        print(f"Cargando {obj_path.name}...")
        mesh = o3d.io.read_triangle_mesh(str(obj_path))
        if mesh.is_empty():
            continue
        
        # 1. Centrar y Normalizar escala a 1.0
        center = mesh.get_center()
        mesh.translate(-center)
        max_bound = mesh.get_max_bound()
        min_bound = mesh.get_min_bound()
        scale = max(max_bound - min_bound)
        if scale > 0:
            mesh.scale(1.0 / scale, center=(0, 0, 0))
            
        # 2. Rellenar color y calcular normales suaves para que se vea como un modelo 3D sólido (Renderizado "Clay")
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(colors[idx % len(colors)])
        
        # 3. Trasladar al lado correspondiente
        mesh.translate(np.array([offset_x, 0, 0]))
        
        geometries.append(mesh)
        offset_x += 1.0 + spacing

    if not geometries:
        print("No se pudo cargar ningún modelo válido.")
        return

    print("Abriendo visualizador. Todos los modelos están normalizados al mismo tamaño.")
    
    # Opcional: Crear un material para que se vea más sólido
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Comparación de Modelos (Mismo Tamaño)", width=1280, height=720)
    for geom in geometries:
        vis.add_geometry(geom)
    
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.15]) # Fondo oscuro
    opt.mesh_show_wireframe = False
    opt.mesh_shade_option = o3d.visualization.MeshShadeOption.Color
    
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    main()
