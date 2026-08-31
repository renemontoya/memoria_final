import argparse
from pathlib import Path
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import numpy as np
import time

def manual_clean(pcd):
    print("========================================")
    print("Iniciando modo de limpieza por clics...")
    print("INSTRUCCIONES CLAVES PARA BORRAR EL RUIDO:")
    print("  1. Navega usando el ratón para ver bien el árbol.")
    print("  2. Mantén presionado SHIFT + Clic Izquierdo sobre los puntos 'basura' o ruido.")
    print("  3. Verás que se pone una marca en cada punto seleccionado.")
    print("  4. Al terminar, cierra esta ventana (la X roja). El sistema borrará los puntos que tocaste.")
    print("========================================")
    
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="SHIFT+Clic para seleccionar ruido. Cierra la ventana al terminar.", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()
    
    picked = vis.get_picked_points()
    if not picked:
        return pcd
        
    print(f"Seleccionaste {len(picked)} puntos de ruido. Eliminando clusters cercanos...")
    
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    indices_to_remove = set()
    radius = 0.1 # radio de eliminación alrededor de cada clic (ajustable)
    
    for idx in picked:
        point = np.asarray(pcd.points)[idx]
        [k, idxs, _] = pcd_tree.search_radius_vector_3d(point, radius)
        indices_to_remove.update(idxs)
        
    all_indices = set(range(len(pcd.points)))
    indices_to_keep = list(all_indices - indices_to_remove)
    
    cleaned = pcd.select_by_index(indices_to_keep)
    return cleaned

class InteractiveMesher:
    def __init__(self, pcd, depth=9):
        self.pcd = pcd
        self.depth = depth
        
        # Downsample si es muy grande
        max_points = 500000
        if len(self.pcd.points) > max_points:
            self.pcd = self.pcd.random_down_sample(max_points / len(self.pcd.points))
            
        self.pcd.estimate_normals()
        try:
            self.pcd.orient_normals_consistent_tangent_plane(50)
        except:
            pass
            
        self.final_mesh = None

        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window("Generador de Malla 3D", 1280, 720)
        
        self.widget3d = gui.SceneWidget()
        self.widget3d.scene = rendering.Open3DScene(self.window.renderer)
        self.widget3d.scene.set_background([0.2, 0.2, 0.2, 1.0])
        
        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
        
        # Algoritmo
        self.panel.add_child(gui.Label("1. Tipo de Malla"))
        self.combo = gui.Combobox()
        self.combo.add_item("Poisson (Sólido/Burbuja para rellenar)")
        self.combo.add_item("Alpha Shape (Calcado exacto a los puntos)")
        self.combo.set_on_selection_changed(self.on_combo_change)
        self.panel.add_child(self.combo)
        
        # Slider
        self.panel.add_child(gui.Label("2. Ajustar Grosor/Relleno"))
        self.slider = gui.Slider(gui.Slider.DOUBLE)
        self.slider.set_limits(0.01, 0.5)  # Valores iniciales para Alpha Shape
        self.slider.double_value = 0.05
        self.slider.set_on_value_changed(self.on_slider_change)
        self.panel.add_child(self.slider)
        
        # Botón Calcular
        self.btn_calc = gui.Button("Previsualizar Malla")
        self.btn_calc.set_on_clicked(self.on_calc)
        self.panel.add_child(self.btn_calc)
        
        self.panel.add_child(gui.Label("======================="))
        
        self.btn_save = gui.Button("Guardar y Continuar")
        self.btn_save.set_on_clicked(self.on_save)
        self.panel.add_child(self.btn_save)
        
        self.window.set_on_layout(self.on_layout)
        self.window.add_child(self.widget3d)
        self.window.add_child(self.panel)
        
        self.material = rendering.MaterialRecord()
        self.material.shader = "defaultLit"
        
        self.poisson_mesh_base = None
        self.poisson_densities = None
        
        self.widget3d.setup_camera(60.0, self.pcd.get_axis_aligned_bounding_box(), self.pcd.get_center())
        
        # Calcular inicial
        self.on_calc()

    def on_layout(self, layout_context):
        r = self.window.content_rect
        panel_width = 350
        self.panel.frame = gui.Rect(r.get_right() - panel_width, r.y, panel_width, r.height)
        self.widget3d.frame = gui.Rect(r.x, r.y, r.width - panel_width, r.height)

    def on_combo_change(self, text, index):
        if index == 1: # Alpha Shape
            self.slider.set_limits(0.01, 0.2)
            self.slider.double_value = 0.05
        else: # Poisson
            self.slider.set_limits(0.0, 0.1)
            self.slider.double_value = 0.02
        self.on_calc()

    def on_slider_change(self, value):
        # Para Alpha Shape, recalcular es rápido, así que lo hacemos al soltar el slider si queremos, pero lo enlazamos al botón para evitar lag.
        pass

    def on_calc(self):
        idx = self.combo.selected_index
        val = self.slider.double_value
        
        try:
            if idx == 1: # Alpha Shape
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(self.pcd, alpha=val)
                if mesh is not None and not mesh.is_empty():
                    mesh.compute_vertex_normals()
                self.final_mesh = mesh
            else: # Poisson
                if self.poisson_mesh_base is None:
                    self.poisson_mesh_base, self.poisson_densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(self.pcd, depth=self.depth)
                    self.poisson_densities = np.asarray(self.poisson_densities)
                    if self.poisson_mesh_base is not None and not self.poisson_mesh_base.is_empty():
                        self.poisson_mesh_base.compute_vertex_normals()
                    
                mesh_copy = type(self.poisson_mesh_base)(self.poisson_mesh_base)
                if val > 0.0 and len(self.poisson_densities) > 0:
                    threshold = np.quantile(self.poisson_densities, val)
                    vertices_to_remove = self.poisson_densities < threshold
                    mesh_copy.remove_vertices_by_mask(vertices_to_remove)
                self.final_mesh = mesh_copy
                
        except Exception as e:
            print(f"Error calculando la malla: {e}")
            self.final_mesh = o3d.geometry.TriangleMesh()
            
        self.widget3d.scene.clear_geometry()
        if self.final_mesh is not None and not self.final_mesh.is_empty() and len(self.final_mesh.triangles) > 0:
            self.widget3d.scene.add_geometry("mesh", self.final_mesh, self.material)
        else:
            print("Advertencia: La malla calculada está vacía. Intenta ajustar el slider.")

    def on_save(self):
        gui.Application.instance.quit()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--depth", type=int, default=9)
    args = ap.parse_args()

    out_path = Path(args.output)
    
    print(f"Leyendo nube de puntos desde {args.input}")
    pcd = o3d.io.read_point_cloud(args.input)
    
    if pcd.is_empty():
        print("Error: La nube de puntos está vacía.")
        return

    # Invertir malla (rotar 180 grados en el eje X) para que el tronco quede hacia arriba
    print("Enderezando el modelo (rotación 180°)...")
    R = pcd.get_rotation_matrix_from_xyz((np.pi, 0, 0))
    pcd.rotate(R, center=(0, 0, 0))

    print("Ejecutando limpieza automática de ruido (Statistical Outlier Removal)...")
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd = pcd.select_by_index(ind)

    # 1. Edición Manual
    pcd = manual_clean(pcd)
    
    # 2. GUI Interactiva para Malla
    app = InteractiveMesher(pcd, depth=args.depth)
    gui.Application.instance.run()
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out_path), app.final_mesh)
    print(f"Malla final guardada en {out_path}")

if __name__ == "__main__":
    main()
