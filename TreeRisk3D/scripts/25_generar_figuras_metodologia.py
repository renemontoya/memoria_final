import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pathlib import Path

def create_pipeline_diagram(out_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    
    # Define blocks
    blocks = [
        {"name": "Ingesta de Datos\n(Video / Imágenes)", "pos": (0.5, 3), "color": "#E3F2FD"},
        {"name": "Extracción de Frames\n(FFmpeg)", "pos": (3.5, 3), "color": "#BBDEFB"},
        {"name": "Aislamiento Semántico\n(YOLOv8 + MobileSAM)", "pos": (6.5, 3), "color": "#90CAF9"},
        {"name": "Verificación Manual\n(Human-in-the-Loop)", "pos": (9.5, 3), "color": "#FFCC80"},
        
        {"name": "COLMAP\n(SfM / MVS Clásico)", "pos": (3.5, 1.5), "color": "#C8E6C9"},
        {"name": "DUSt3R\n(Regresión Feed-Forward)", "pos": (6.5, 1.5), "color": "#A5D6A7"},
        {"name": "Instant-NGP\n(Campos Radiantes - NeRF)", "pos": (9.5, 1.5), "color": "#81C784"},
        
        {"name": "Meshing y Limpieza\n(Poisson / SOR / Open3D)", "pos": (6.5, 0), "color": "#E1BEE7"},
        {"name": "Evaluación Topológica\n(Chamfer / Hausdorff / F-Score)", "pos": (9.5, 0), "color": "#D1C4E9"}
    ]
    
    # Draw blocks
    box_w = 2.4
    box_h = 1.0
    for b in blocks:
        x, y = b["pos"]
        rect = patches.FancyBboxPatch((x - box_w/2, y - box_h/2), box_w, box_h, 
                                      boxstyle="round,pad=0.1", fc=b["color"], ec="black", lw=1.5)
        ax.add_patch(rect)
        ax.text(x, y, b["name"], ha='center', va='center', fontsize=10, fontweight='bold')
        
    # Draw arrows
    def draw_arrow(start, end, rad="0.0"):
        ax.annotate("",
                    xy=end, xycoords='data',
                    xytext=start, textcoords='data',
                    arrowprops=dict(arrowstyle="->", color="black", lw=2, connectionstyle=f"arc3,rad={rad}"))
                    
    draw_arrow((1.7, 3), (2.3, 3))
    draw_arrow((4.7, 3), (5.3, 3))
    draw_arrow((7.7, 3), (8.3, 3))
    
    # Flow to reconstruction models
    draw_arrow((9.5, 2.5), (9.5, 2.0)) # A NGP
    draw_arrow((8.5, 2.5), (6.5, 2.0), rad="0.2") # A DUSt3R
    draw_arrow((7.5, 2.5), (3.5, 2.0), rad="0.3") # A COLMAP
    
    # Flow from models to Meshing
    draw_arrow((3.5, 1.0), (5.3, 0.5), rad="-0.2")
    draw_arrow((6.5, 1.0), (6.5, 0.5))
    draw_arrow((9.5, 1.0), (7.7, 0.5), rad="0.2")
    
    # Flow from meshing to eval
    draw_arrow((7.7, 0), (8.3, 0))
    
    plt.title("Arquitectura General y Flujo de Datos de TreeRisk3D", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(out_dir / 'diagrama_pipeline.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_metrics_diagram(out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Distancia de Chamfer
    ax1.axis('off')
    ax1.set_title("Distancia de Chamfer\n(Promedio de cercanía global)", fontsize=12, fontweight='bold')
    
    x1 = np.linspace(1, 4, 10)
    y1 = np.sin(x1) + 2
    x2 = np.linspace(1, 4, 10)
    y2 = np.sin(x2) + 1.5
    
    ax1.plot(x1, y1, 'o-', color='blue', label='Nube A (Test)')
    ax1.plot(x2, y2, 's-', color='red', label='Nube B (Ground Truth)')
    
    for i in range(len(x1)):
        ax1.annotate("", xy=(x2[i], y2[i]), xytext=(x1[i], y1[i]),
                     arrowprops=dict(arrowstyle="<->", color="gray", linestyle="--", lw=1))
                     
    ax1.legend(loc="lower right")
    
    # Distancia de Hausdorff
    ax2.axis('off')
    ax2.set_title("Distancia de Hausdorff\n(Sensibilidad al máximo error local)", fontsize=12, fontweight='bold')
    
    x3 = np.linspace(1, 4, 10)
    y3 = np.sin(x3) + 2
    # Crear una anomalía en un punto
    y3[5] += 1.5 
    
    x4 = np.linspace(1, 4, 10)
    y4 = np.sin(x4) + 1.5
    
    ax2.plot(x3, y3, 'o-', color='blue', label='Nube A (Test con Ruido)')
    ax2.plot(x4, y4, 's-', color='red', label='Nube B (Ground Truth)')
    
    # Arrow only for the max distance
    ax2.annotate("", xy=(x4[5], y4[5]), xytext=(x3[5], y3[5]),
                 arrowprops=dict(arrowstyle="<->", color="black", lw=2))
    ax2.text((x3[5]+x4[5])/2 + 0.1, (y3[5]+y4[5])/2, "Máxima Discrepancia\n(Hausdorff)", fontsize=10, fontweight='bold')
    
    ax2.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(out_dir / 'diagrama_metricas.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    out_dir = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales\figuras_metodologia")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generando diagrama del pipeline...")
    create_pipeline_diagram(out_dir)
    print("Generando diagrama de métricas...")
    create_metrics_diagram(out_dir)
    print("Figuras generadas exitosamente.")
