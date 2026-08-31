import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re

def extract_samples(test_name):
    match = re.search(r'_test_(\d+)', test_name)
    return int(match.group(1)) if match else 0

def extract_model(test_name):
    if "colmap" in test_name: return "COLMAP"
    if "dust3r" in test_name: return "DUSt3R"
    if "instant-ngp" in test_name: return "Instant-NGP"
    return "Unknown"

def generate_graphs():
    base_dir = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales")
    out_dir = base_dir / "graficos_tesis"
    out_dir.mkdir(exist_ok=True)
    
    trees = sorted([d for d in base_dir.iterdir() if d.is_dir() and "thesis_results_autonomous" in d.name])[:5]
    
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    
    all_data = []

    for tree in trees:
        csv_path = tree / "metricas_resultados.csv"
        if not csv_path.exists():
            continue
            
        df = pd.read_csv(csv_path)
        df['Muestras'] = df['Test Model'].apply(extract_samples)
        df['Herramienta'] = df['Test Model'].apply(extract_model)
        df['Arbol'] = tree.name.replace("thesis_results_autonomous_", "")
        all_data.append(df)
        
        # Eliminar las filas con Muestras == 0 (posibles basuras)
        df = df[df['Muestras'] > 0]
        # Ordenar por Muestras para que la linea fluya bien
        df = df.sort_values(by='Muestras')

        # Gráfico F-Score
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='Muestras', y='F-Score (↑)', hue='Herramienta', marker="o", linewidth=2.5)
        plt.title(f'Evolución del F-Score vs N° de Imágenes\n(Árbol {df["Arbol"].iloc[0]})', fontsize=14, pad=15)
        plt.xlabel('Cantidad de Imágenes (Muestras)', fontsize=12)
        plt.ylabel('F-Score (Mayor es mejor)', fontsize=12)
        plt.legend(title='Herramienta')
        plt.tight_layout()
        plt.savefig(out_dir / f'fscore_vs_muestras_{df["Arbol"].iloc[0]}.png', dpi=300)
        plt.close()
        
        # Gráfico Chamfer
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='Muestras', y='Chamfer Distance (↓)', hue='Herramienta', marker="s", linewidth=2.5)
        plt.title(f'Evolución de Distancia Chamfer vs N° de Imágenes\n(Árbol {df["Arbol"].iloc[0]})', fontsize=14, pad=15)
        plt.xlabel('Cantidad de Imágenes (Muestras)', fontsize=12)
        plt.ylabel('Distancia Chamfer (Menor es mejor)', fontsize=12)
        plt.legend(title='Herramienta')
        plt.tight_layout()
        plt.savefig(out_dir / f'chamfer_vs_muestras_{df["Arbol"].iloc[0]}.png', dpi=300)
        plt.close()
        # Gráfico Hausdorff
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='Muestras', y='Hausdorff Distance (↓)', hue='Herramienta', marker="^", linewidth=2.5)
        plt.title(f'Evolución de Distancia Hausdorff vs N° de Imágenes\n(Árbol {df["Arbol"].iloc[0]})', fontsize=14, pad=15)
        plt.xlabel('Cantidad de Imágenes (Muestras)', fontsize=12)
        plt.ylabel('Distancia Hausdorff (Menor es mejor)', fontsize=12)
        plt.legend(title='Herramienta')
        plt.tight_layout()
        plt.savefig(out_dir / f'hausdorff_vs_muestras_{df["Arbol"].iloc[0]}.png', dpi=300)
        plt.close()
        
        # Gráfico Precision
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='Muestras', y='Precision', hue='Herramienta', marker="D", linewidth=2.5)
        plt.title(f'Evolución de Precisión vs N° de Imágenes\n(Árbol {df["Arbol"].iloc[0]})', fontsize=14, pad=15)
        plt.xlabel('Cantidad de Imágenes (Muestras)', fontsize=12)
        plt.ylabel('Precisión (Mayor es mejor)', fontsize=12)
        plt.legend(title='Herramienta')
        plt.tight_layout()
        plt.savefig(out_dir / f'precision_vs_muestras_{df["Arbol"].iloc[0]}.png', dpi=300)
        plt.close()

        # Gráfico Recall
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x='Muestras', y='Recall', hue='Herramienta', marker="v", linewidth=2.5)
        plt.title(f'Evolución de Recall vs N° de Imágenes\n(Árbol {df["Arbol"].iloc[0]})', fontsize=14, pad=15)
        plt.xlabel('Cantidad de Imágenes (Muestras)', fontsize=12)
        plt.ylabel('Recall (Mayor es mejor)', fontsize=12)
        plt.legend(title='Herramienta')
        plt.tight_layout()
        plt.savefig(out_dir / f'recall_vs_muestras_{df["Arbol"].iloc[0]}.png', dpi=300)
        plt.close()
        
    # ====== Gráfico Comparativo 5 Árboles (100 Muestras) ======
    full_df = pd.concat(all_data, ignore_index=True)
    df_100 = full_df[full_df['Muestras'] == 100].copy()
    
    # Simplificar nombres de los árboles
    df_100['Arbol_Corto'] = df_100['Arbol'].apply(lambda x: x.split(" ")[0])
    
    # F-Score Comparativo Barplot
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_100, x='Arbol_Corto', y='F-Score (↑)', hue='Herramienta', palette="viridis")
    plt.title('Comparativa de F-Score entre 5 Especímenes (usando 100 imágenes)', fontsize=16, pad=15)
    plt.xlabel('Especímenes (ID)', fontsize=12)
    plt.ylabel('F-Score (Mayor es mejor)', fontsize=12)
    plt.legend(title='Herramienta')
    plt.tight_layout()
    plt.savefig(out_dir / 'comparativa_global_fscore_100.png', dpi=300)
    plt.close()
    
    # Chamfer Comparativo Barplot
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_100, x='Arbol_Corto', y='Chamfer Distance (↓)', hue='Herramienta', palette="magma")
    plt.title('Comparativa de Distancia Chamfer entre 5 Especímenes (usando 100 imágenes)', fontsize=16, pad=15)
    plt.xlabel('Especímenes (ID)', fontsize=12)
    plt.ylabel('Distancia Chamfer (Menor es mejor)', fontsize=12)
    plt.legend(title='Herramienta')
    plt.tight_layout()
    plt.savefig(out_dir / 'comparativa_global_chamfer_100.png', dpi=300)
    plt.close()

    # Hausdorff Comparativo Barplot
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_100, x='Arbol_Corto', y='Hausdorff Distance (↓)', hue='Herramienta', palette="rocket")
    plt.title('Comparativa de Distancia Hausdorff entre 5 Especímenes (usando 100 imágenes)', fontsize=16, pad=15)
    plt.xlabel('Especímenes (ID)', fontsize=12)
    plt.ylabel('Distancia Hausdorff (Menor es mejor)', fontsize=12)
    plt.legend(title='Herramienta')
    plt.tight_layout()
    plt.savefig(out_dir / 'comparativa_global_hausdorff_100.png', dpi=300)
    plt.close()

    # Precision Comparativo Barplot
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_100, x='Arbol_Corto', y='Precision', hue='Herramienta', palette="mako")
    plt.title('Comparativa de Precisión entre 5 Especímenes (usando 100 imágenes)', fontsize=16, pad=15)
    plt.xlabel('Especímenes (ID)', fontsize=12)
    plt.ylabel('Precisión (Mayor es mejor)', fontsize=12)
    plt.legend(title='Herramienta')
    plt.tight_layout()
    plt.savefig(out_dir / 'comparativa_global_precision_100.png', dpi=300)
    plt.close()

    # Recall Comparativo Barplot
    plt.figure(figsize=(12, 7))
    sns.barplot(data=df_100, x='Arbol_Corto', y='Recall', hue='Herramienta', palette="crest")
    plt.title('Comparativa de Recall entre 5 Especímenes (usando 100 imágenes)', fontsize=16, pad=15)
    plt.xlabel('Especímenes (ID)', fontsize=12)
    plt.ylabel('Recall (Mayor es mejor)', fontsize=12)
    plt.legend(title='Herramienta')
    plt.tight_layout()
    plt.savefig(out_dir / 'comparativa_global_recall_100.png', dpi=300)
    plt.close()
    
    print(f"Gráficos generados exitosamente en: {out_dir}")

if __name__ == "__main__":
    generate_graphs()
