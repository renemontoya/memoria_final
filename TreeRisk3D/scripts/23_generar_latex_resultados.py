import os
import pandas as pd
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

def generate_latex():
    base_dir = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales")
    out_tex = base_dir.parent / "resultados_tesis.tex"
    
    trees = sorted([d for d in base_dir.iterdir() if d.is_dir() and "thesis_results_autonomous" in d.name])[:5]
    
    tex_content = [
        r"% cap_resultados.tex",
        r"\chapter{Resultados y Análisis}",
        r"\label{cap:resultados}",
        r"",
        r"En este capítulo se presentan los resultados experimentales obtenidos tras la ejecución del pipeline autónomo \textit{TreeRisk3D} sobre el conjunto de datos forestales. La evaluación se estructura de lo general a lo particular, comenzando con una demostración cualitativa del sistema, seguida de una comparativa transversal utilizando un tamaño de muestra estándar, y finalizando con un análisis riguroso de las variaciones geométricas en función de la cardinalidad de la muestra.",
        r"",
        r"\section{Prueba de Concepto y Reconstrucción Básica}",
        r"\label{sec:res_prueba_concepto}",
        r"",
        r"Para validar la eficacia del sistema, se presenta a continuación la reconstrucción tridimensional de un espécimen representativo. La Figura \ref{fig:prueba_concepto} contrasta una de las fotografías originales capturadas in situ con la malla 3D resultante (gemelo digital). Como se puede apreciar cualitativamente, la red neuronal de segmentación (YOLO + SAM) logró abstraer el ruido de fondo, permitiendo que el motor fotogramétrico consolide la estructura del fuste con alta fidelidad espacial.",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    % TODO: Reemplazar 'ruta_imagen_original.jpg' y 'ruta_imagen_3d.jpg' con tus imágenes reales",
        r"    % \includegraphics[width=0.45\textwidth]{ruta_imagen_original.jpg}",
        r"    % \includegraphics[width=0.45\textwidth]{ruta_imagen_3d.jpg}",
        r"    \vspace{4cm} % Espacio temporal mientras colocas la imagen",
        r"    \caption{Comparativa entre el levantamiento fotográfico original (izq.) y el modelo 3D segmentado (der.).}",
        r"    \label{fig:prueba_concepto}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\section{Comparativa Transversal: 5 Especímenes a 100 Muestras}",
        r"\label{sec:res_transversal}",
        r"",
        r"A fin de establecer una base comparativa equitativa entre los algoritmos de reconstrucción, se fijó la cardinalidad de la muestra en 100 imágenes por espécimen. Este valor fue seleccionado empíricamente como un punto de equilibrio entre la saturación de información para arquitecturas neuronales (DUSt3R, Instant-NGP) y la densidad de características SIFT (COLMAP).",
        r"",
        r"La Figura \ref{fig:comparativa_5_arboles} despliega cualitativamente los resultados para 5 individuos diferentes procesados con cada herramienta.",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    % TODO: Crear un collage o tabla de imágenes 5x3 mostrando los 5 árboles y sus 3 mallas",
        r"    \vspace{6cm}",
        r"    \caption{Resultados cualitativos de 5 especímenes reconstruidos con COLMAP, DUSt3R e Instant-NGP a partir de subconjuntos de 100 imágenes.}",
        r"    \label{fig:comparativa_5_arboles}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\section{Análisis Cuantitativo en Profundidad}",
        r"\label{sec:res_profundidad}",
        r"",
        r"Para comprender el comportamiento de los modelos frente a la escasez o abundancia de datos (entornos \textit{few-shot} versus densos), se calculó la desviación geométrica de cada iteración respecto a su respectivo \textit{Ground Truth} (malla densa dorada generada mediante COLMAP a máxima resolución). Las métricas extraídas son la Distancia de Chamfer (que penaliza el error estructural volumétrico) y el F-Score (que evalúa la precisión y sensibilidad de los puntos proyectados).",
        r""
    ]

    for tree in trees:
        tree_name = tree.name.replace("thesis_results_autonomous_", "")
        tree_id_short = tree_name.split(" ")[0]
        csv_path = tree / "metricas_resultados.csv"
        
        if not csv_path.exists():
            continue
            
        df = pd.read_csv(csv_path)
        df['Muestras'] = df['Test Model'].apply(extract_samples)
        df['Herramienta'] = df['Test Model'].apply(extract_model)
        df = df[df['Muestras'] > 0].sort_values(by=['Muestras', 'Herramienta'])
        
        tex_content.extend([
            f"\\subsection{{Análisis Estructural: Espécimen {tree_name}}}",
            f"La Tabla \\ref{{tab:metricas_{tree_id_short}}} presenta los resultados analíticos para el espécimen {tree_name}. "
            f"Adicionalmente, la Figura \\ref{{fig:grafico_fscore_{tree_id_short}}} ilustra gráficamente el comportamiento asintótico de la métrica en función de la varianza en la cantidad de frames aportados al sistema.",
            r"",
            r"\begin{table}[htpb]",
            r"    \centering",
            r"    \caption{Comparativa de distancias (Chamfer, Hausdorff) y F-Score respecto al Ground Truth.}",
            f"    \label{{tab:metricas_{tree_id_short}}}",
            r"    \resizebox{\textwidth}{!}{%",
            r"    \begin{tabular}{|l|l|c|c|c|}",
            r"        \hline",
            r"        \textbf{Imágenes} & \textbf{Herramienta} & \textbf{Distancia Chamfer ($\downarrow$)} & \textbf{Hausdorff ($\downarrow$)} & \textbf{F-Score ($\uparrow$)} \\",
            r"        \hline"
        ])
        
        current_samples = -1
        for _, row in df.iterrows():
            samples = row['Muestras']
            tool = row['Herramienta']
            chamfer = f"{row['Chamfer Distance (↓)']:.5f}"
            hausdorff = f"{row['Hausdorff Distance (↓)']:.5f}"
            fscore = f"{row['F-Score (↑)']:.5f}"
            
            if samples != current_samples and current_samples != -1:
                tex_content.append(r"        \hline")
            current_samples = samples
            
            tex_content.append(f"        {samples} & {tool} & {chamfer} & {hausdorff} & {fscore} \\\\")
            
        tex_content.extend([
            r"        \hline",
            r"    \end{tabular}%",
            r"    }",
            r"    \source{Elaboración propia.}",
            r"\end{table}",
            r"",
            r"\begin{figure}[htpb]",
            r"    \centering",
            f"    \\includegraphics[width=0.85\\textwidth]{{graficos_tesis/fscore_vs_muestras_{tree_name}.png}}",
            f"    \\caption{{Evolución del F-Score frente al volumen muestral para el espécimen {tree_id_short}.}}",
            f"    \\label{{fig:grafico_fscore_{tree_id_short}}}",
            r"    \source{Elaboración propia a partir de datos experimentales.}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htpb]",
            r"    \centering",
            f"    \\includegraphics[width=0.85\\textwidth]{{graficos_tesis/chamfer_vs_muestras_{tree_name}.png}}",
            f"    \\caption{{Variación de la Distancia Chamfer (error geométrico) para el espécimen {tree_id_short}.}}",
            f"    \\label{{fig:grafico_chamfer_{tree_id_short}}}",
            r"    \source{Elaboración propia.}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htpb]",
            r"    \centering",
            f"    \\includegraphics[width=0.85\\textwidth]{{graficos_tesis/hausdorff_vs_muestras_{tree_name}.png}}",
            f"    \\caption{{Evolución de la Distancia Hausdorff para el espécimen {tree_id_short}.}}",
            f"    \\label{{fig:grafico_hausdorff_{tree_id_short}}}",
            r"    \source{Elaboración propia.}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htpb]",
            r"    \centering",
            f"    \\includegraphics[width=0.85\\textwidth]{{graficos_tesis/precision_vs_muestras_{tree_name}.png}}",
            f"    \\caption{{Evolución de la Precisión frente al volumen muestral para el espécimen {tree_id_short}.}}",
            f"    \\label{{fig:grafico_precision_{tree_id_short}}}",
            r"    \source{Elaboración propia.}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htpb]",
            r"    \centering",
            f"    \\includegraphics[width=0.85\\textwidth]{{graficos_tesis/recall_vs_muestras_{tree_name}.png}}",
            f"    \\caption{{Evolución del Recall frente al volumen muestral para el espécimen {tree_id_short}.}}",
            f"    \\label{{fig:grafico_recall_{tree_id_short}}}",
            r"    \source{Elaboración propia.}",
            r"\end{figure}",
            r""
        ])

    tex_content.extend([
        r"\section{Análisis Comparativo Global de la Muestra}",
        r"\label{sec:res_comparativo_global}",
        r"",
        r"Tras desglosar los comportamientos individuales, es imperativo establecer tendencias transversales. La Figura \ref{fig:comparativa_global_100} condensa el rendimiento (medido a través de F-Score) de las tres metodologías evaluadas a través de la totalidad de la muestra seleccionada (estandarizada a 100 capturas por espécimen).",
        r"",
        r"La varianza inter-especímenes demuestra empíricamente la sensibilidad de las técnicas fotogramétricas frente a factores extrínsecos no controlables (como la variabilidad de la corteza, la densidad de ramificación fina, y las oclusiones lumínicas).",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    \includegraphics[width=0.9\textwidth]{graficos_tesis/comparativa_global_fscore_100.png}",
        r"    \caption{Comparativa global de F-Score entre los 5 especímenes analizados.}",
        r"    \label{fig:comparativa_global_fscore_100}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    \includegraphics[width=0.9\textwidth]{graficos_tesis/comparativa_global_chamfer_100.png}",
        r"    \caption{Comparativa global de Distancia Chamfer entre los 5 especímenes analizados.}",
        r"    \label{fig:comparativa_global_chamfer_100}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    \includegraphics[width=0.9\textwidth]{graficos_tesis/comparativa_global_hausdorff_100.png}",
        r"    \caption{Comparativa global de Distancia Hausdorff entre los 5 especímenes analizados.}",
        r"    \label{fig:comparativa_global_hausdorff_100}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    \includegraphics[width=0.9\textwidth]{graficos_tesis/comparativa_global_precision_100.png}",
        r"    \caption{Comparativa global de Precisión entre los 5 especímenes analizados.}",
        r"    \label{fig:comparativa_global_precision_100}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    \includegraphics[width=0.9\textwidth]{graficos_tesis/comparativa_global_recall_100.png}",
        r"    \caption{Comparativa global de Recall entre los 5 especímenes analizados.}",
        r"    \label{fig:comparativa_global_recall_100}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}",
        r"",
        r"\section{Reconstrucción de Alta Fidelidad: Análisis Multi-vista}",
        r"\label{sec:res_multivista}",
        r"",
        r"Para corroborar que los resultados métricos (como las bajas distancias de Chamfer reportadas) se traducen en una topología geométricamente congruente, la Figura \ref{fig:analisis_multivista} presenta una inspección detallada desde múltiples ángulos del modelo con el rendimiento más destacado. Este nivel de granularidad es un requisito fundamental para garantizar que el modelo digitalizado sea apto para análisis patológicos en la arboricultura, ya que preserva anomalías estructurales menores en el fuste.",
        r"",
        r"\begin{figure}[htpb]",
        r"    \centering",
        r"    % TODO: Agregar aquí un collage de renders del mejor modelo desde varios ángulos (frontal, lateral, cenital, y un zoom-in).",
        r"    \vspace{6cm}",
        r"    \caption{Análisis topológico multi-vista del gemelo digital óptimo, evidenciando el nivel de detalle en la textura geométrica.}",
        r"    \label{fig:analisis_multivista}",
        r"    \source{Elaboración propia.}",
        r"\end{figure}"
    ])

    with open(out_tex, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(tex_content))
        
    print(f"LaTeX file written to {out_tex}")

if __name__ == "__main__":
    generate_latex()
