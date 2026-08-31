# TreeRisk3D - Reconstrucción 3D de Arbolado Urbano

Este repositorio contiene el código funcional y la interfaz de usuario (GUI) para el proceso de reconstrucción tridimensional automatizada de árboles urbanos, utilizando captura con dispositivos móviles.

## Interfaz Gráfica (GUI)

El sistema cuenta con una interfaz gráfica interactiva que orquesta todo el flujo de trabajo:
1. Selección y carga de videos o imágenes del árbol.
2. Segmentación automática de los especímenes (aislamiento del fondo usando IA).
3. Reconstrucción tridimensional mediante diversos motores.
4. Generación y visualización de la malla volumétrica final.

### Cómo ejecutar la interfaz

Para iniciar la herramienta funcional, simplemente haz doble clic en el archivo proporcionado en la raíz del proyecto:

- **Iniciar_TreeRisk3D.bat**

O alternativamente, desde tu terminal con el entorno virtual activado:
`ash
python scripts/13_gui_app.py
`

## Datos y Modelos

Debido al tamaño de los archivos, los modelos pre-entrenados, videos de muestra y resultados generados no se encuentran en este repositorio. 

Puedes descargar todos los datos funcionales y resultados del proyecto desde el siguiente enlace:

🔗 **[Descargar Datos y Modelos (Google Drive)](https://drive.google.com/drive/folders/1aoPibS2PifYhnF1itPC_IzfBsSvRccby?usp=sharing)**

*(Descomprime o pega las carpetas descargadas directamente en la raíz de este proyecto para que la interfaz pueda utilizarlos).*
