import os
import subprocess
from pathlib import Path

base_dir = Path(r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\resultados_finales")
trees = sorted([d for d in base_dir.iterdir() if d.is_dir()])[:5]

py_path = r"C:\Users\Arboc\miniconda3\envs\dust3r\python.exe"
script_path = r"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\scripts\17_compute_metrics.py"

for tree in trees:
    print(f"Processing {tree.name}...")
    subprocess.run([py_path, script_path, "--results_dir", str(tree)])
