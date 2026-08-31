@echo off
echo =========================================================
echo INICIANDO GENERACION FINAL DE TESIS (TREE RISK 3D)
echo =========================================================
echo.

cd /d "C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D"

echo [1/3] Reconstruyendo COLMAP con fotos crudas (Showcase)...
"C:\Users\Arboc\miniconda3\python.exe" "C:\Users\Arboc\.gemini\antigravity\brain\45217628-0998-405a-965b-9a7ff92d18ae\scratch\run_colmap_showcase_all.py"

echo.
echo [2/3] Entrenando mallas de Instant-NGP...
"C:\Users\Arboc\miniconda3\python.exe" "C:\Users\Arboc\.gemini\antigravity\brain\45217628-0998-405a-965b-9a7ff92d18ae\scratch\run_ngp_2trees.py"

echo.
echo [3/3] Calculando metricas finales y exportando LaTeX...
"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\.venv\Scripts\python.exe" "C:\Users\Arboc\.gemini\antigravity\brain\45217628-0998-405a-965b-9a7ff92d18ae\scratch\process_2trees_overnight.py"

echo.
echo =========================================================
echo TODO FINALIZADO.
echo Revisa el archivo: resultados_finales\latex_overnight_results.txt
echo =========================================================
pause
