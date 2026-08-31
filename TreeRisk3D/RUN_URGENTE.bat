@echo off
echo =========================================================
echo PRIORIDAD MAXIMA: COLMAP Y METRICAS ARBOL POR ARBOL
echo =========================================================
echo.

cd /d "C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D"

"C:\Users\Arboc\Documents\Memoria_Rene_Montoya\TreeRisk3D\.venv\Scripts\python.exe" "C:\Users\Arboc\.gemini\antigravity\brain\45217628-0998-405a-965b-9a7ff92d18ae\scratch\run_priority_colmap.py"

echo.
echo =========================================================
echo FIN DEL PROCESAMIENTO COLMAP.
echo Todos tus cuadros LaTeX estan en:
echo resultados_finales\latex_urgente.txt
echo =========================================================
pause
