@echo off
echo ============================================================
echo   Instalador de Entornos Anaconda para FSGS y SuGaR
echo ============================================================

echo.
echo [1/2] Instalando dependencias de FSGS...
cd ..\models\FSGS
call conda env create -f environment.yml -n fsgs --force

echo.
echo [2/2] Instalando dependencias de SuGaR...
cd ..\SuGaR
call conda env create -f environment.yml -n sugar --force

echo.
echo Proceso finalizado. Si existian entornos previos pueden haber saltado advertencias.
pause
