@echo off
setlocal enabledelayedexpansion
title Sistema de Deteccion de Phishing - Grupo 9 (UMSS 2026)

REM Cambiar siempre a la carpeta donde esta ubicado este archivo .bat
cd /d "%~dp0"

echo ================================================================================
echo   SISTEMA DE DETECCION Y CLASIFICACION DE PHISHING EN URLs (PhiUSIIL)
echo   Ciencia de Datos y Machine Learning - Grupo 9 - UMSS (2026)
echo ================================================================================
echo.

REM ----------------------------------------------------------------------------
REM PASO 1: Verificar o crear el entorno virtual (.venv)
REM ----------------------------------------------------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Buscando Python 3.11 en el sistema...
    set "PY_CMD="

    py -3.11 --version >nul 2>&1
    if !errorlevel! equ 0 (
        set "PY_CMD=py -3.11"
    ) else (
        python --version >nul 2>&1
        if !errorlevel! equ 0 (
            set "PY_CMD=python"
        )
    )

    if "!PY_CMD!"=="" (
        echo [ERROR] No se encontro Python instalado en esta computadora.
        echo         Instale Python 3.11 desde https://www.python.org/downloads/
        echo         y marque la opcion "Add Python to PATH".
        echo.
        pause
        exit /b 1
    )

    echo [1/4] Creando entorno virtual .venv con !PY_CMD!...
    !PY_CMD! -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] No se pudo crear el entorno virtual .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Entorno virtual .venv detectado correctamente.
)

set "VENV_PY=.venv\Scripts\python.exe"
set "VENV_ST=.venv\Scripts\streamlit.exe"

REM ----------------------------------------------------------------------------
REM PASO 2: Verificar e instalar dependencias solo si faltan
REM ----------------------------------------------------------------------------
echo [2/4] Verificando librerias necesarias...
"%VENV_PY%" -c "import importlib.util, sys; pkgs=['streamlit','altair','joblib','tensorflow','sklearn','scipy','pandas','numpy','matplotlib','seaborn']; sys.exit(0 if all(importlib.util.find_spec(p) for p in pkgs) else 1)" >nul 2>&1
if !errorlevel! neq 0 (
    echo       Instalando dependencias desde requirements.txt ^(solo la primera vez^)...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    if !errorlevel! neq 0 (
        echo [ERROR] Fallo la instalacion de dependencias. Verifique su conexion a internet.
        pause
        exit /b 1
    )
    echo [OK]  Dependencias instaladas correctamente.
) else (
    echo [OK]  Todas las dependencias ya estan instaladas.
)

REM ----------------------------------------------------------------------------
REM PASO 3: Verificar modelos y resultados ^(si faltan, se generan en orden^)
REM ----------------------------------------------------------------------------
echo [3/4] Verificando dataset procesado y modelos entrenados...

set "FALTA_PREP=0"
if not exist "data\phiusiil\processed\test.csv" set "FALTA_PREP=1"

set "FALTA_DL=0"
if not exist "models\deep_learning\guardados\modelo_mlp_phishing.keras" set "FALTA_DL=1"
if not exist "models\deep_learning\guardados\modelo_cnn_phishing.keras" set "FALTA_DL=1"
if not exist "models\deep_learning\guardados\modelo_lstm_phishing.keras" set "FALTA_DL=1"
if not exist "models\deep_learning\resultados\tabla_comparativa_deep_learning.csv" set "FALTA_DL=1"
if not exist "models\deep_learning\resultados\09_comparativa_modelos_dl.png" set "FALTA_DL=1"

set "FALTA_UNSUP=0"
if not exist "models\unsupervised\guardados\modelo_kmeans.pkl" set "FALTA_UNSUP=1"
if not exist "models\unsupervised\guardados\pca_2d.joblib" set "FALTA_UNSUP=1"
if not exist "models\unsupervised\resultados\tabla_comparativa_clustering.csv" set "FALTA_UNSUP=1"
if not exist "models\unsupervised\resultados\kmeans_metricas.json" set "FALTA_UNSUP=1"
if not exist "models\unsupervised\resultados\metricas_jerarquico.json" set "FALTA_UNSUP=1"
if not exist "models\unsupervised\resultados\metricas_dbscan.json" set "FALTA_UNSUP=1"

set "FALTA_RL=0"
if not exist "models\reinforcement_learning\guardados\q_table_phishing.pkl" set "FALTA_RL=1"
if not exist "models\reinforcement_learning\resultados\metricas_qlearning.json" set "FALTA_RL=1"

if "!FALTA_PREP!"=="1" (
    echo       Descomprimiendo dataset oficial y ejecutando preprocesamiento...
    "%VENV_PY%" src\preprocessing.py
    if !errorlevel! neq 0 goto :err_pipeline
)

if "!FALTA_DL!"=="1" (
    echo       Entrenando modelos de Deep Learning ^(MLP, CNN-1D y LSTM^)...
    if not exist "models\deep_learning\guardados\modelo_mlp_phishing.keras" (
        "%VENV_PY%" models\deep_learning\entrenamiento_mlp.py
        if !errorlevel! neq 0 goto :err_pipeline
    )
    if not exist "models\deep_learning\guardados\modelo_cnn_phishing.keras" (
        "%VENV_PY%" models\deep_learning\entrenamiento_cnn.py
        if !errorlevel! neq 0 goto :err_pipeline
    )
    if not exist "models\deep_learning\guardados\modelo_lstm_phishing.keras" (
        "%VENV_PY%" models\deep_learning\entrenamiento_lstm.py
        if !errorlevel! neq 0 goto :err_pipeline
    )
    "%VENV_PY%" models\deep_learning\comparar_modelos_dl.py
    if !errorlevel! neq 0 goto :err_pipeline
)

if "!FALTA_UNSUP!"=="1" (
    echo       Ejecutando Aprendizaje No Supervisado ^(K-Means, Ward, DBSCAN y PCA^)...
    "%VENV_PY%" models\unsupervised\kmeans_model.py
    if !errorlevel! neq 0 goto :err_pipeline
    "%VENV_PY%" models\unsupervised\clustering_jerarquico.py
    if !errorlevel! neq 0 goto :err_pipeline
    "%VENV_PY%" models\unsupervised\clustering_dbscan.py
    if !errorlevel! neq 0 goto :err_pipeline
    "%VENV_PY%" models\unsupervised\analisis_pca.py
    if !errorlevel! neq 0 goto :err_pipeline
    "%VENV_PY%" models\unsupervised\evaluar_clustering.py
    if !errorlevel! neq 0 goto :err_pipeline
)

if "!FALTA_RL!"=="1" (
    echo       Entrenando Agente de Aprendizaje por Refuerzo ^(Q-Learning sobre MLP^)...
    "%VENV_PY%" models\reinforcement_learning\agente_qlearning.py
    if !errorlevel! neq 0 goto :err_pipeline
)

echo [OK]  Todos los modelos y resultados estan listos.
echo.

REM ----------------------------------------------------------------------------
REM PASO 4: Iniciar la interfaz web interactiva en Streamlit
REM ----------------------------------------------------------------------------
echo [4/4] Iniciando interfaz web interactiva...
echo       Se abrira automaticamente en su navegador en: http://localhost:8501
echo       ^(Mantenga esta ventana abierta mientras usa la aplicacion.^)
echo.

"%VENV_ST%" run src\interfaz.py --server.port 8501

echo.
echo La aplicacion se ha cerrado.
pause
exit /b 0

:err_pipeline
echo.
echo [ERROR] Ocurrio un problema al generar los modelos. Revise el mensaje anterior.
pause
exit /b 1
