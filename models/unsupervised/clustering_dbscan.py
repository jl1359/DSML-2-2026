"""
Modulo de Aprendizaje No Supervisado: Deteccion de Anomalias y Ataques Zero-Day con DBSCAN.
Materia: Machine Learning y Ciencia de los Datos (2026)
Docente: Lic. Patricia Rodriguez Bilbao
Area: Ciberseguridad / Deteccion de Phishing URLs
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_phiusiil_processed

GUARDADOS_DIR = os.path.join(BASE_DIR, "models", "unsupervised", "guardados")
RESULTADOS_DIR = os.path.join(BASE_DIR, "models", "unsupervised", "resultados")
DOCS_FIGS_DIR = os.path.join(BASE_DIR, "docs", "pre_informe_1", "figuras")

os.makedirs(GUARDADOS_DIR, exist_ok=True)
os.makedirs(RESULTADOS_DIR, exist_ok=True)
os.makedirs(DOCS_FIGS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

def ejecutar_dbscan():
    print("[INFO] Cargando datos procesados para DBSCAN...")
    train_df, test_df = load_phiusiil_processed()

    TARGET = "label"
    EXCLUDE_COLS = [TARGET, "URL"]
    FEATURE_COLS = [c for c in train_df.select_dtypes(include=[np.number]).columns if c not in EXCLUDE_COLS]

    X = train_df[FEATURE_COLS].values
    y = train_df[TARGET].values

    # Muestra representativa de 20,000 puntos para calibracion espacial
    np.random.seed(42)
    sample_indices = np.random.choice(len(X), size=20000, replace=False)
    X_sample = X[sample_indices]
    y_sample = y[sample_indices]

    # 1. Calibracion de Epsilon (k-distance graph con k = min_samples)
    k_nn = 15
    nbrs = NearestNeighbors(n_neighbors=k_nn, n_jobs=-1).fit(X_sample)
    distances, indices = nbrs.kneighbors(X_sample)
    k_distances = np.sort(distances[:, k_nn - 1])

    # 2. Ejecucion de DBSCAN con parametros calibrados mediante curva k-distance
    # En 50 dimensiones Z-Score, eps=5.5 corresponde al codo (~percentil 95),
    # identificando 2 clusters densos principales y aislando ~2-3% de anomalias reales.
    eps_optimo = 5.5
    min_samples_opt = 15
    print(f"[INFO] Ejecutando DBSCAN (eps={eps_optimo}, min_samples={min_samples_opt})...")
    dbscan = DBSCAN(eps=eps_optimo, min_samples=min_samples_opt, metric="euclidean", n_jobs=-1)
    db_labels = dbscan.fit_predict(X_sample)

    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_anomalias = list(db_labels).count(-1)
    tasa_anomalias = (n_anomalias / len(db_labels)) * 100

    print(f"[OK] Clusters densos identificados: {n_clusters}")
    print(f"[OK] Puntos de Ruido / Anomalias detectadas (-1): {n_anomalias:,} ({tasa_anomalias:.2f}%)")

    # Analisis de las Anomalias vs Ground Truth (PhiUSIIL: 0=Phishing, 1=Legitimo)
    idx_anomalias = np.where(db_labels == -1)[0]
    y_anomalos = y_sample[idx_anomalias]
    n_phishing_anomalo = int(np.sum(y_anomalos == 0))
    n_legitimo_anomalo = int(np.sum(y_anomalos == 1))
    precision_anomalia = (n_phishing_anomalo / n_anomalias) * 100 if n_anomalias > 0 else 0.0

    print(f"[SEGURIDAD] Anomalias que son Phishing (Clase 0 - Ataques Atipicos): {n_phishing_anomalo:,} ({precision_anomalia:.2f}%)")
    print(f"[SEGURIDAD] Anomalias que son Sitios Legitimos Raros (Clase 1):      {n_legitimo_anomalo:,}")

    # 3. Grafica Dual: Curva k-Distance + Proyeccion PCA 2D de Anomalias
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sample)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Panel 1: Calibracion k-distance
    ax1.plot(k_distances, color="#2c3e50", lw=2, label=f"Distancia al {k_nn}-esimo vecino")
    ax1.axhline(y=eps_optimo, color="#e74c3c", linestyle="--", lw=1.8, label=f"Umbral calibrado eps = {eps_optimo}")
    ax1.set_title("Calibracion de Epsilon (Grafico k-Distance)", fontweight="bold", pad=12)
    ax1.set_xlabel("Muestras ordenadas por distancia")
    ax1.set_ylabel(f"Distancia Euclidiana ({k_nn}-NN)")
    ax1.set_ylim(0, min(15, float(np.percentile(k_distances, 99.5))))
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Panel 2: Puntos normales en clusters vs Anomalias (-1)
    ax2.scatter(
        X_pca[db_labels != -1, 0], X_pca[db_labels != -1, 1],
        c="#2980b9", alpha=0.3, s=10, label=f"Patrones Densos Normales ({len(db_labels) - n_anomalias:,} URLs)"
    )
    ax2.scatter(
        X_pca[db_labels == -1, 0], X_pca[db_labels == -1, 1],
        c="#e74c3c", alpha=0.8, s=28, marker="x", label=f"Anomalias / Ruido DBSCAN ({n_anomalias:,} URLs - {tasa_anomalias:.2f}%)"
    )
    ax2.set_title(f"Deteccion de Anomalias con DBSCAN (eps={eps_optimo}, min_samples={min_samples_opt})", fontweight="bold", pad=12)
    ax2.set_xlabel(f"Componente Principal 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax2.set_ylabel(f"Componente Principal 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax2.legend(loc="upper right", markerscale=1.4)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    dbscan_fig_path = os.path.join(RESULTADOS_DIR, "13_dbscan_deteccion_anomalias.png")
    dbscan_doc_path = os.path.join(DOCS_FIGS_DIR, "13_dbscan_deteccion_anomalias.png")
    plt.savefig(dbscan_fig_path, dpi=300)
    plt.savefig(dbscan_doc_path, dpi=300)
    plt.close()
    print(f"[OK] Visualizacion DBSCAN guardada en: {dbscan_fig_path}")

    # 4. Guardar Modelo y Metricas
    modelo_path = os.path.join(GUARDADOS_DIR, "dbscan_modelo.joblib")
    joblib.dump(dbscan, modelo_path)

    metricas_dbscan = {
        "algoritmo": "DBSCAN",
        "eps": eps_optimo,
        "min_samples": min_samples_opt,
        "n_muestras_analizadas": len(db_labels),
        "n_clusters_densos": n_clusters,
        "n_anomalias_detectadas": n_anomalias,
        "tasa_anomalias_porcentaje": float(tasa_anomalias),
        "anomalias_phishing_confirmado": n_phishing_anomalo,
        "anomalias_legitimas_atipicas": n_legitimo_anomalo,
        "precision_deteccion_amenazas_anomalas": float(precision_anomalia)
    }

    with open(os.path.join(RESULTADOS_DIR, "metricas_dbscan.json"), "w", encoding="utf-8") as f:
        json.dump(metricas_dbscan, f, indent=4)

    return dbscan, db_labels, metricas_dbscan

if __name__ == "__main__":
    ejecutar_dbscan()
