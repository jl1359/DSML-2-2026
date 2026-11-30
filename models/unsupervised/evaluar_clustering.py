"""
Modulo de Consolidacion y Evaluacion Comparativa de Modelos No Supervisados.
Materia: Machine Learning y Ciencia de los Datos (2026)
Docente: Lic. Patricia Rodriguez Bilbao
Area: Ciberseguridad / Deteccion de Phishing URLs
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTADOS_DIR = os.path.join(BASE_DIR, "models", "unsupervised", "resultados")
DOCS_PRE2_DIR = os.path.join(BASE_DIR, "docs", "pre_informe_2", "figuras")
DOCS_FINAL_DIR = os.path.join(BASE_DIR, "docs", "informe_final", "figuras")

os.makedirs(DOCS_PRE2_DIR, exist_ok=True)
os.makedirs(DOCS_FINAL_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})


def _generar_grafico_comparativo(km, jer):
    """Genera grafico comparativo de barras: K-Means vs Clustering Jerarquico Ward."""
    metricas_labels = ["Pureza", "ARI", "Homogeneidad", "Silueta"]
    vals_km = [
        float(km["pureza"]),
        float(km["ari"]),
        float(km["homogeneidad"]),
        float(km.get("silhouette", 0.0) or 0.0),
    ]
    vals_jer = [
        float(jer["pureza_clustering"]),
        float(jer["adjusted_rand_index"]),
        float(jer["homogeneidad"]),
        float(jer["silhouette"]),
    ]

    x = np.arange(len(metricas_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars1 = ax.bar(x - width / 2, vals_km, width, label="K-Means (k=2, 188.296 URLs)", color="#2980b9", edgecolor="black", linewidth=0.6)
    bars2 = ax.bar(x + width / 2, vals_jer, width, label=f"Jerarquico Ward (k=2, {jer['n_muestras']:,} URLs)", color="#27ae60", edgecolor="black", linewidth=0.6)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_title("Comparativa de Rendimiento: K-Means vs Clustering Jerarquico (Ward)", fontweight="bold", pad=14)
    ax.set_ylabel("Puntaje Normalizado [0 - 1]")
    ax.set_xticks(x)
    ax.set_xticklabels(metricas_labels, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    for out_dir in (RESULTADOS_DIR, DOCS_PRE2_DIR, DOCS_FINAL_DIR):
        out_path = os.path.join(out_dir, "15_comparativa_clustering.png")
        plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Grafico comparativo guardado en: {os.path.join(RESULTADOS_DIR, '15_comparativa_clustering.png')}")

def consolidar_evaluacion_no_supervisada():
    kmeans_json = os.path.join(RESULTADOS_DIR, "kmeans_metricas.json")
    jerarquico_json = os.path.join(RESULTADOS_DIR, "metricas_jerarquico.json")
    dbscan_json = os.path.join(RESULTADOS_DIR, "metricas_dbscan.json")
    pca_json = os.path.join(RESULTADOS_DIR, "metricas_pca.json")

    filas = []

    km_data = None
    jer_data = None

    if os.path.exists(kmeans_json):
        with open(kmeans_json, "r", encoding="utf-8") as f:
            km = json.load(f)
            km_data = km
            sil_val = km.get("silhouette")
            sil_txt = f"Silueta: {sil_val:.4f}" if sil_val is not None else f"Inercia: {km['inertia']:,.0f}"
            filas.append({
                "Enfoque / Modelo": f"K-Means (k={km['k']})",
                "Proposito": "Segmentacion Binaria y Analisis de Distancias",
                "Metrica Primaria": sil_txt,
                "Pureza / Precision": f"{km['pureza']*100:.2f}%",
                "Indice de Rand (ARI)": f"{km['ari']:.4f}",
                "Homogeneidad": f"{km['homogeneidad']:.4f}",
                "Observacion": "Particion por centroides con metodo del codo y margenes."
            })

    if os.path.exists(jerarquico_json):
        with open(jerarquico_json, "r", encoding="utf-8") as f:
            jer = json.load(f)
            jer_data = jer
            filas.append({
                "Enfoque / Modelo": f"Jerarquico Aglomerativo (Ward, k={jer['n_clusters']})",
                "Proposito": "Estructura Jerarquica y Dendrograma",
                "Metrica Primaria": f"Silueta: {jer['silhouette']:.4f}",
                "Pureza / Precision": f"{jer['pureza_clustering']*100:.2f}%",
                "Indice de Rand (ARI)": f"{jer['adjusted_rand_index']:.4f}",
                "Homogeneidad": f"{jer['homogeneidad']:.4f}",
                "Observacion": f"Evaluado en muestra reproducible de {jer['n_muestras']:,} URLs."
            })

    if os.path.exists(dbscan_json):
        with open(dbscan_json, "r", encoding="utf-8") as f:
            db = json.load(f)
            filas.append({
                "Enfoque / Modelo": f"DBSCAN (eps={db['eps']}, min_samples={db['min_samples']})",
                "Proposito": "Deteccion de Anomalias y Ataques Zero-Day",
                "Metrica Primaria": f"Tasa Anomalias: {db['tasa_anomalias_porcentaje']:.2f}%",
                "Pureza / Precision": f"{db['precision_deteccion_amenazas_anomalas']:.2f}% (Phishing en Ruido)",
                "Indice de Rand (ARI)": "N/A (Metodo de Densidad)",
                "Homogeneidad": "N/A",
                "Observacion": "Aisla URLs atipicas que no siguen el patron denso."
            })

    if os.path.exists(pca_json):
        with open(pca_json, "r", encoding="utf-8") as f:
            pca = json.load(f)
            filas.append({
                "Enfoque / Modelo": "PCA (Reduccion 2D)",
                "Proposito": "Proyeccion Espacial y Separabilidad",
                "Metrica Primaria": f"Varianza 2D: {pca['varianza_total_2d']*100:.2f}%",
                "Pureza / Precision": "N/A",
                "Indice de Rand (ARI)": "N/A",
                "Homogeneidad": "N/A",
                "Observacion": f"PC1 ({pca['varianza_pc1']*100:.1f}%) + PC2 ({pca['varianza_pc2']*100:.1f}%)"
            })

    if filas:
        df = pd.DataFrame(filas)
        csv_path = os.path.join(RESULTADOS_DIR, "tabla_comparativa_clustering.csv")
        df.to_csv(csv_path, index=False)
        print(f"[OK] Tabla comparativa guardada en: {csv_path}")
        print("\n=== TABLA COMPARATIVA DE APRENDIZAJE NO SUPERVISADO ===")
        print(df.to_string(index=False))
        if km_data is not None and jer_data is not None:
            _generar_grafico_comparativo(km_data, jer_data)
        return df
    else:
        print("[ERROR] No se encontraron archivos de metricas para consolidar.")
        return None

if __name__ == "__main__":
    consolidar_evaluacion_no_supervisada()
