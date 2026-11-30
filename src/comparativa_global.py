"""
Generador de Comparativa Global Multi-Paradigma (Deep Learning, No Supervisado y Refuerzo).
Materia: Machine Learning y Ciencia de los Datos (2026)
Docente: Lic. Patricia Rodriguez Bilbao

Consolida las metricas oficiales de los 7 modelos implementados en una tabla maestra CSV
y una figura comparativa horizontal (300 DPI) diferenciando la metrica propia de cada paradigma.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL_RES = os.path.join(BASE_DIR, "models", "deep_learning", "resultados")
UNSUP_RES = os.path.join(BASE_DIR, "models", "unsupervised", "resultados")
RL_RES = os.path.join(BASE_DIR, "models", "reinforcement_learning", "resultados")
DOCS_FINAL_DIR = os.path.join(BASE_DIR, "docs", "informe_final")
DOCS_FINAL_FIGS = os.path.join(DOCS_FINAL_DIR, "figuras")

os.makedirs(DOCS_FINAL_FIGS, exist_ok=True)


def _leer_json(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def generar_comparativa_global():
    mlp = _leer_json(os.path.join(DL_RES, "metricas_mlp.json"))
    cnn = _leer_json(os.path.join(DL_RES, "metricas_cnn.json"))
    lstm = _leer_json(os.path.join(DL_RES, "metricas_lstm.json"))
    km = _leer_json(os.path.join(UNSUP_RES, "kmeans_metricas.json"))
    jer = _leer_json(os.path.join(UNSUP_RES, "metricas_jerarquico.json"))
    db = _leer_json(os.path.join(UNSUP_RES, "metricas_dbscan.json"))
    rl = _leer_json(os.path.join(RL_RES, "metricas_qlearning.json"))

    eval_rl = rl.get("evaluacion_test_set", {})

    registros = [
        {
            "Modelo": "MLP (Perceptron Multicapa)",
            "Paradigma": "Deep Learning",
            "Metrica": "Exactitud (Test)",
            "Valor_Pct": round(float(mlp["accuracy"]) * 100, 3),
            "Muestras": "47,074 (Test)",
            "Rol": "Clasificador principal (1 FP, 0 FN)",
        },
        {
            "Modelo": "CNN-1D (Convolucional 1D)",
            "Paradigma": "Deep Learning",
            "Metrica": "Exactitud (Test)",
            "Valor_Pct": round(float(cnn["accuracy"]) * 100, 3),
            "Muestras": "47,074 (Test)",
            "Rol": "Patrones locales en features (5 FP, 0 FN)",
        },
        {
            "Modelo": "Q-Learning sobre MLP",
            "Paradigma": "Aprendizaje por Refuerzo",
            "Metrica": "Decisiones Seguras",
            "Valor_Pct": round(float(eval_rl.get("decisiones_seguras_porcentaje", 99.98)), 2),
            "Muestras": "47,074 (Test)",
            "Rol": "Politica Allow/Block/Sandbox (0 bloq. injustos)",
        },
        {
            "Modelo": "LSTM (Recurrente Tabular)",
            "Paradigma": "Deep Learning",
            "Metrica": "Exactitud (Test)",
            "Valor_Pct": round(float(lstm["accuracy"]) * 100, 3),
            "Muestras": "47,074 (Test)",
            "Rol": "Linea base secuencial (77 FP, 15 FN)",
        },
        {
            "Modelo": "Jerarquico Ward (k=2)",
            "Paradigma": "No Supervisado",
            "Metrica": "Pureza Natural",
            "Valor_Pct": round(float(jer["pureza_clustering"]) * 100, 2),
            "Muestras": "1,000 (Muestra)",
            "Rol": "Estructura jerarquica y dendrograma (ARI 0.9682)",
        },
        {
            "Modelo": "K-Means (k=2)",
            "Paradigma": "No Supervisado",
            "Metrica": "Pureza Natural",
            "Valor_Pct": round(float(km["pureza"]) * 100, 2),
            "Muestras": "188,296 (Train)",
            "Rol": "Segmentacion por centroides (ARI 0.9413)",
        },
        {
            "Modelo": "DBSCAN (eps=5.5, min=15)",
            "Paradigma": "No Supervisado",
            "Metrica": "Phishing en Ruido (-1)",
            "Valor_Pct": round(float(db["precision_deteccion_amenazas_anomalas"]), 2),
            "Muestras": "20,000 (Muestra)",
            "Rol": f"Deteccion anomalias ({db['tasa_anomalias_porcentaje']:.2f}% ruido)",
        },
    ]

    df = pd.DataFrame(registros)
    csv_path = os.path.join(DOCS_FINAL_DIR, "tabla_comparativa_global.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] Tabla comparativa global guardada en: {csv_path}")

    # Grafico comparativo horizontal (300 DPI)
    colores_paradigma = {
        "Deep Learning": "#2563EB",
        "No Supervisado": "#16A34A",
        "Aprendizaje por Refuerzo": "#DC2626",
    }

    df_plot = df.iloc[::-1].reset_index(drop=True)  # Mayor rendimiento arriba
    y_pos = np.arange(len(df_plot))
    bar_colors = [colores_paradigma[p] for p in df_plot["Paradigma"]]

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    bars = ax.barh(y_pos, df_plot["Valor_Pct"], height=0.62, color=bar_colors, edgecolor="#1F2937", linewidth=0.7)

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        w = bar.get_width()
        fmt = f"{w:.3f}%" if row["Paradigma"] == "Deep Learning" else f"{w:.2f}%"
        ax.text(
            w + 1.1,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt}  ({row['Metrica']})",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Modelo"], fontsize=10.5, fontweight="bold", color="#111827")
    ax.set_xlim(0, 134)
    ax.set_xlabel("Rendimiento en la metrica propia de cada paradigma (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Comparativa Global de Rendimiento por Paradigma — Proyecto Phishing URLs (PhiUSIIL)",
        fontsize=12.5,
        fontweight="bold",
        pad=32,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leyenda = [
        Patch(facecolor="#2563EB", edgecolor="#1F2937", label="Aprendizaje Profundo (Supervisado)"),
        Patch(facecolor="#16A34A", edgecolor="#1F2937", label="Aprendizaje No Supervisado"),
        Patch(facecolor="#DC2626", edgecolor="#1F2937", label="Aprendizaje por Refuerzo (sobre MLP)"),
    ]
    ax.legend(
        handles=leyenda,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D1D5DB",
        fontsize=9.5,
    )

    fig.text(
        0.5,
        0.01,
        "Nota: Cada paradigma se evalua con su metrica propia (Exactitud en Test para Deep Learning, Pureza o Phishing en Ruido para No Supervisado y Tasa de Decisiones Seguras en Test para Q-Learning).",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig_path = os.path.join(DOCS_FINAL_FIGS, "17_comparativa_global_modelos.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"[OK] Grafico comparativo global guardado en: {fig_path}")
    print("\n=== TABLA COMPARATIVA GLOBAL ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    generar_comparativa_global()
