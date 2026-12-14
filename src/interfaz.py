"""
Interfaz Interactiva y Panel de Evaluación: Detección y Mitigación de Phishing en URLs
Materia: Machine Learning y Ciencia de los Datos (2026)
Universidad Mayor de San Simón - Cochabamba, Bolivia
Docente: Lic. Patricia Rodríguez Bilbao

Adaptado a una arquitectura visual limpia con tema claro, tarjetas KPI, tablas globales,
análisis visual por paradigma (Deep Learning, No Supervisado y Refuerzo sobre DL)
y formulario de inferencia en tiempo real con gráficos interactivos Altair.
"""

import os
import sys
import json
import pickle
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")
DL_RES_DIR = os.path.join(MODELS_DIR, "deep_learning", "resultados")
UNSUP_RES_DIR = os.path.join(MODELS_DIR, "unsupervised", "resultados")
RL_RES_DIR = os.path.join(MODELS_DIR, "reinforcement_learning", "resultados")
PRE1_FIGS_DIR = os.path.join(BASE_DIR, "docs", "pre_informe_1", "figuras")

st.set_page_config(
    page_title="Sistema de Detección de Phishing — DSML 2026",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ------------------------------------------------------------------------------
# Carga cacheada de métricas ligeras (instantánea al abrir la app)
# ------------------------------------------------------------------------------
@st.cache_data
def cargar_tablas_y_metricas():
    """Lee los CSV y JSON oficiales de resultados para renderizado instantáneo."""
    dl_csv = os.path.join(DL_RES_DIR, "tabla_comparativa_deep_learning.csv")
    unsup_csv = os.path.join(UNSUP_RES_DIR, "tabla_comparativa_clustering.csv")
    rl_json = os.path.join(RL_RES_DIR, "metricas_qlearning.json")
    km_json = os.path.join(UNSUP_RES_DIR, "kmeans_metricas.json")
    jer_json = os.path.join(UNSUP_RES_DIR, "metricas_jerarquico.json")
    db_json = os.path.join(UNSUP_RES_DIR, "metricas_dbscan.json")

    df_dl = pd.read_csv(dl_csv) if os.path.exists(dl_csv) else pd.DataFrame()
    df_unsup = pd.read_csv(unsup_csv) if os.path.exists(unsup_csv) else pd.DataFrame()

    def _leer_json(ruta):
        if os.path.exists(ruta):
            with open(ruta, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    return (
        df_dl,
        df_unsup,
        _leer_json(rl_json),
        _leer_json(km_json),
        _leer_json(jer_json),
        _leer_json(db_json),
    )


@st.cache_resource
def cargar_modelos_inferencia():
    """Carga los 3 modelos Deep Learning (MLP, CNN-1D, LSTM), K-Means, PCA y Q-Learning."""
    import tensorflow as tf

    path_mlp = os.path.join(MODELS_DIR, "deep_learning", "guardados", "modelo_mlp_phishing.keras")
    path_cnn = os.path.join(MODELS_DIR, "deep_learning", "guardados", "modelo_cnn_phishing.keras")
    path_lstm = os.path.join(MODELS_DIR, "deep_learning", "guardados", "modelo_lstm_phishing.keras")
    path_kmeans = os.path.join(MODELS_DIR, "unsupervised", "guardados", "modelo_kmeans.pkl")
    path_pca = os.path.join(MODELS_DIR, "unsupervised", "guardados", "pca_2d.joblib")
    path_qtable = os.path.join(MODELS_DIR, "reinforcement_learning", "guardados", "q_table_phishing.pkl")

    modelo_mlp = tf.keras.models.load_model(path_mlp) if os.path.exists(path_mlp) else None
    modelo_cnn = tf.keras.models.load_model(path_cnn) if os.path.exists(path_cnn) else None
    modelo_lstm = tf.keras.models.load_model(path_lstm) if os.path.exists(path_lstm) else None
    modelo_kmeans = joblib.load(path_kmeans) if os.path.exists(path_kmeans) else None
    modelo_pca = joblib.load(path_pca) if os.path.exists(path_pca) else None

    q_table = None
    if os.path.exists(path_qtable):
        try:
            q_table = joblib.load(path_qtable)
        except Exception:
            with open(path_qtable, "rb") as f:
                q_table = pickle.load(f)

    return modelo_mlp, modelo_cnn, modelo_lstm, modelo_kmeans, modelo_pca, q_table


@st.cache_data
def cargar_test_completo():
    """Carga el conjunto de prueba completo (47,074 URLs) y una submuestra PCA de fondo."""
    test_path = os.path.join(BASE_DIR, "data", "phiusiil", "processed", "test.csv")
    if os.path.exists(test_path):
        df_test = pd.read_csv(test_path)
    else:
        from src.data_loader import load_phiusiil_processed
        _, df_test = load_phiusiil_processed()

    df_test = df_test.reset_index(drop=True)
    df_bg = df_test.sample(n=450, random_state=42).reset_index(drop=True)
    return df_test, df_bg


def _mostrar_imagen(ruta, caption, alt_text):
    if os.path.exists(ruta):
        st.image(ruta, caption=caption, width="stretch", alt=alt_text)
    else:
        st.warning(f"Gráfico no disponible: {os.path.basename(ruta)}")


# ------------------------------------------------------------------------------
# Encabezado principal
# ------------------------------------------------------------------------------
st.title("Sistema de Detección y Mitigación de Phishing en URLs")
st.caption(
    "Plataforma de evaluación comparativa y prueba interactiva — Deep Learning, Aprendizaje No Supervisado y Aprendizaje por Refuerzo | UMSS Cochabamba (2026)"
)
st.divider()

df_dl, df_unsup, rl_meta, km_meta, jer_meta, db_meta = cargar_tablas_y_metricas()

# ------------------------------------------------------------------------------
# 1. Tarjetas KPI superiores (estilo ejecutivo limpio)
# ------------------------------------------------------------------------------
st.subheader("Top Aprendizaje Profundo (Test Set: 47.074 URLs)")
c1, c2, c3 = st.columns(3)
if not df_dl.empty:
    idx_acc = df_dl["Accuracy"].idxmax()
    c1.metric(
        "Mejor Exactitud (Accuracy)",
        f"{df_dl.loc[idx_acc, 'Accuracy'] * 100:.3f}%",
        delta=str(df_dl.loc[idx_acc, "Modelo"]),
        border=True,
    )
    idx_rec = df_dl["Recall"].idxmax()
    c2.metric(
        "Mejor Recall (Sitios Legítimos)",
        f"{df_dl.loc[idx_rec, 'Recall'] * 100:.2f}%",
        delta=f"{df_dl.loc[idx_rec, 'Modelo']} (0 FN)",
        border=True,
    )
    if "Especificidad" in df_dl.columns:
        idx_esp = df_dl["Especificidad"].idxmax()
        c3.metric(
            "Mejor Detección de Phishing",
            f"{df_dl.loc[idx_esp, 'Especificidad'] * 100:.3f}%",
            delta=f"{df_dl.loc[idx_esp, 'Modelo']} ({int(df_dl.loc[idx_esp, 'Falsos Positivos'])} FP)",
            border=True,
        )
    else:
        idx_roc = df_dl["ROC-AUC"].idxmax()
        c3.metric(
            "Mejor ROC-AUC",
            f"{df_dl.loc[idx_roc, 'ROC-AUC']:.5f}",
            delta=str(df_dl.loc[idx_roc, "Modelo"]),
            border=True,
        )

st.subheader("Top No Supervisado y Aprendizaje por Refuerzo")
u1, u2, u3 = st.columns(3)
pureza_jer = jer_meta.get("pureza_clustering", 0.992)
ari_jer = jer_meta.get("adjusted_rand_index", 0.9682)
eval_rl = rl_meta.get("evaluacion_test_set", {})
seg_rl = eval_rl.get("decisiones_seguras_porcentaje", 99.98)
bloq_inj = eval_rl.get("bloqueos_legitimos_injustos", 0)

u1.metric("Mejor Pureza Natural", f"{pureza_jer * 100:.2f}%", delta="Jerárquico Ward (k=2)", border=True)
u2.metric("Mejor Índice de Rand (ARI)", f"{ari_jer:.4f}", delta="Jerárquico Ward (k=2)", border=True)
u3.metric(
    "Decisiones Seguras (RL sobre MLP)",
    f"{seg_rl:.2f}%",
    delta=f"Q-Learning ({bloq_inj} bloqueos injustos)",
    border=True,
)

# ------------------------------------------------------------------------------
# 2. Métrica Global (tablas oficiales a ancho completo sin recortes)
# ------------------------------------------------------------------------------
st.subheader("Métrica Global")

st.markdown("**Resumen Oficial — Aprendizaje Profundo (Test Set: 47.074 URLs)**")
if not df_dl.empty:
    st.dataframe(
        df_dl,
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.NumberColumn("Exactitud", format="%.5f"),
            "Precision": st.column_config.NumberColumn("Precisión", format="%.5f"),
            "Recall": st.column_config.NumberColumn("Recall (Leg.)", format="%.5f"),
            "Especificidad": st.column_config.NumberColumn("Sensib. Phishing", format="%.5f"),
            "F1-Score": st.column_config.NumberColumn("F1-Score", format="%.5f"),
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.5f"),
            "Falsos Positivos": st.column_config.NumberColumn("FP (Phishing escapado)", format="%d"),
            "Falsos Negativos": st.column_config.NumberColumn("FN (Legítimo bloqueado)", format="%d"),
        },
        alt="Tabla comparativa de modelos de Deep Learning",
    )
else:
    st.info("Ejecuta comparar_modelos_dl.py para generar la tabla de Deep Learning.")

st.markdown("**Resumen Oficial — Aprendizaje No Supervisado**")
if not df_unsup.empty:
    st.dataframe(df_unsup, width="stretch", hide_index=True, alt="Tabla comparativa de modelos no supervisados")
else:
    st.info("Ejecuta evaluar_clustering.py para generar la tabla no supervisada.")

# Gráfico interactivo global comparando los 3 paradigmas frente a frente
if not df_dl.empty and km_meta and jer_meta and db_meta and eval_rl:
    with st.container(border=True):
        st.markdown("**Comparativa Global Interactiva — Todos los Modelos por Paradigma**")
        st.caption(
            "Cada barra muestra la métrica propia de su paradigma (Exactitud en Test para Deep Learning, "
            "Pureza / Phishing en ruido para No Supervisado y Decisiones Seguras en Test para Q-Learning sobre MLP)."
        )
        filas_glob = []
        for _, r in df_dl.iterrows():
            filas_glob.append({
                "Modelo": str(r["Modelo"]),
                "Paradigma": "Deep Learning",
                "Métrica": "Exactitud (Test)",
                "Valor": round(float(r["Accuracy"]) * 100, 3),
                "Etiqueta": f"{float(r['Accuracy']) * 100:.3f}% (Exactitud)",
            })
        filas_glob.extend([
            {
                "Modelo": "Q-Learning sobre MLP",
                "Paradigma": "Aprendizaje por Refuerzo",
                "Métrica": "Decisiones Seguras (Test)",
                "Valor": round(float(eval_rl.get("decisiones_seguras_porcentaje", 99.98)), 2),
                "Etiqueta": f"{float(eval_rl.get('decisiones_seguras_porcentaje', 99.98)):.2f}% (Dec. Seguras)",
            },
            {
                "Modelo": "Jerárquico Ward (k=2)",
                "Paradigma": "No Supervisado",
                "Métrica": "Pureza Natural",
                "Valor": round(float(jer_meta.get("pureza_clustering", 0.992)) * 100, 2),
                "Etiqueta": f"{float(jer_meta.get('pureza_clustering', 0.992)) * 100:.2f}% (Pureza)",
            },
            {
                "Modelo": "K-Means (k=2)",
                "Paradigma": "No Supervisado",
                "Métrica": "Pureza Natural",
                "Valor": round(float(km_meta.get("pureza", 0.9851)) * 100, 2),
                "Etiqueta": f"{float(km_meta.get('pureza', 0.9851)) * 100:.2f}% (Pureza)",
            },
            {
                "Modelo": f"DBSCAN (eps={db_meta.get('eps', 5.5)})",
                "Paradigma": "No Supervisado",
                "Métrica": "Phishing en Ruido (-1)",
                "Valor": round(float(db_meta.get("precision_deteccion_amenazas_anomalas", 57.5)), 2),
                "Etiqueta": f"{float(db_meta.get('precision_deteccion_amenazas_anomalas', 57.5)):.2f}% (Phishing en Ruido)",
            },
        ])
        df_glob_chart = pd.DataFrame(filas_glob).sort_values("Valor", ascending=False)
        orden_modelos = df_glob_chart["Modelo"].tolist()

        g_bars = (
            alt.Chart(df_glob_chart)
            .mark_bar(cornerRadiusEnd=5, size=26)
            .encode(
                x=alt.X("Valor:Q", scale=alt.Scale(domain=[0, 128]), title="Rendimiento (%)"),
                y=alt.Y("Modelo:N", sort=orden_modelos, title=None),
                color=alt.Color(
                    "Paradigma:N",
                    scale=alt.Scale(
                        domain=["Deep Learning", "No Supervisado", "Aprendizaje por Refuerzo"],
                        range=["#2563EB", "#16A34A", "#DC2626"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Modelo:N", "Paradigma:N", "Métrica:N", alt.Tooltip("Valor:Q", format=".3f")],
            )
        )
        g_txt = g_bars.mark_text(align="left", dx=6, fontWeight="bold", fontSize=11, color="#111827").encode(
            text="Etiqueta:N"
        )
        st.altair_chart(
            (g_bars + g_txt).properties(height=280),
            width="stretch",
            alt="Comparativa global interactiva de rendimiento entre todos los modelos del proyecto",
        )

st.divider()

# ------------------------------------------------------------------------------
# 3. Análisis Visual de Modelos (pestañas limpias como el proyecto anterior)
# ------------------------------------------------------------------------------
st.header("Análisis Visual de Modelos")

tab_dl, tab_unsup, tab_rl, tab_live = st.tabs(
    ["Deep Learning", "No Supervisado", "Aprendizaje por Refuerzo", "Prueba Interactiva"]
)

# === TAB 1: DEEP LEARNING ===
with tab_dl:
    st.subheader("Dataset: PhiUSIIL (Clasificación Binaria — 0: Phishing, 1: Legítimo)")
    modelos_dl_cfg = [
        (
            "Perceptrón Multicapa (MLP)",
            "Arquitectura densa ganadora sobre 50 variables Z-Score",
            os.path.join(DL_RES_DIR, "01_curvas_aprendizaje_mlp.png"),
            os.path.join(DL_RES_DIR, "02_matriz_confusion_mlp.png"),
            os.path.join(DL_RES_DIR, "03_curva_roc_auc_mlp.png"),
        ),
        (
            "Red Convolucional 1D (CNN-1D)",
            "Filtros convolucionales locales sobre vector de características",
            os.path.join(DL_RES_DIR, "05_curvas_aprendizaje_cnn.png"),
            os.path.join(DL_RES_DIR, "06_matriz_confusion_cnn.png"),
            os.path.join(DL_RES_DIR, "07_curva_roc_auc_cnn.png"),
        ),
        (
            "Red Recurrente (LSTM)",
            "Evaluación secuencial tabular comparativa",
            os.path.join(DL_RES_DIR, "08_curvas_aprendizaje_lstm.png"),
            os.path.join(DL_RES_DIR, "09_matriz_confusion_lstm.png"),
            os.path.join(DL_RES_DIR, "10_curva_roc_auc_lstm.png"),
        ),
    ]

    cols_dl = st.columns(3)
    for col, (nombre, desc, fig_curva, fig_cm, fig_roc) in zip(cols_dl, modelos_dl_cfg):
        with col:
            with st.container(border=True):
                st.markdown(f"### {nombre}")
                st.caption(desc)
                _mostrar_imagen(fig_curva, "Curvas de aprendizaje (Loss / Accuracy)", f"Curvas de aprendizaje de {nombre}")
                st.markdown("#### Evaluación")
                _mostrar_imagen(fig_cm, "Matriz de confusión (Test Set)", f"Matriz de confusión de {nombre}")
                _mostrar_imagen(fig_roc, "Curva ROC-AUC", f"Curva ROC-AUC de {nombre}")

    st.subheader("Comparativa consolidada de Deep Learning")
    c_comp1, c_comp2 = st.columns(2)
    with c_comp1:
        with st.container(border=True):
            comp_dl_img = os.path.join(DL_RES_DIR, "09_comparativa_modelos_dl.png")
            if not os.path.exists(comp_dl_img):
                comp_dl_img = os.path.join(PRE1_FIGS_DIR, "09_comparativa_modelos_dl.png")
            _mostrar_imagen(
                comp_dl_img,
                "Comparativa de métricas entre MLP, CNN-1D y LSTM",
                "Comparativa de barras de modelos Deep Learning",
            )
    with c_comp2:
        with st.container(border=True):
            _mostrar_imagen(
                os.path.join(DL_RES_DIR, "04_precision_recall_mlp.png"),
                "Curva Precisión-Recall del modelo ganador (MLP)",
                "Curva Precisión-Recall MLP",
            )

# === TAB 2: NO SUPERVISADO ===
with tab_unsup:
    st.subheader("Algoritmos de Clustering, Detección de Anomalías y Reducción Dimensional")

    # 1. K-Means (Particiones) — Tarjeta ancha de 2 gráficos legibles
    with st.container(border=True):
        st.markdown("### 1. K-Means (Agrupamiento por Particiones)")
        st.caption(
            f"k = {km_meta.get('k', 2)} | Pureza: {km_meta.get('pureza', 0)*100:.2f}% | "
            f"ARI: {km_meta.get('ari', 0):.4f} | Homogeneidad: {km_meta.get('homogeneidad', 0):.4f} | "
            f"Silueta: {km_meta.get('silhouette', 0):.4f}"
        )
        km_c1, km_c2 = st.columns(2)
        with km_c1:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "kmeans_metodo_codo_silueta.png"),
                "Método del codo (WCSS) y coeficiente de silueta",
                "Método del codo y silueta K-Means",
            )
        with km_c2:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "kmeans_analisis_distancias.png"),
                "Distribución de distancias al centroide y matriz entre centroides",
                "Análisis de distancias K-Means",
            )

    # 2. Clustering Jerárquico Aglomerativo (Ward) — Tarjeta ancha de 2 gráficos
    with st.container(border=True):
        st.markdown("### 2. Clustering Jerárquico Aglomerativo (Método Ward)")
        st.caption(
            f"k = {jer_meta.get('n_clusters', 2)} (muestra reproducible de {jer_meta.get('n_muestras', 1000):,} URLs) | "
            f"Pureza: {jer_meta.get('pureza_clustering', 0)*100:.2f}% | "
            f"ARI: {jer_meta.get('adjusted_rand_index', 0):.4f} | "
            f"Homogeneidad: {jer_meta.get('homogeneidad', 0):.4f} | "
            f"Silueta: {jer_meta.get('silhouette', 0):.4f}"
        )
        jer_c1, jer_c2 = st.columns(2)
        with jer_c1:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "14_dendrograma_jerarquico.png"),
                "Dendrograma aglomerativo (Método Ward — últimas 30 fusiones)",
                "Dendrograma clustering jerárquico Ward",
            )
        with jer_c2:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "15_comparativa_clustering.png"),
                "Comparativa directa: K-Means vs Clustering Jerárquico (Ward)",
                "Gráfico comparativo K-Means vs Jerárquico",
            )

    # 3. DBSCAN (Densidad y Anomalías) — Gráfico calibración/PCA + Gráfico visual interactivo de composición
    with st.container(border=True):
        st.markdown("### 3. DBSCAN (Detección de Anomalías y Posibles Ataques Zero-Day)")
        st.caption(
            f"eps = {db_meta.get('eps', 5.5)}, min_samples = {db_meta.get('min_samples', 15)} | "
            f"Muestras: {db_meta.get('n_muestras_analizadas', 20000):,} | "
            f"Clusters densos: {db_meta.get('n_clusters_densos', 4)} | "
            f"Anomalías (-1): {db_meta.get('n_anomalias_detectadas', 520):,} ({db_meta.get('tasa_anomalias_porcentaje', 2.60):.2f}%)"
        )
        db_c1, db_c2 = st.columns([1.8, 1])
        with db_c1:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "13_dbscan_deteccion_anomalias.png"),
                "Calibración k-distance (eps=5.5) y mapa PCA de anomalías detectadas (-1)",
                "Curva k-distance y detección de anomalías DBSCAN",
            )
        with db_c2:
            if db_meta:
                n_phi_a = int(db_meta.get("anomalias_phishing_confirmado", 0))
                n_leg_a = int(db_meta.get("anomalias_legitimas_atipicas", 0))
                total_a = max(1, n_phi_a + n_leg_a)
                df_anom = pd.DataFrame({
                    "Categoría": ["Phishing (Clase 0)", "Legítimo Atípico (Clase 1)"],
                    "Cantidad": [n_phi_a, n_leg_a],
                    "Porcentaje": [f"{n_phi_a / total_a * 100:.1f}%", f"{n_leg_a / total_a * 100:.1f}%"],
                })
                donut_base = alt.Chart(df_anom).encode(
                    theta=alt.Theta("Cantidad:Q", stack=True),
                    color=alt.Color(
                        "Categoría:N",
                        scale=alt.Scale(
                            domain=["Phishing (Clase 0)", "Legítimo Atípico (Clase 1)"],
                            range=["#DC2626", "#2563EB"],
                        ),
                        legend=alt.Legend(orient="bottom", direction="vertical", title=None, padding=10),
                    ),
                    tooltip=["Categoría:N", "Cantidad:Q", "Porcentaje:N"],
                )
                donut = donut_base.mark_arc(innerRadius=42, outerRadius=78, stroke="#FFFFFF", strokeWidth=2)
                labels = (
                    alt.Chart(df_anom)
                    .mark_text(radius=60, color="#FFFFFF", fontWeight="bold", fontSize=12)
                    .encode(
                        theta=alt.Theta("Cantidad:Q", stack=True),
                        text="Porcentaje:N",
                    )
                )
                chart_anom = (donut + labels).properties(
                    title=f"Composición de las {total_a:,} URLs Anómalas (-1)",
                    height=290,
                )
                st.altair_chart(chart_anom, width="stretch", alt="Composición de anomalías DBSCAN por clase real")

    # 4. PCA (Reducción Dimensional) — Tarjeta ancha de 2 gráficos
    with st.container(border=True):
        st.markdown("### 4. PCA (Reducción de Dimensionalidad y Separabilidad Espacial)")
        st.caption("50 características estandarizadas Z-Score proyectadas a 2 y 10 componentes principales")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "14_pca_varianza_explicada.png"),
                "Scree Plot — Varianza explicada individual y acumulada (10 componentes)",
                "Varianza explicada PCA",
            )
        with col_p2:
            _mostrar_imagen(
                os.path.join(UNSUP_RES_DIR, "12_pca_2d_clusters_kmeans.png"),
                "Proyección PCA 2D: Clases reales (0=Phishing, 1=Legítimo) vs Clusters K-Means",
                "Proyección PCA 2D clases reales vs K-Means",
            )

# === TAB 3: APRENDIZAJE POR REFUERZO ===
with tab_rl:
    st.subheader("Aprendizaje por Refuerzo sobre Deep Learning (Q-Learning + MLP + K-Means)")
    st.markdown(
        "El agente de refuerzo recibe el riesgo estimado por el modelo **MLP sobre las 50 características** junto con "
        "la distancia geométrica al centroide de **K-Means**, optimizando mediante la ecuación de Bellman la acción "
        "operativa (`ALLOW`, `BLOCK` o `SANDBOX`) frente al costo asimétrico de los errores en ciberseguridad."
    )

    if eval_rl:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Decisiones seguras (Test)", f"{eval_rl.get('decisiones_seguras_porcentaje', 0):.2f}%", border=True)
        r2.metric("Bloqueos injustos (Legítimos)", f"{eval_rl.get('bloqueos_legitimos_injustos', 0)}", border=True)
        r3.metric("URLs aisladas en Sandbox", f"{eval_rl.get('enviadas_a_sandbox', 0)}", border=True)
        r4.metric("Brechas (Phishing permitido)", f"{eval_rl.get('brechas_phishing_permitido', 0)}", border=True)

    col_rl1, col_rl2 = st.columns(2)
    with col_rl1:
        with st.container(border=True):
            st.markdown("#### Curvas de convergencia (8.000 episodios)")
            _mostrar_imagen(
                os.path.join(RL_RES_DIR, "15_convergencia_qlearning.png"),
                "Convergencia de recompensa acumulada y tasa de decisiones seguras",
                "Curva de convergencia Q-Learning",
            )
    with col_rl2:
        with st.container(border=True):
            st.markdown("#### Política óptima aprendida y evaluación en Test Set")
            _mostrar_imagen(
                os.path.join(RL_RES_DIR, "16_politica_y_evaluacion_qlearning.png"),
                "Heatmap Q*(s, a) sobre MLP y distribución de decisiones en 47.074 URLs",
                "Mapa de calor de política óptima Q-Learning y evaluación en Test",
            )

# === TAB 4: PRUEBA INTERACTIVA (FRAGMENTO INDEPENDIENTE — TODOS LOS MODELOS + 47.074 URLs) ===
@st.fragment
def seccion_prueba_interactiva():
    from models.reinforcement_learning.agente_qlearning import discretizar_estado_dl

    st.header("Prueba interactiva multi-paradigma")

    with st.spinner("Cargando modelos (MLP, CNN-1D, LSTM, K-Means, PCA, Q-Learning) y las 47.074 URLs de prueba..."):
        modelo_mlp, modelo_cnn, modelo_lstm, modelo_kmeans, modelo_pca, q_table = cargar_modelos_inferencia()
        df_test_all, df_bg = cargar_test_completo()

    total_urls = len(df_test_all)
    cluster_phishing_id = int(rl_meta.get("cluster_phishing_id", km_meta.get("cluster_phishing_id", 1)))
    cluster_legit_id = 1 - cluster_phishing_id
    umbral_anomalia = float(rl_meta.get("umbral_dist_anomalia_p90", km_meta.get("distancia_p90_global", 7.12)))
    features_cols = [c for c in df_test_all.select_dtypes(include=[np.number]).columns if c != "label"]

    ctrl1, ctrl2 = st.columns([1.3, 1])
    with ctrl1:
        modo = st.segmented_control(
            "Modo de inspección",
            options=[f"URLs Reales ({total_urls:,})", "Simulación Manual"],
            default=f"URLs Reales ({total_urls:,})",
        )
        if modo is None:
            modo = f"URLs Reales ({total_urls:,})"
    with ctrl2:
        modelo_dl_sel = st.segmented_control(
            "Red neuronal para decisión RL",
            options=["MLP", "CNN-1D", "LSTM"],
            default="MLP",
        )
        if modelo_dl_sel is None:
            modelo_dl_sel = "MLP"

    url_actual = None
    etiqueta_real = None

    with st.container(border=True):
        if modo.startswith("URLs Reales"):
            c_f1, c_f2, c_f3 = st.columns([1.1, 1.3, 1.6])
            with c_f1:
                filtro_clase = st.selectbox(
                    "Filtrar clase",
                    ["Todas (47.074)", "Phishing (Clase 0)", "Legítimas (Clase 1)"],
                )
            with c_f2:
                busqueda = st.text_input(
                    "Buscar dominio o texto (opcional)",
                    placeholder="Ej.: bank, login, .edu",
                )

            if filtro_clase.startswith("Phishing"):
                df_filt = df_test_all[df_test_all["label"] == 0]
            elif filtro_clase.startswith("Legítimas"):
                df_filt = df_test_all[df_test_all["label"] == 1]
            else:
                df_filt = df_test_all

            if busqueda.strip() and "URL" in df_filt.columns:
                mask_q = df_filt["URL"].astype(str).str.contains(busqueda.strip(), case=False, na=False, regex=False)
                if mask_q.any():
                    df_filt = df_filt[mask_q]
                else:
                    st.warning("Sin coincidencias para esa búsqueda; mostrando el conjunto filtrado completo.")

            df_filt = df_filt.reset_index(drop=True)
            max_idx = max(0, len(df_filt) - 1)

            with c_f3:
                if max_idx == 0:
                    idx_sel = 0
                    st.text_input(
                        "Índice de URL (disponibles: 1)",
                        value="0 (coincidencia exacta)",
                        disabled=True,
                    )
                else:
                    idx_sel = st.slider(
                        f"Índice de URL (disponibles: {len(df_filt):,})",
                        0,
                        max_idx,
                        0,
                    )

            muestra = df_filt.iloc[idx_sel]
            etiqueta_real = int(muestra["label"])
            url_actual = str(muestra["URL"]) if "URL" in muestra.index else "N/A"
            vector_x = muestra[features_cols].values.reshape(1, -1).astype(np.float32)

            u_col1, u_col2 = st.columns([2.2, 1], vertical_alignment="center")
            with u_col1:
                with st.container(border=True):
                    st.caption("URL inspeccionada (enlace desactivado por seguridad)")
                    st.code(url_actual[:95] + ("..." if len(url_actual) > 95 else ""), language=None)
            with u_col2:
                if etiqueta_real == 0:
                    st.metric("Etiqueta real (Ground Truth)", "PHISHING", delta="Clase 0 (Amenaza)", delta_color="inverse", border=True)
                else:
                    st.metric("Etiqueta real (Ground Truth)", "LEGÍTIMO", delta="Clase 1 (Seguro)", delta_color="normal", border=True)
        else:
            st.subheader("Simulación manual de características estructurales (Z-Score)")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                sim_val = st.slider("URLSimilarityIndex", -3.0, 2.0, 0.0, 0.1)
            with m2:
                len_val = st.slider("URLLength", -2.0, 5.0, 0.0, 0.1)
            with m3:
                spc_val = st.slider("SpacialCharRatioInURL", -2.0, 5.0, 0.0, 0.1)
            with m4:
                https_val = st.selectbox(
                    "Protocolo HTTPS",
                    [1.0, -1.5],
                    format_func=lambda x: "Sí (Z = +1.0)" if x > 0 else "No (Z = -1.5)",
                )
            vector_x = np.zeros((1, len(features_cols)), dtype=np.float32)
            for col_name, val in [
                ("URLSimilarityIndex", sim_val),
                ("URLLength", len_val),
                ("SpacialCharRatioInURL", spc_val),
                ("IsHTTPS", https_val),
            ]:
                if col_name in features_cols:
                    vector_x[0, features_cols.index(col_name)] = val

    # --------------------------------------------------------------------------
    # Inferencia simultánea de TODOS los modelos (MLP + CNN-1D + LSTM + K-Means + PCA + Q-Learning)
    # --------------------------------------------------------------------------
    vector_x_seq = vector_x.reshape(1, len(features_cols), 1)
    vector_x_f64 = vector_x.astype(np.float64)

    probs_dl = {}
    if modelo_mlp is not None:
        probs_dl["MLP"] = 1.0 - float(modelo_mlp.predict(vector_x, verbose=0)[0, 0])
    if modelo_cnn is not None:
        probs_dl["CNN-1D"] = 1.0 - float(modelo_cnn.predict(vector_x_seq, verbose=0)[0, 0])
    if modelo_lstm is not None:
        probs_dl["LSTM"] = 1.0 - float(modelo_lstm.predict(vector_x_seq, verbose=0)[0, 0])

    prob_phishing_activa = probs_dl.get(modelo_dl_sel, 0.5)
    es_cluster_phishing = False
    dist_centroide = 0.0
    dist_legit = 0.0
    dist_phish = 0.0
    coord_actual = np.array([0.0, 0.0])

    v1, v2, v3 = st.columns(3)

    # A. Deep Learning — Comparativa visual en vivo de MLP, CNN-1D y LSTM
    with v1:
        with st.container(border=True, height="stretch"):
            st.markdown("#### A. Deep Learning (3 Redes en Vivo)")
            if probs_dl:
                veredicto_dl = "PHISHING" if prob_phishing_activa >= 0.5 else "LEGÍTIMO"
                st.metric(
                    f"Riesgo Phishing ({modelo_dl_sel})",
                    f"{prob_phishing_activa * 100:.2f}%",
                    delta=veredicto_dl,
                    delta_color="inverse" if prob_phishing_activa >= 0.5 else "normal",
                )
                df_dl_live = pd.DataFrame({
                    "Modelo": list(probs_dl.keys()),
                    "Probabilidad": [v * 100.0 for v in probs_dl.values()],
                    "Estado": ["Phishing" if v >= 0.5 else "Legítimo" for v in probs_dl.values()],
                })
                dl_bars = (
                    alt.Chart(df_dl_live)
                    .mark_bar(cornerRadiusEnd=4, size=24)
                    .encode(
                        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 122]), title="Riesgo Phishing (%)"),
                        y=alt.Y("Modelo:N", sort=["MLP", "CNN-1D", "LSTM"], title=None),
                        color=alt.Color(
                            "Estado:N",
                            scale=alt.Scale(domain=["Phishing", "Legítimo"], range=["#DC2626", "#16A34A"]),
                            legend=None,
                        ),
                        tooltip=["Modelo:N", alt.Tooltip("Probabilidad:Q", format=".2f"), "Estado:N"],
                    )
                )
                dl_txt = dl_bars.mark_text(align="left", dx=4, fontWeight="bold", fontSize=11, color="#111827").encode(
                    text=alt.Text("Probabilidad:Q", format=".1f")
                )
                st.altair_chart(
                    (dl_bars + dl_txt).properties(height=145),
                    width="stretch",
                    alt="Probabilidad de phishing en vivo para MLP, CNN-1D y LSTM",
                )
            else:
                st.warning("Modelos Deep Learning no disponibles.")

    # B. No Supervisado — Gráfico visual de distancias a centroides K-Means y umbral de anomalía
    with v2:
        with st.container(border=True, height="stretch"):
            st.markdown("#### B. No Supervisado (K-Means + PCA)")
            if modelo_kmeans is not None and modelo_pca is not None:
                cluster = int(modelo_kmeans.predict(vector_x_f64)[0])
                all_d = modelo_kmeans.transform(vector_x_f64)[0]
                dist_centroide = float(all_d[cluster])
                dist_legit = float(all_d[cluster_legit_id])
                dist_phish = float(all_d[cluster_phishing_id])
                coord_actual = modelo_pca.transform(vector_x_f64)[0]

                es_cluster_phishing = (cluster == cluster_phishing_id)
                perfil = "Perfil Phishing" if es_cluster_phishing else "Perfil Legítimo"
                st.metric(
                    f"Cluster {cluster}",
                    perfil,
                    delta="Anomalía (>P90)" if dist_centroide > umbral_anomalia else "Densidad normal",
                    delta_color="inverse" if dist_centroide > umbral_anomalia else "normal",
                )

                df_dist_live = pd.DataFrame({
                    "Centroide": ["Legítimo", "Phishing"],
                    "Distancia": [dist_legit, dist_phish],
                })
                max_d = max(dist_legit, dist_phish, umbral_anomalia) * 1.18
                dist_bars = (
                    alt.Chart(df_dist_live)
                    .mark_bar(cornerRadiusEnd=4, size=24)
                    .encode(
                        x=alt.X("Distancia:Q", scale=alt.Scale(domain=[0, max_d]), title="Distancia euclidiana (menor = más afín)"),
                        y=alt.Y("Centroide:N", title=None),
                        color=alt.Color(
                            "Centroide:N",
                            scale=alt.Scale(domain=["Legítimo", "Phishing"], range=["#2563EB", "#DC2626"]),
                            legend=None,
                        ),
                        tooltip=["Centroide:N", alt.Tooltip("Distancia:Q", format=".2f")],
                    )
                )
                rule_p90 = (
                    alt.Chart(pd.DataFrame({"x": [umbral_anomalia]}))
                    .mark_rule(color="#F59E0B", strokeDash=[4, 4], strokeWidth=2)
                    .encode(x="x:Q")
                )
                dist_txt = dist_bars.mark_text(align="left", dx=4, fontWeight="bold", fontSize=11, color="#111827").encode(
                    text=alt.Text("Distancia:Q", format=".2f")
                )
                st.altair_chart(
                    (dist_bars + dist_txt + rule_p90).properties(height=145),
                    width="stretch",
                    alt="Distancia de la URL a los centroides Legítimo y Phishing con umbral P90",
                )
            else:
                st.warning("Modelos no supervisados no disponibles.")

    # C. Aprendizaje por Refuerzo — Gráfico visual de Valores Q (Allow / Block / Sandbox)
    with v3:
        with st.container(border=True, height="stretch"):
            st.markdown("#### C. Mitigación (Q-Learning sobre DL)")
            if q_table is not None:
                estado_mdp = discretizar_estado_dl(
                    prob_phishing_activa, es_cluster_phishing, dist_centroide, umbral_anomalia
                )
                q_vals = q_table[estado_mdp]
                accion = int(np.argmax(q_vals))
                nombres_cortos = ["ALLOW", "BLOCK", "SANDBOX"]
                deltas_acc = ["Permitir", "Bloquear", "Aislar en Sandbox"]

                st.metric(
                    "Acción óptima RL",
                    nombres_cortos[accion],
                    delta=f"{deltas_acc[accion]} | Estado {estado_mdp}",
                    delta_color="normal" if accion == 0 else ("inverse" if accion == 1 else "off"),
                )

                df_q_live = pd.DataFrame({
                    "Acción": nombres_cortos,
                    "Valor Q": [float(q_vals[0]), float(q_vals[1]), float(q_vals[2])],
                    "Color": ["#16A34A" if accion == 0 else "#CBD5E1", "#DC2626" if accion == 1 else "#CBD5E1", "#F59E0B" if accion == 2 else "#CBD5E1"],
                })
                q_min = min(0.0, float(np.min(q_vals)) * 1.15)
                q_max = max(10.0, float(np.max(q_vals)) * 1.28)
                q_bars = (
                    alt.Chart(df_q_live)
                    .mark_bar(cornerRadiusEnd=4, size=24)
                    .encode(
                        x=alt.X("Valor Q:Q", scale=alt.Scale(domain=[q_min, q_max]), title="Valor Q aprendido (Bellman)"),
                        y=alt.Y("Acción:N", sort=nombres_cortos, title=None),
                        color=alt.Color("Color:N", scale=None, legend=None),
                        tooltip=["Acción:N", alt.Tooltip("Valor Q:Q", format=".2f")],
                    )
                )
                q_txt = q_bars.mark_text(align="left", dx=4, fontWeight="bold", fontSize=11, color="#111827").encode(
                    text=alt.Text("Valor Q:Q", format=".1f")
                )
                st.altair_chart(
                    (q_bars + q_txt).properties(height=145),
                    width="stretch",
                    alt="Comparación de valores Q para Allow, Block y Sandbox",
                )
            else:
                st.warning("Tabla Q-Learning no cargada.")

    # Gráfico interactivo Altair de proyección PCA 2D
    if modelo_pca is not None:
        with st.container(border=True):
            st.subheader("Ubicación interactiva de la URL en el espacio PCA 2D")
            X_sub = df_bg[features_cols].values.astype(np.float64)
            pca_sub = modelo_pca.transform(X_sub)
            y_sub = df_bg["label"].values
            urls_sub = df_bg["URL"].astype(str).values if "URL" in df_bg.columns else ["URL"] * len(df_bg)

            df_plot = pd.DataFrame({
                "PC1": pca_sub[:, 0],
                "PC2": pca_sub[:, 1],
                "Clase": np.where(y_sub == 1, "Legítimo (Clase 1)", "Phishing (Clase 0)"),
                "URL": [u[:60] for u in urls_sub],
            })
            df_target = pd.DataFrame({
                "PC1": [float(coord_actual[0])],
                "PC2": [float(coord_actual[1])],
                "Clase": ["URL Inspeccionada"],
                "URL": [url_actual[:60] if url_actual else "Simulación manual"],
            })

            base_points = (
                alt.Chart(df_plot)
                .mark_circle(size=45, opacity=0.45)
                .encode(
                    x=alt.X("PC1:Q", title="Componente Principal 1 (18.27% varianza)"),
                    y=alt.Y("PC2:Q", title="Componente Principal 2 (10.16% varianza)"),
                    color=alt.Color(
                        "Clase:N",
                        scale=alt.Scale(
                            domain=["Legítimo (Clase 1)", "Phishing (Clase 0)"],
                            range=["#2563EB", "#DC2626"],
                        ),
                        legend=alt.Legend(title="Categoría"),
                    ),
                    tooltip=["Clase:N", "URL:N", alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")],
                )
            )

            target_point = (
                alt.Chart(df_target)
                .mark_point(shape="diamond", size=260, filled=True, color="#F59E0B", stroke="#111827", strokeWidth=2)
                .encode(
                    x="PC1:Q",
                    y="PC2:Q",
                    tooltip=["Clase:N", "URL:N", alt.Tooltip("PC1:Q", format=".2f"), alt.Tooltip("PC2:Q", format=".2f")],
                )
            )

            chart = (base_points + target_point).properties(height=360).interactive()
            st.altair_chart(chart, width="stretch", alt="Proyección interactiva PCA 2D de URLs legítimas y phishing")


with tab_live:
    seccion_prueba_interactiva()
