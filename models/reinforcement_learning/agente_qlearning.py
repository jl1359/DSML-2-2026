"""
Modulo de Aprendizaje por Refuerzo sobre Deep Learning:
Agente Q-Learning conectado al Modelo MLP y Validacion Geometrica K-Means.
Materia: Machine Learning y Ciencia de los Datos (2026)
Docente: Lic. Patricia Rodriguez Bilbao
Basado en: 1.11 Aprendizaje por Refuerzo (Procesos de Decision de Markov y Ecuacion de Bellman)

Arquitectura Integrada (Percepcion Profunda -> Decision Dinamica):
- Percepcion: El modelo MLP entrenado procesa las 50 caracteristicas continuas Z-Score
  para estimar P(Phishing), complementado por la distancia al centroide de K-Means.
- Estado MDP (5 x 2 x 2 = 20 estados):
    1. Nivel de riesgo MLP (5 niveles: Muy Bajo, Bajo, Dudoso/Incierto, Alto, Critico)
    2. Perfil del cluster K-Means (0 = Perfil Legitimo, 1 = Perfil Phishing)
    3. Alerta de anomalia geometrica (0 = Normal, 1 = Distancia atipica > P90)
- Acciones:
    0 = ALLOW (Permitir trafico)
    1 = BLOCK (Bloquear en cortafuegos)
    2 = SANDBOX (Aislar para inspeccion segura)
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_phiusiil_processed

GUARDADOS_DIR = os.path.join(BASE_DIR, "models", "reinforcement_learning", "guardados")
RESULTADOS_DIR = os.path.join(BASE_DIR, "models", "reinforcement_learning", "resultados")
DOCS_FIGS_DIR = os.path.join(BASE_DIR, "docs", "informe_final", "figuras")
PRE1_FIGS_DIR = os.path.join(BASE_DIR, "docs", "pre_informe_1", "figuras")

os.makedirs(GUARDADOS_DIR, exist_ok=True)
os.makedirs(RESULTADOS_DIR, exist_ok=True)
os.makedirs(DOCS_FIGS_DIR, exist_ok=True)
os.makedirs(PRE1_FIGS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})


def discretizar_estado_dl(prob_phishing, es_cluster_phishing, dist_centroide, umbral_anomalia):
    """
    Mapea la percepcion del modelo de Deep Learning (MLP) y del clustering (K-Means)
    al espacio discreto de 20 estados (5 x 2 x 2) del agente Q-Learning.
    """
    if prob_phishing < 0.05:
        s_riesgo = 0  # Muy bajo (alta confianza legitimo)
    elif prob_phishing < 0.30:
        s_riesgo = 1  # Bajo
    elif prob_phishing <= 0.70:
        s_riesgo = 2  # Zona dudosa / alta incertidumbre (candidato a Sandbox)
    elif prob_phishing <= 0.95:
        s_riesgo = 3  # Alto
    else:
        s_riesgo = 4  # Critico (alta confianza phishing)

    s_cluster = int(bool(es_cluster_phishing))
    s_anomalia = int(dist_centroide > umbral_anomalia)
    return (s_riesgo, s_cluster, s_anomalia)


def calcular_recompensa(accion, etiqueta_real):
    """
    Funcion de recompensa asimetrica R(s, a) alineada con PhiUSIIL:
    - etiqueta_real == 0: Sitio de PHISHING (Amenaza)
    - etiqueta_real == 1: Sitio LEGITIMO (Seguro)
    """
    if etiqueta_real == 0:  # PHISHING
        if accion == 0:     # ALLOW -> Brecha de seguridad critica
            return -100.0
        elif accion == 1:   # BLOCK -> Amenaza bloqueada con exito
            return 15.0
        else:               # SANDBOX -> Amenaza contenida con leve latencia
            return 8.0
    else:                   # LEGITIMO (etiqueta_real == 1)
        if accion == 0:     # ALLOW -> Navegacion fluida
            return 10.0
        elif accion == 1:   # BLOCK -> Falso positivo (bloqueo injusto)
            return -25.0
        else:               # SANDBOX -> Inspeccion segura sin bloqueo definitivo
            return 3.0


class EntornoDefensaSobreDL:
    """
    Entorno MDP de simulacion de cortafuegos inteligente alimentado directamente
    por las inferencias del modelo MLP (50 caracteristicas) y K-Means.
    Incluye una fraccion controlada de escenarios de incertidumbre / ofuscacion
    (concept drift / Zero-Day) para garantizar la exploracion completa de los 20 estados.
    """
    def __init__(self, estados_reales, etiquetas_reales, prob_escenario_incierto=0.20, random_state=42):
        self.estados_reales = estados_reales
        self.etiquetas_reales = etiquetas_reales
        self.n_muestras = len(etiquetas_reales)
        self.prob_escenario_incierto = prob_escenario_incierto
        self.rng = np.random.default_rng(random_state)
        self.estado_actual = (0, 0, 0)
        self.etiqueta_actual = 1

    def _muestrear_transicion(self):
        if self.rng.random() < self.prob_escenario_incierto:
            # Simular trafico en zona de incertidumbre / ataques ofuscados (Zero-Day)
            # calibrados con probabilidades realistas por nivel de riesgo
            s_riesgo = int(self.rng.choice([1, 2, 3], p=[0.25, 0.50, 0.25]))
            s_cluster = int(self.rng.integers(0, 2))
            s_anomalia = int(self.rng.integers(0, 2))
            # Probabilidad real de que sea phishing (etiqueta 0) segun el nivel de riesgo
            p_phish_real = {1: 0.15, 2: 0.50, 3: 0.85}[s_riesgo]
            if s_anomalia == 1:
                p_phish_real = min(0.95, p_phish_real + 0.05)
            etiqueta = 0 if self.rng.random() < p_phish_real else 1
            return (s_riesgo, s_cluster, s_anomalia), etiqueta
        else:
            idx = int(self.rng.integers(0, self.n_muestras))
            return self.estados_reales[idx], int(self.etiquetas_reales[idx])

    def reset(self):
        self.estado_actual, self.etiqueta_actual = self._muestrear_transicion()
        return self.estado_actual

    def paso(self, accion):
        etiqueta_real = self.etiqueta_actual
        recompensa = calcular_recompensa(accion, etiqueta_real)
        siguiente_estado, siguiente_etiqueta = self._muestrear_transicion()
        self.estado_actual = siguiente_estado
        self.etiqueta_actual = siguiente_etiqueta
        return siguiente_estado, recompensa, etiqueta_real


def _obtener_percepcion_dl_kmeans(df, modelo_mlp, modelo_kmeans, cluster_phishing_id, umbral_anomalia=None):
    """Ejecuta la percepcion del MLP (50 features) + K-Means sobre todo un DataFrame."""
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "label"]
    X_f32 = df[feature_cols].to_numpy(dtype=np.float32)
    X_f64 = X_f32.astype(np.float64)
    y = df["label"].to_numpy(dtype=np.int32)

    # Inferencia del MLP: salida es P(Clase 1 = Legitimo)
    probs_legit = modelo_mlp.predict(X_f32, batch_size=2048, verbose=0).reshape(-1)
    probs_phishing = 1.0 - probs_legit

    # Inferencia de K-Means: cluster asignado y distancia euclidiana al centroide
    clusters = modelo_kmeans.predict(X_f64)
    dists_all = modelo_kmeans.transform(X_f64)
    dists_asignadas = dists_all[np.arange(len(X_f64)), clusters]

    if umbral_anomalia is None:
        umbral_anomalia = float(np.percentile(dists_asignadas, 90))

    es_cluster_phish = (clusters == cluster_phishing_id)
    estados = [
        discretizar_estado_dl(
            float(probs_phishing[i]),
            bool(es_cluster_phish[i]),
            float(dists_asignadas[i]),
            umbral_anomalia,
        )
        for i in range(len(y))
    ]
    return estados, y, probs_phishing, umbral_anomalia


def entrenar_agente_qlearning():
    import tensorflow as tf

    print("[INFO] Cargando datos procesados, modelo MLP (Deep Learning) y K-Means...")
    train_df, test_df = load_phiusiil_processed()

    path_mlp = os.path.join(BASE_DIR, "models", "deep_learning", "guardados", "modelo_mlp_phishing.keras")
    path_kmeans = os.path.join(BASE_DIR, "models", "unsupervised", "guardados", "modelo_kmeans.pkl")
    path_kmeans_meta = os.path.join(BASE_DIR, "models", "unsupervised", "resultados", "kmeans_metricas.json")

    if not os.path.exists(path_mlp):
        raise FileNotFoundError(f"No se encontro el modelo MLP entrenado en {path_mlp}")
    if not os.path.exists(path_kmeans):
        raise FileNotFoundError(f"No se encontro el modelo K-Means en {path_kmeans}")

    modelo_mlp = tf.keras.models.load_model(path_mlp)
    modelo_kmeans = joblib.load(path_kmeans)

    cluster_phishing_id = 1
    if os.path.exists(path_kmeans_meta):
        with open(path_kmeans_meta, "r", encoding="utf-8") as f:
            km_meta = json.load(f)
            cluster_phishing_id = int(km_meta.get("cluster_phishing_id", 1))

    print("[INFO] Extrayendo percepcion profunda (MLP sobre 50 caracteristicas) en Train y Test...")
    estados_train, y_train, _, umbral_anomalia = _obtener_percepcion_dl_kmeans(
        train_df, modelo_mlp, modelo_kmeans, cluster_phishing_id, umbral_anomalia=None
    )
    estados_test, y_test, _, _ = _obtener_percepcion_dl_kmeans(
        test_df, modelo_mlp, modelo_kmeans, cluster_phishing_id, umbral_anomalia=umbral_anomalia
    )
    print(f"[OK] Percepcion lista. Umbral de anomalia geometrica (P90): {umbral_anomalia:.4f}")

    # 1. Entrenamiento Q-Learning sobre el entorno alimentado por Deep Learning
    entorno = EntornoDefensaSobreDL(estados_train, y_train, prob_escenario_incierto=0.20, random_state=42)

    n_estados = (5, 2, 2)
    n_acciones = 3
    Q = np.zeros(n_estados + (n_acciones,), dtype=np.float64)

    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.9994
    episodios = 8000
    pasos_por_episodio = 30

    rng = np.random.default_rng(42)
    print(f"[INFO] Iniciando entrenamiento Q-Learning sobre MLP ({episodios:,} episodios)...")
    historial_recompensas = []
    brechas_seguridad = []
    aciertos = []

    for ep in range(episodios):
        estado = entorno.reset()
        recompensa_acumulada = 0.0
        brechas_ep = 0
        aciertos_ep = 0

        for _ in range(pasos_por_episodio):
            if rng.random() < epsilon:
                accion = int(rng.integers(0, n_acciones))
            else:
                accion = int(np.argmax(Q[estado]))

            siguiente_estado, recompensa, etiqueta_real = entorno.paso(accion)

            # Ecuacion de Bellman (Q-Learning)
            mejor_q_siguiente = float(np.max(Q[siguiente_estado]))
            delta = recompensa + gamma * mejor_q_siguiente - Q[estado][accion]
            Q[estado][accion] += alpha * delta

            # Metricas de ciberseguridad (0 = Phishing, 1 = Legitimo)
            if accion == 0 and etiqueta_real == 0:
                brechas_ep += 1
            if (accion == 0 and etiqueta_real == 1) or (accion in [1, 2] and etiqueta_real == 0):
                aciertos_ep += 1

            estado = siguiente_estado
            recompensa_acumulada += recompensa

        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        historial_recompensas.append(recompensa_acumulada)
        brechas_seguridad.append(brechas_ep)
        aciertos.append(aciertos_ep / pasos_por_episodio)

        if (ep + 1) % 2000 == 0:
            rec_media = float(np.mean(historial_recompensas[-500:]))
            print(f"      Episodio {ep+1:5d} / {episodios} | Recompensa Media: {rec_media:6.1f} | Epsilon: {epsilon:.3f}")

    # 2. Evaluacion rigurosa de la politica aprendida sobre el Test Set real (47,074 URLs)
    acciones_test = np.array([int(np.argmax(Q[s])) for s in estados_test], dtype=np.int32)
    recompensas_test = np.array(
        [calcular_recompensa(int(acciones_test[i]), int(y_test[i])) for i in range(len(y_test))],
        dtype=np.float64,
    )

    brechas_test = int(np.sum((acciones_test == 0) & (y_test == 0)))
    bloqueos_injustos_test = int(np.sum((acciones_test == 1) & (y_test == 1)))
    sandbox_test = int(np.sum(acciones_test == 2))
    decisiones_seguras_test = float(
        np.mean(((acciones_test == 0) & (y_test == 1)) | ((acciones_test != 0) & (y_test == 0))) * 100
    )

    nombres_acc = ["ALLOW", "BLOCK", "SANDBOX"]
    nombres_riesgo = [
        "0_MuyBajo (<5%)",
        "1_Bajo (5-30%)",
        "2_Dudoso (30-70%)",
        "3_Alto (70-95%)",
        "4_Critico (>95%)",
    ]
    politica_resumen = {}
    print("\n=== POLITICA OPTIMA APRENDIDA (Q-LEARNING SOBRE MLP + K-MEANS) ===")
    for r_idx, r_nom in enumerate(nombres_riesgo):
        # Mostrar accion para caso normal (anomalia=0) y anomalo (anomalia=1)
        acc_normal_leg = nombres_acc[int(np.argmax(Q[r_idx, 0, 0]))]
        acc_normal_phi = nombres_acc[int(np.argmax(Q[r_idx, 1, 0]))]
        acc_anom = nombres_acc[int(np.argmax(Q[r_idx, 1, 1]))]
        politica_resumen[r_nom] = {
            "cluster_legitimo_normal": acc_normal_leg,
            "cluster_phishing_normal": acc_normal_phi,
            "anomalia_geometrica": acc_anom,
        }
        print(f"  {r_nom:18s} -> Normal(C-Leg): {acc_normal_leg:7s} | Normal(C-Phi): {acc_normal_phi:7s} | Anomalia: {acc_anom}")

    print("\n=== EVALUACION EN CONJUNTO DE PRUEBA REAL (47,074 URLs) ===")
    print(f"  Tasa de decisiones seguras:       {decisiones_seguras_test:.4f}%")
    print(f"  Brechas de seguridad (Phishing permitido): {brechas_test}")
    print(f"  Bloqueos injustos (Legitimo bloqueado):    {bloqueos_injustos_test}")
    print(f"  URLs derivadas a Sandbox:                  {sandbox_test}")
    print(f"  Recompensa media por URL en Test:          {np.mean(recompensas_test):.4f}")

    # 3. Curvas de Convergencia
    ventana = 200
    media_movil = pd.Series(historial_recompensas).rolling(window=ventana).mean()
    tasa_acierto_movil = pd.Series(aciertos).rolling(window=ventana).mean() * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(historial_recompensas, alpha=0.15, color="#7f8c8d", label="Recompensa Episodio")
    ax1.plot(media_movil, color="#2980b9", lw=2, label=f"Media Movil ({ventana} ep)")
    ax1.set_title("Convergencia Q-Learning sobre Deep Learning (MLP)", fontweight="bold")
    ax1.set_xlabel("Episodio de Entrenamiento")
    ax1.set_ylabel("Recompensa Acumulada")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(tasa_acierto_movil, color="#27ae60", lw=2, label="Efectividad en Seguridad (%)")
    ax2.set_title("Evolucion de Decisiones Seguras (Allow / Block / Sandbox)", fontweight="bold")
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("Efectividad (%)")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    grafica_path = os.path.join(RESULTADOS_DIR, "15_convergencia_qlearning.png")
    plt.savefig(grafica_path, dpi=300)
    plt.savefig(os.path.join(DOCS_FIGS_DIR, "15_convergencia_qlearning.png"), dpi=300)
    plt.savefig(os.path.join(PRE1_FIGS_DIR, "15_convergencia_qlearning.png"), dpi=300)
    plt.close()
    print(f"[OK] Grafica de convergencia guardada en: {grafica_path}")

    # 3B. Grafica de Politica Optima Aprendida (Heatmap Q) + Evaluacion en Test Set Real
    from matplotlib.colors import ListedColormap

    fig, (ax_hm, ax_bar) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.15, 1]})

    # Panel Izquierdo: Heatmap de Politica Optima (5 niveles riesgo MLP x 4 contextos K-Means/Anomalia)
    contextos = [
        "C-Legitimo\nNormal",
        "C-Legitimo\nAnomalia (>P90)",
        "C-Phishing\nNormal",
        "C-Phishing\nAnomalia (>P90)",
    ]
    etiquetas_riesgo_cortas = [
        "Muy Bajo (<5%)",
        "Bajo (5-30%)",
        "Dudoso (30-70%)",
        "Alto (70-95%)",
        "Critico (>95%)",
    ]
    matriz_acc = np.zeros((5, 4), dtype=int)
    anotaciones = np.empty((5, 4), dtype=object)
    pares_ctx = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for r_i in range(5):
        for c_j, (s_cl, s_an) in enumerate(pares_ctx):
            q_vals = Q[r_i, s_cl, s_an]
            best_a = int(np.argmax(q_vals))
            matriz_acc[r_i, c_j] = best_a
            anotaciones[r_i, c_j] = f"{nombres_acc[best_a]}\n(Q={q_vals[best_a]:.1f})"

    # Colores: 0=ALLOW (verde), 1=BLOCK (rojo), 2=SANDBOX (ambar)
    cmap_acc = ListedColormap(["#27ae60", "#e74c3c", "#f39c12"])
    ax_hm.imshow(matriz_acc, cmap=cmap_acc, vmin=0, vmax=2, aspect="auto")
    for r_i in range(5):
        for c_j in range(4):
            ax_hm.text(
                c_j, r_i, anotaciones[r_i, c_j],
                ha="center", va="center", color="white", fontsize=9.5, fontweight="bold"
            )
    ax_hm.set_xticks(range(4))
    ax_hm.set_xticklabels(contextos, fontsize=9.5, fontweight="bold")
    ax_hm.set_yticks(range(5))
    ax_hm.set_yticklabels(etiquetas_riesgo_cortas, fontsize=9.5, fontweight="bold")
    ax_hm.set_xlabel("Contexto No Supervisado (K-Means y Distancia al Centroide)", fontweight="bold")
    ax_hm.set_ylabel("Nivel de Riesgo Estimado por MLP (50 Caracteristicas)", fontweight="bold")
    ax_hm.set_title("Politica Optima Aprendida Q*(s, a) sobre Deep Learning", fontweight="bold", pad=12)
    ax_hm.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    # Panel Derecho: Evaluacion Real en Conjunto de Prueba (47,074 URLs) por Clase Real
    conteo_leg = [int(np.sum((acciones_test == a) & (y_test == 1))) for a in range(3)]
    conteo_phi = [int(np.sum((acciones_test == a) & (y_test == 0))) for a in range(3)]

    x_pos = np.arange(3)
    w = 0.35
    b_leg = ax_bar.bar(x_pos - w / 2, conteo_leg, w, label="Sitios Legitimos (Clase 1)", color="#2980b9", edgecolor="black", linewidth=0.6)
    b_phi = ax_bar.bar(x_pos + w / 2, conteo_phi, w, label="Sitios Phishing (Clase 0)", color="#e74c3c", edgecolor="black", linewidth=0.6)

    for bars in (b_leg, b_phi):
        for bar in bars:
            h = bar.get_height()
            ax_bar.annotate(
                f"{int(h):,}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(["ALLOW\n(Permitir)", "BLOCK\n(Bloquear)", "SANDBOX\n(Aislar)"], fontweight="bold")
    ax_bar.set_ylabel("Cantidad de URLs (Test Set: 47.074)")
    ax_bar.set_title(
        f"Decisiones del Agente en Test Set Real\n(Seguras: {decisiones_seguras_test:.2f}% | Brechas: {brechas_test} | Bloqueos Injustos: {bloqueos_injustos_test})",
        fontweight="bold",
        pad=12,
    )
    ax_bar.set_ylim(0, max(max(conteo_leg), max(conteo_phi)) * 1.15)
    ax_bar.legend(loc="upper right")
    ax_bar.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    pol_path = os.path.join(RESULTADOS_DIR, "16_politica_y_evaluacion_qlearning.png")
    plt.savefig(pol_path, dpi=300)
    plt.savefig(os.path.join(DOCS_FIGS_DIR, "16_politica_y_evaluacion_qlearning.png"), dpi=300)
    plt.close()
    print(f"[OK] Grafica de politica y evaluacion RL guardada en: {pol_path}")

    # 4. Serializar la Politica Aprendida (Tabla Q)
    q_table_path = os.path.join(GUARDADOS_DIR, "q_table_phishing.pkl")
    joblib.dump(Q, q_table_path)
    print(f"[OK] Politica optima (Tabla Q 5x2x2x3) serializada en: {q_table_path}")

    # 5. Guardar Metricas Finales y Parametros de Integracion
    metricas_rl = {
        "algoritmo": "Q-Learning sobre Deep Learning (MLP + K-Means)",
        "arquitectura_base_dl": "modelo_mlp_phishing.keras (50 caracteristicas)",
        "espacio_estados": "5 niveles riesgo MLP x 2 clusters K-Means x 2 niveles anomalia = 20 estados",
        "episodios_totales": episodios,
        "alpha_aprendizaje": alpha,
        "gamma_descuento": gamma,
        "epsilon_final": float(epsilon),
        "umbral_dist_anomalia_p90": float(umbral_anomalia),
        "cluster_phishing_id": int(cluster_phishing_id),
        "recompensa_media_inicial": float(np.mean(historial_recompensas[:500])),
        "recompensa_media_final": float(np.mean(historial_recompensas[-500:])),
        "evaluacion_test_set": {
            "n_muestras": int(len(y_test)),
            "decisiones_seguras_porcentaje": float(decisiones_seguras_test),
            "brechas_phishing_permitido": brechas_test,
            "bloqueos_legitimos_injustos": bloqueos_injustos_test,
            "enviadas_a_sandbox": sandbox_test,
            "recompensa_media_url": float(np.mean(recompensas_test)),
            "distribucion_acciones": {
                "ALLOW": int(np.sum(acciones_test == 0)),
                "BLOCK": int(np.sum(acciones_test == 1)),
                "SANDBOX": sandbox_test,
            },
        },
        "politica_resumen": politica_resumen,
    }

    json_path = os.path.join(RESULTADOS_DIR, "metricas_qlearning.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metricas_rl, f, indent=4, ensure_ascii=False)
    print(f"[OK] Metricas guardadas en: {json_path}")

    return Q, metricas_rl


if __name__ == "__main__":
    entrenar_agente_qlearning()
