"""¿El segmento de negocio (personal/plus/preferencial) ya es la mejor
forma de dividir a los clientes, o hay una estructura distinta escondida
en los datos? Este archivo responde esa pregunta con evidencia, en vez de
asumir que el segmento actual es suficiente.

Ojo con un error fácil de cometer acá: un segmento bancario casi siempre
es, por diseño del banco, una función del nivel de riqueza del cliente
(cuánto gana, cuánto tiene). Si agrupáramos clientes (K-means) usando esas
mismas variables de riqueza, muy probablemente solo "redescubriríamos" el
segmento que ya tenemos -- no aportaría nada nuevo, sería dar vueltas en
círculo. Por eso este análisis se divide en dos partes con propósitos
distintos:

1. Comprobar, con una prueba de hipótesis, qué tanto el segmento actual
   ya es una función de la riqueza (para entender qué tan "obvio" es).
2. Buscar agrupaciones (clusters) usando SOLO variables de comportamiento
   financiero (no el nivel de riqueza) -- para ver si hay una estructura
   distinta y útil que el segmento actual no está capturando.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from crean_invest.config import RANDOM_SEED

# Variables de comportamiento financiero -- deliberadamente SIN el nivel
# bruto de riqueza (ingresos, patrimonio, activos, pasivos), que es lo que
# ya define al segmento de negocio. Estas describen CÓMO se comporta el
# cliente con su plata, no CUÁNTA plata tiene.
BEHAVIOR_COLS = [
    "ratio_ingreso_egreso",
    "ratio_pasivo_activo",
    "tendencia_bolsillos",
    "saldo_cv_bolsillos",
    "n_obs_bolsillos",
    "tenure_dias_bolsillos",
    "recencia_dias_bolsillos",
    "tendencia_aho_cte",
    "saldo_cv_aho_cte",
    "n_obs_aho_cte",
    "tenure_dias_aho_cte",
    "recencia_dias_aho_cte",
]

WEALTH_COLS = ["total_patrimonio", "ingresos_mensuales"]


def kruskal_segmento_explica_riqueza(table: pd.DataFrame, wealth_cols: list[str] = WEALTH_COLS) -> pd.DataFrame:
    """Prueba de Kruskal-Wallis: ¿la riqueza (patrimonio, ingresos)
    realmente es distinta entre los 3 segmentos, o podría ser casualidad?

    Se usa Kruskal-Wallis (no un ANOVA clásico) porque estas variables
    tienen cola muy pesada -- unos pocos clientes con muchísima plata --
    y el ANOVA clásico asume que los datos se parecen a una campana
    normal, algo que ya sabemos que no pasa acá (ver docs/EDA.md). Un
    p-valor muy chico (< 0.05) dice: "no es casualidad, los segmentos sí
    tienen niveles de riqueza distintos de verdad"."""
    rows = []
    for col in wealth_cols:
        groups = [g[col].dropna().to_numpy() for _, g in table.groupby("desc_segmento")]
        stat, pvalue = stats.kruskal(*groups)
        rows.append({"variable": col, "estadistico_H": round(float(stat), 2), "p_valor": pvalue})
    return pd.DataFrame(rows)


def select_k_via_silhouette(
    X_scaled: np.ndarray, k_range: range = range(2, 11), sample_size: int = 10_000, random_state: int = RANDOM_SEED
) -> pd.DataFrame:
    """Prueba distintas cantidades de grupos (k) y mide, para cada una,
    qué tan bien separados quedan los grupos (silhouette score: cerca de
    1 = grupos muy compactos y bien separados; cerca de 0 = grupos que se
    mezclan entre sí). El mejor k es el que da el silhouette más alto.

    Calcular el silhouette exacto sobre las 676,911 filas sería carísimo
    (compara cada punto contra todos los demás), así que se calcula sobre
    una muestra al azar de `sample_size` clientes -- una práctica estándar
    y aceptada para este tipo de análisis a gran escala, no un atajo que
    invalide el resultado."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels, sample_size=sample_size, random_state=random_state)
        rows.append({"k": k, "silhouette": round(float(score), 4), "inertia": round(float(km.inertia_), 1)})
    return pd.DataFrame(rows)


def cluster_by_behavior(
    table: pd.DataFrame, k: int, behavior_cols: list[str] = BEHAVIOR_COLS, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """Agrupa a los clientes en `k` grupos según su comportamiento
    financiero (no según su riqueza). Antes de agrupar, cada variable se
    deja en la misma escala (`StandardScaler`) -- si no, una variable en
    pesos (que llega a millones) opacaría por completo a una variable en
    días o en veces (que va de 0 a 100), aunque las dos importen igual."""
    X = table[behavior_cols].fillna(0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X_scaled)
    out = table.copy()
    out["cluster_comportamiento"] = labels
    return out, km, scaler


def contingency_cluster_vs_segmento(table_with_cluster: pd.DataFrame) -> pd.DataFrame:
    """Cruza los clusters de comportamiento contra el segmento de negocio.
    Si cada cluster cae casi entero dentro de un solo segmento, el cluster
    no aporta nada nuevo (es casi lo mismo que el segmento). Si los
    clusters mezclan clientes de varios segmentos, sí hay una estructura
    de comportamiento que el segmento actual no estaba capturando."""
    return pd.crosstab(
        table_with_cluster["cluster_comportamiento"],
        table_with_cluster["desc_segmento"],
        normalize="index",
    ).round(3)


def compare_signal_segmento_vs_cluster(
    table_with_cluster: pd.DataFrame, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """¿Quién predice mejor la adopción real: el segmento solo, el cluster
    de comportamiento solo, o los dos juntos? Se entrena una regresión
    logística chiquita con cada combinación (solo con esas variables de
    categoría, nada más) y se compara el AUC en validación cruzada de 5
    grupos -- la misma métrica y la misma lógica que se usa en todo el
    proyecto para comparar modelos, aplicada aquí a la pregunta de
    segmentación.

    Devuelve dos cosas: la tabla resumen (promedio ± desviación por
    combinación) y un diccionario con el AUC de cada uno de los 5
    pliegues por combinación -- ese detalle por pliegue es lo que
    necesita `significancia_combinar_cluster` para poder comparar
    dos combinaciones con una prueba pareada, no solo mirando si un
    promedio se ve más alto que otro."""
    y = table_with_cluster["adopto"].astype(int)
    combos = {
        "solo_segmento_de_negocio": ["desc_segmento"],
        "solo_cluster_de_comportamiento": ["cluster_comportamiento"],
        "segmento_y_cluster_juntos": ["desc_segmento", "cluster_comportamiento"],
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows = []
    fold_aucs_por_combo: dict[str, list[float]] = {}
    for name, cols in combos.items():
        X = pd.get_dummies(table_with_cluster[cols].astype(str), drop_first=True)
        aucs = []
        for train_idx, test_idx in skf.split(X, y):
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
            clf.fit(X.iloc[train_idx], y.iloc[train_idx])
            proba = clf.predict_proba(X.iloc[test_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[test_idx], proba))
        fold_aucs_por_combo[name] = aucs
        rows.append(
            {
                "variables_usadas": name,
                "auc_promedio_cv": round(float(np.mean(aucs)), 4),
                "auc_desviacion_cv": round(float(np.std(aucs)), 4),
            }
        )
    return pd.DataFrame(rows), fold_aucs_por_combo


def significancia_combinar_cluster(fold_aucs_por_combo: dict[str, list[float]]) -> pd.DataFrame:
    """¿La mejora de "segmento y cluster juntos" sobre "solo segmento de
    negocio" es real, o son dos promedios que se ven distintos por puro
    azar entre pliegues? Misma lógica que ya se usa para decidir si
    conviene un modelo separado por segmento (`logic.segment_models`):
    una prueba t pareada (`scipy.stats.ttest_rel`) sobre el AUC de cada
    uno de los 5 pliegues, comparando pliegue por pliegue en vez de
    promedio contra promedio."""
    base = np.array(fold_aucs_por_combo["solo_segmento_de_negocio"])
    combinado = np.array(fold_aucs_por_combo["segmento_y_cluster_juntos"])
    stat, pvalue = stats.ttest_rel(combinado, base)
    diferencia = float(np.mean(combinado - base))
    conclusion = (
        "combinar cluster y segmento gana (significativo)"
        if pvalue < 0.05 and diferencia > 0
        else "sin diferencia significativa"
    )
    return pd.DataFrame(
        [
            {
                "comparacion": "segmento_y_cluster_juntos vs. solo_segmento_de_negocio",
                "diferencia_auc": round(diferencia, 4),
                "estadistico_t": round(float(stat), 3),
                "p_valor": pvalue,
                "conclusion": conclusion,
            }
        ]
    )


def run_segmentation_analysis(table: pd.DataFrame, k: int | None = None) -> dict:
    """Corre todo el análisis de segmentación de punta a punta y devuelve
    un diccionario con cada pieza -- pensado para que `scripts/run_pipeline.py`
    solo tenga que llamar esta función una vez."""
    kruskal = kruskal_segmento_explica_riqueza(table)

    X = table[BEHAVIOR_COLS].fillna(0.0)
    X_scaled = StandardScaler().fit_transform(X)
    silhouette_table = select_k_via_silhouette(X_scaled)

    best_k = k if k is not None else int(silhouette_table.loc[silhouette_table["silhouette"].idxmax(), "k"])
    table_with_cluster, kmeans_model, scaler = cluster_by_behavior(table, best_k)

    contingency = contingency_cluster_vs_segmento(table_with_cluster)
    signal_comparison, fold_aucs_por_combo = compare_signal_segmento_vs_cluster(table_with_cluster)
    signal_significance = significancia_combinar_cluster(fold_aucs_por_combo)

    return {
        "kruskal_riqueza_por_segmento": kruskal,
        "silhouette_por_k": silhouette_table,
        "k_elegido": best_k,
        "table_with_cluster": table_with_cluster,
        "contingencia_cluster_vs_segmento": contingency,
        "comparacion_senal_segmento_vs_cluster": signal_comparison,
        "significancia_combinar_cluster": signal_significance,
        "kmeans_model": kmeans_model,
        "scaler": scaler,
    }
