"""¿Vale la pena entrenar un modelo separado para cada segmento de
negocio (personal/plus/preferencial), o el modelo único de siempre (que
ya usa el segmento como una variable más) alcanza? Este archivo trata esa
pregunta como lo que es: una decisión de arquitectura que hay que tomar
con una prueba de hipótesis real, no comparando cuál AUC promedio se ve
más alto a simple vista.

**La prueba**: para cada segmento, se comparan los 5 AUC del modelo único
(uno por cada pliegue de la validación cruzada, calculados solo con los
clientes de ese segmento) contra los 5 AUC del modelo separado (mismos 5
pliegues) -- son 5 parejas de números comparables, porque los dos se
midieron sobre exactamente los mismos clientes de prueba. Con esas
parejas se corre una **prueba t pareada** (`scipy.stats.ttest_rel`): la
pregunta que responde es "¿la diferencia entre estos dos, pliegue por
pliegue, es consistente, o podría deberse al azar de cómo se repartieron
los datos en cada pliegue?". Solo si el p-valor da menor a 0.05 se
considera que un enfoque le gana al otro *de verdad* -- si no, la
conclusión es "sin diferencia significativa", y en ese caso se prefiere
el modelo único por ser más simple de mantener.

**Qué pasa si separar sí gana con significancia real**: se entrena y
calibra un modelo dedicado para ese segmento, y las predicciones de esos
clientes se enrutan a ese modelo en vez de al modelo único -- ver
`SegmentRouter` al final de este archivo. Esto solo aplica a los
segmentos de negocio (personal/plus/preferencial), no a los clusters de
comportamiento de `logic.segmentation` -- esos son útiles para *entender*
si el segmento actual capta toda la señal (ver `docs/MODELING.md`), pero
no son un concepto de negocio estable como para enrutar clientes reales
en producción.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from crean_invest.config import RANDOM_SEED
from crean_invest.logic.target import select_model_features
from crean_invest.logic.train_propensity import (
    build_candidate_models,
    build_preprocessor,
    calibrate,
    densify_matrix,
    fit_final_pipeline,
)

_MIN_ADOPTANTES_PARA_SEPARAR = 30  # con menos que esto, un modelo solo para ese grupo no es confiable
_ALPHA_SIGNIFICANCIA = 0.05  # el umbral estándar para decir "esto no es azar"


def compute_unified_oof_predictions(
    table: pd.DataFrame, model_name: str, n_splits: int = 5, random_state: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Entrena el modelo único UNA sola vez, con validación cruzada sobre
    toda la población, y devuelve dos arreglos del mismo largo que
    `table`: la probabilidad que le tocó a cada cliente cuando estuvo en
    el pliegue de prueba de su turno, y a qué número de pliegue (0-4)
    perteneció. Ese segundo dato es lo que permite, más abajo, comparar
    pliegue por pliegue contra el modelo separado -- sin él, solo se
    podría comparar un promedio contra otro, sin poder decir si la
    diferencia es consistente o es ruido."""
    X, numeric_cols, categorical_cols = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    estimator = build_candidate_models(random_state)[model_name]

    oof_proba = np.full(len(table), np.nan)
    fold_id = np.full(len(table), -1)
    for fold_i, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline(
            [("prep", preprocessor), ("densify", FunctionTransformer(densify_matrix)), ("clf", clone(estimator))]
        )
        pipe.fit(X.iloc[train_idx], y[train_idx])
        oof_proba[test_idx] = pipe.predict_proba(X.iloc[test_idx])[:, 1]
        fold_id[test_idx] = fold_i
    return oof_proba, fold_id


def _fold_aucs_for_group(oof_proba, fold_id, y, group_mask, n_splits) -> list[float]:
    """De las predicciones fuera de muestra del modelo único, saca el AUC
    de cada pliegue pero SOLO mirando a los clientes del grupo de interés
    -- así queda comparable, pliegue por pliegue, contra el modelo
    separado."""
    aucs = []
    for f in range(n_splits):
        mask = group_mask & (fold_id == f)
        if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
            continue
        aucs.append(float(roc_auc_score(y[mask], oof_proba[mask])))
    return aucs


def evaluate_separate_model_for_group(
    table: pd.DataFrame, model_name: str, group_col: str, group_value, n_splits: int = 5, random_state: int = RANDOM_SEED
) -> dict:
    """Entrena y evalúa el modelo usando SOLO los clientes de ese grupo --
    la alternativa de "un modelo por grupo" que se compara contra el
    modelo único. Devuelve el AUC de cada uno de los pliegues (no solo el
    promedio), necesario para la prueba pareada de más abajo."""
    subset = table[table[group_col].astype(str) == str(group_value)]
    y_full = subset["adopto"].astype(int).to_numpy()
    if y_full.sum() < _MIN_ADOPTANTES_PARA_SEPARAR:
        return {
            "auc_promedio": np.nan,
            "auc_desviacion": np.nan,
            "fold_aucs": [],
            "aviso": f"solo {int(y_full.sum())} adoptantes en este grupo -- muy pocos para entrenar aparte con confianza",
        }

    X, numeric_cols, categorical_cols = select_model_features(subset)
    y = y_full
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    estimator = build_candidate_models(random_state)[model_name]

    fold_aucs = []
    for train_idx, test_idx in skf.split(X, y):
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline(
            [("prep", preprocessor), ("densify", FunctionTransformer(densify_matrix)), ("clf", clone(estimator))]
        )
        pipe.fit(X.iloc[train_idx], y[train_idx])
        proba = pipe.predict_proba(X.iloc[test_idx])[:, 1]
        fold_aucs.append(float(roc_auc_score(y[test_idx], proba)))

    return {
        "auc_promedio": round(float(np.mean(fold_aucs)), 4),
        "auc_desviacion": round(float(np.std(fold_aucs)), 4),
        "fold_aucs": fold_aucs,
    }


def compare_unified_vs_segmented(
    table: pd.DataFrame,
    top_model_names: list[str],
    group_col: str = "desc_segmento",
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Corre la comparación completa con la prueba de hipótesis pareada.
    Devuelve tres tablas:

    - `comparison`: el AUC promedio de cada enfoque, por grupo y modelo
      (para leer rápido).
    - `significance`: la prueba t pareada en sí -- diferencia, estadístico
      t, p-valor y conclusión, por grupo y modelo.
    - `decision`: una fila por grupo, con el enfoque que gana **solo
      cuando la diferencia es estadísticamente significativa** (p < 0.05);
      si no, gana el modelo único por default, con el motivo explícito.
    """
    y = table["adopto"].astype(int).to_numpy()
    unified_oof = {name: compute_unified_oof_predictions(table, name, n_splits, random_state) for name in top_model_names}

    comparison_rows = []
    significance_rows = []
    for group_value in sorted(table[group_col].astype(str).unique()):
        group_mask = (table[group_col].astype(str) == group_value).to_numpy()

        for model_name in top_model_names:
            proba, fold_id = unified_oof[model_name]
            unified_fold_aucs = _fold_aucs_for_group(proba, fold_id, y, group_mask, n_splits)
            unified_mean = float(np.mean(unified_fold_aucs)) if unified_fold_aucs else np.nan

            separate = evaluate_separate_model_for_group(table, model_name, group_col, group_value, n_splits, random_state)
            separate_fold_aucs = separate.get("fold_aucs", [])

            comparison_rows.append(
                {
                    "grupo": group_value,
                    "modelo": model_name,
                    "enfoque": "modelo único (grupo como variable)",
                    "auc_promedio": round(unified_mean, 4) if unified_fold_aucs else np.nan,
                    "n_pliegues_validos": len(unified_fold_aucs),
                }
            )
            comparison_rows.append(
                {
                    "grupo": group_value,
                    "modelo": model_name,
                    "enfoque": "modelo separado por grupo",
                    "auc_promedio": separate["auc_promedio"],
                    "n_pliegues_validos": len(separate_fold_aucs),
                }
            )

            if len(unified_fold_aucs) == len(separate_fold_aucs) and len(unified_fold_aucs) >= 3:
                stat, pvalue = stats.ttest_rel(separate_fold_aucs, unified_fold_aucs)
                diff = float(np.mean(separate_fold_aucs) - np.mean(unified_fold_aucs))
                if pvalue < _ALPHA_SIGNIFICANCIA:
                    conclusion = "separado gana (significativo)" if diff > 0 else "único gana (significativo)"
                else:
                    conclusion = "sin diferencia significativa"
            else:
                stat, pvalue, diff = np.nan, np.nan, np.nan
                conclusion = "pliegues insuficientes para comparar"

            significance_rows.append(
                {
                    "grupo": group_value,
                    "modelo": model_name,
                    "diferencia_auc_separado_menos_unico": round(diff, 4) if diff == diff else np.nan,
                    "estadistico_t": round(float(stat), 3) if stat == stat else np.nan,
                    "p_valor": pvalue,
                    "conclusion": conclusion,
                }
            )

    comparison = pd.DataFrame(comparison_rows)
    significance = pd.DataFrame(significance_rows)

    decision_rows = []
    for group_value in significance["grupo"].unique():
        sub = significance[significance["grupo"] == group_value]
        gana_separado = sub[sub["conclusion"] == "separado gana (significativo)"]
        if not gana_separado.empty:
            best = gana_separado.loc[gana_separado["diferencia_auc_separado_menos_unico"].idxmax()]
            decision_rows.append(
                {
                    "grupo": group_value,
                    "enfoque_ganador": "modelo separado (gana con significancia estadística real)",
                    "modelo_ganador": best["modelo"],
                    "p_valor": best["p_valor"],
                }
            )
        else:
            mejor_p = sub["p_valor"].min()
            decision_rows.append(
                {
                    "grupo": group_value,
                    "enfoque_ganador": "modelo único (sin diferencia significativa, o el único gana)",
                    "modelo_ganador": top_model_names[0],
                    "p_valor": mejor_p,
                }
            )
    decision = pd.DataFrame(decision_rows)

    return comparison, significance, decision


class SegmentRouter:
    """El resultado práctico de la comparación de arriba: un modelo que
    por fuera se usa exactamente igual a cualquier otro
    (`.predict_proba(X)`), pero que por dentro manda a cada cliente al
    modelo correcto -- al modelo dedicado de su segmento si ese segmento
    demostró con significancia real que le va mejor separado, o al
    modelo único (el mismo para todos los demás) si no.

    Si ningún segmento ganó con significancia, `segment_models` queda
    vacío y este objeto se comporta exactamente igual que usar
    directamente el modelo único -- el enrutamiento nunca cambia un
    resultado que la evidencia no respalda."""

    def __init__(self, default_model, segment_models: dict[str, object], segment_col: str = "desc_segmento"):
        self.default_model = default_model
        self.segment_models = segment_models
        self.segment_col = segment_col

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba_positiva = self.default_model.predict_proba(X)[:, 1].astype(float).copy()
        segmentos = X[self.segment_col].astype(str)
        for segmento_valor, modelo in self.segment_models.items():
            mask = (segmentos == str(segmento_valor)).to_numpy()
            if mask.any():
                proba_positiva[mask] = modelo.predict_proba(X.loc[mask])[:, 1]
        return np.column_stack([1.0 - proba_positiva, proba_positiva])


def build_segment_router(
    table: pd.DataFrame,
    decision: pd.DataFrame,
    default_calibrated_model,
    random_state: int = RANDOM_SEED,
) -> tuple[SegmentRouter, list[str]]:
    """Lee la tabla `decision` de `compare_unified_vs_segmented` (con
    `group_col="desc_segmento"`) y, SOLO para los segmentos donde el
    modelo separado ganó con significancia real, entrena y calibra un
    modelo dedicado. Devuelve el router listo para usar en el scoring, y
    la lista de segmentos que terminaron enrutados (vacía si ninguno
    ganó -- lo más probable, y está bien que así sea: significa que la
    evidencia no encontró una ventaja real de complicar el despliegue)."""
    segmentos_enrutados = []
    segment_models: dict[str, object] = {}

    ganadores = decision[decision["enfoque_ganador"].str.startswith("modelo separado")]
    for _, row in ganadores.iterrows():
        segmento_valor = row["grupo"]
        modelo_nombre = row["modelo_ganador"]
        subset = table[table["desc_segmento"].astype(str) == str(segmento_valor)]

        pipe = fit_final_pipeline(subset, modelo_nombre, random_state)
        X_subset, _, _ = select_model_features(subset)
        y_subset = subset["adopto"].astype(int).to_numpy()
        calibrated = calibrate(pipe, X_subset, y_subset)

        segment_models[segmento_valor] = calibrated
        segmentos_enrutados.append(str(segmento_valor))

    router = SegmentRouter(default_calibrated_model, segment_models, segment_col="desc_segmento")
    return router, segmentos_enrutados
