"""Aquí se entrena el segundo modelo: no "adopta o no adopta", sino "si
adopta, ¿cuánta plata invierte?". Este modelo solo se entrena con los
clientes que de verdad adoptaron -- a los que no adoptan no tiene sentido
preguntarles cuánto invirtieron, porque la respuesta sería siempre cero.
Y el monto que se usa para entrenar es el real (lo que esos clientes
efectivamente terminaron invirtiendo), no un número inventado.

Igual que con el modelo de "adopta o no adopta" (`train_propensity.py`),
acá tampoco nos quedamos con un solo modelo sin comparar: se prueban 4
candidatos con validación cruzada de 5 pliegues (KFold, sin estratificar
por clase porque esto ya es una regresión, no una clasificación) y se
elige el que tenga menor error, no el que "suene mejor" en teoría.

Nota importante de lo que pasó al construir el primer modelo de esta
familia (GLM Gamma): la primera vez que se corrió, el resultado estaba
muy mal (sobreestimaba el total en 567%). Se encontró la causa (un
problema técnico al construir las variables de categoría) y se corrigió
-- la explicación completa está en docs/MODELING.md, sección 5.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import KFold

from crean_invest.config import RANDOM_SEED
from crean_invest.logic.target import select_model_features
from crean_invest.logic.train_propensity import build_preprocessor


class VolumeModel:
    """El resto del proyecto (`logic.score`) necesita poder pedirle una
    predicción a "el modelo de monto ganador" sin que le importe si por
    dentro es un GLM de `statsmodels` o un modelo de scikit-learn -- cada
    uno espera los datos de entrada preparados de forma un poco distinta
    (el GLM necesita una columna de constante agregada a mano; los de
    scikit-learn no). Esta clase absorbe esa diferencia: por fuera,
    siempre se usa igual (`modelo.predict(X_crudo)`)."""

    def __init__(self, kind: str, model, preprocessor):
        self.kind = kind  # "glm" (statsmodels) o "sklearn"
        self.model = model
        self.preprocessor = preprocessor

    def predict(self, X_raw: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(X_raw)
        if hasattr(X, "toarray"):
            X = X.toarray()
        if self.kind == "glm":
            X = sm.add_constant(X, has_constant="add")
        pred = self.model.predict(X)
        # El GLM Gamma nunca predice negativo (su fórmula usa exp(), que
        # siempre da positivo) -- pero un LightGBM/Random Forest/regresión
        # cuantílica sí puede, sobre todo al extrapolar con un cliente muy
        # distinto a los que vio en el entrenamiento. Un monto invertido
        # nunca puede ser negativo en la realidad, así que se pone un piso.
        return np.clip(pred, 1.0, None)


def _fit_glm(X_train: np.ndarray, y_train: np.ndarray):
    X = sm.add_constant(X_train)
    model = sm.GLM(y_train, X, family=sm.families.Gamma(link=sm.families.links.Log()))
    return model.fit(maxiter=200)


def _predict_glm(result, X_test: np.ndarray) -> np.ndarray:
    X = sm.add_constant(X_test, has_constant="add")
    return result.predict(X)


def build_candidate_regressors(random_state: int = RANDOM_SEED) -> dict:
    """El banco de 4 candidatos para "cuánto invierte":

    - **GLM Gamma (el que se usaba antes)**: fórmula estadística hecha a
      la medida para dinero (siempre positivo, cola derecha pesada).
      Coeficientes interpretables directamente en escala monetaria.
    - **LightGBM Regressor**: la misma familia de árboles con boosting
      que ganó del lado de "adopta o no adopta" -- captura relaciones no
      lineales sin asumir una forma de distribución de antemano.
    - **Random Forest Regressor**: muchos árboles combinados, robusto a
      valores atípicos (que acá sobran -- unos pocos clientes invierten
      muchísimo más que el resto).
    - **Regresión cuantílica (mediana)**: en vez de predecir el promedio
      (que en distribuciones con cola pesada un solo cliente millonario
      puede distorsionar), predice la mediana -- el valor "de la mitad",
      menos sensible a esos pocos casos extremos. En la primera versión
      del proyecto se había descartado esta opción sin compararla contra
      las demás; ahora sí se compara con evidencia.
    """
    return {
        "GLM Gamma (actual)": ("glm", None),
        "LightGBM Regressor": (
            "sklearn",
            lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=random_state, verbose=-1
            ),
        ),
        "Random Forest Regressor": (
            "sklearn",
            RandomForestRegressor(n_estimators=200, max_depth=10, random_state=random_state, n_jobs=-1),
        ),
        "Regresión cuantílica (mediana)": (
            "sklearn",
            QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs"),
        ),
    }


def run_volume_bakeoff(
    table: pd.DataFrame, n_splits: int = 5, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, str, dict]:
    """Entrena los 4 candidatos con validación cruzada de 5 pliegues sobre
    los adoptantes reales, y los compara. Devuelve (tabla_resumen,
    detalle_por_pliegue, nombre_del_ganador, predicciones_fuera_de_muestra).

    El cuarto elemento (`predicciones_fuera_de_muestra`) guarda, para cada
    modelo, el monto real y el monto predicho de cada cliente cuando le
    tocó estar en el grupo de prueba de su pliegue -- esto sirve después
    para medir qué tan disperso queda el monto alrededor de lo que
    predijo el modelo ganador (se usa en `logic.sizing` para la
    simulación del rango de incertidumbre), sin importar si el ganador
    terminó siendo el GLM Gamma o alguno de los otros tres candidatos.

    Regla de decisión: gana el que tenga el **sesgo agregado más cercano a
    cero** (no el MAE más bajo). Esto no es antojo: el uso final de este
    modelo (`logic.sizing`) sirve para SUMAR el monto esperado de ~640 mil
    clientes y obtener el tamaño total del negocio -- lo que importa ahí
    es que esa suma quede cerca de la realidad, no que cada predicción
    individual sea exacta. Se comprobó en la práctica que estas dos cosas
    pueden ir en direcciones opuestas: la regresión cuantílica (mediana)
    suele ganar en MAE porque es robusta a los pocos clientes que invierten
    montos enormes, pero por eso mismo subestima sistemáticamente el
    TOTAL (la mediana de una distribución con cola pesada queda por debajo
    del promedio, y es el promedio el que hay que sumar bien). El MAE se
    sigue reportando como diagnóstico -- solo que no es el criterio que
    decide el ganador.
    """
    adopters = table[table["adopto"]].copy()
    X_raw, numeric_cols, categorical_cols = select_model_features(adopters)
    y = adopters["monto_adoptado"].to_numpy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    candidates = build_candidate_regressors(random_state)

    summary_rows = []
    fold_rows = []
    oof_true: dict[str, list[np.ndarray]] = {name: [] for name in candidates}
    oof_pred: dict[str, list[np.ndarray]] = {name: [] for name in candidates}
    for name, (kind, estimator) in candidates.items():
        maes, rmses, biases = [], [], []
        for fold_i, (train_idx, test_idx) in enumerate(kf.split(X_raw)):
            preprocessor = build_preprocessor(
                numeric_cols, categorical_cols, drop_first=True, log_transform_numeric=True
            )
            X_train = preprocessor.fit_transform(X_raw.iloc[train_idx])
            X_test = preprocessor.transform(X_raw.iloc[test_idx])
            if hasattr(X_train, "toarray"):
                X_train = X_train.toarray()
            if hasattr(X_test, "toarray"):
                X_test = X_test.toarray()
            y_train, y_test = y[train_idx], y[test_idx]

            if kind == "glm":
                result = _fit_glm(X_train, y_train)
                pred = _predict_glm(result, X_test)
            else:
                est = clone(estimator)
                est.fit(X_train, y_train)
                pred = est.predict(X_test)

            mae = float(np.mean(np.abs(pred - y_test)))
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            bias = float((pred.sum() - y_test.sum()) / y_test.sum() * 100)
            maes.append(mae)
            rmses.append(rmse)
            biases.append(bias)
            oof_true[name].append(y_test)
            oof_pred[name].append(pred)
            fold_rows.append(
                {"modelo": name, "pliegue": fold_i, "mae": round(mae, 0), "rmse": round(rmse, 0), "sesgo_pct": round(bias, 2)}
            )

        summary_rows.append(
            {
                "modelo": name,
                "mae_promedio": round(float(np.mean(maes)), 0),
                "rmse_promedio": round(float(np.mean(rmses)), 0),
                "sesgo_pct_promedio": round(float(np.mean(biases)), 2),
                "sesgo_abs_promedio": round(float(np.mean(np.abs(biases))), 2),
            }
        )

    comparison = pd.DataFrame(summary_rows).sort_values("sesgo_abs_promedio").reset_index(drop=True)
    fold_details = pd.DataFrame(fold_rows)
    winner = comparison.iloc[0]["modelo"]
    oof_predictions = {
        name: (np.concatenate(oof_true[name]), np.concatenate(oof_pred[name])) for name in candidates
    }
    return comparison, fold_details, winner, oof_predictions


def estimate_dispersion(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula qué tan disperso queda el monto real alrededor de lo que
    predijo el modelo -- sin importar de qué modelo vengan esas
    predicciones (GLM, LightGBM, Random Forest o cuantílica).

    La fórmula es la misma idea que usa un GLM Gamma por dentro (donde a
    esto se le llama el parámetro de dispersión, phi): si la varianza del
    monto real crece proporcional al cuadrado de lo que predijo el
    modelo, `phi = promedio((real - predicho)² / predicho²)`. Antes esto
    solo se podía sacar si el modelo ganador ERA un GLM (con su atributo
    `.scale`); ahora se calcula igual de la misma manera para cualquier
    modelo, comparando sus propias predicciones "fuera de muestra" (de la
    validación cruzada) contra el monto real. Esto es lo que alimenta la
    simulación del rango de incertidumbre en `logic.sizing`.

    Se usa la MEDIANA de esos cocientes, no el promedio -- esto no es
    antojo, se encontró el problema en la práctica: un LightGBM (a
    diferencia del GLM) a veces predice un monto casi cero para algún
    cliente que en la vida real invirtió millones. Ese único caso, con un
    denominador minúsculo, puede multiplicar el resultado por billones y
    arruinar la simulación completa (la primera corrida con esta cuenta
    dio una dispersión de 94 billones y un rango simulado que colapsó
    todo a cero). La mediana ignora esos pocos casos extremos y refleja
    la dispersión típica de verdad."""
    pred_safe = np.clip(y_pred, 1.0, None)  # evita dividir por cero o por un número negativo
    ratios = ((y_true - pred_safe) ** 2) / (pred_safe ** 2)
    return float(np.median(ratios))


def fit_final_volume_model(table: pd.DataFrame, model_name: str, random_state: int = RANDOM_SEED) -> VolumeModel:
    """Ya elegido el ganador del banco de modelos, lo entrena una vez más
    con TODOS los adoptantes disponibles (no solo 4/5 partes como en cada
    pliegue de la validación cruzada), listo para usarse en el scoring
    real (`logic.score`)."""
    adopters = table[table["adopto"]].copy()
    X_raw, numeric_cols, categorical_cols = select_model_features(adopters)
    y = adopters["monto_adoptado"].to_numpy()
    kind, estimator = build_candidate_regressors(random_state)[model_name]

    preprocessor = build_preprocessor(numeric_cols, categorical_cols, drop_first=True, log_transform_numeric=True)
    X = preprocessor.fit_transform(X_raw)
    if hasattr(X, "toarray"):
        X = X.toarray()

    if kind == "glm":
        model = _fit_glm(X, y)
    else:
        model = clone(estimator)
        model.fit(X, y)

    return VolumeModel(kind, model, preprocessor)
