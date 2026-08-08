"""Aquí se entrena el modelo que predice "¿este cliente va a empezar a
invertir o no?". A diferencia de la primera versión de este proyecto
(que solo comparaba 2 modelos), acá se prueban **6 candidatos distintos**
antes de elegir uno -- no tiene sentido casarse con un solo modelo sin
comprobar contra alternativas, sobre todo cuando probar las alternativas
no cuesta mucho más trabajo.

También se cambió la forma de evaluar: en vez de partir los datos una
sola vez en "entrenamiento" y "prueba", se usa **validación cruzada de 5
pliegues** (5-fold cross-validation): se parten los datos en 5 partes
iguales, se entrena 5 veces (cada vez dejando una parte distinta afuera
para probar), y se reporta el promedio y qué tanto varía entre esas 5
corridas. Esto es más confiable que un solo número: un modelo que le va
bien en las 5 pruebas es más de fiar que uno que solo se vio bien una
vez por casualidad.

Al final, el modelo ganador se "calibra": se ajustan sus probabilidades
para que sean confiables de verdad (que un 20% signifique 20 de cada 100,
no solo un número que ordena bien pero no significa nada en concreto).
Esto es necesario porque más adelante, en `logic.sizing`, esa probabilidad
se multiplica por un monto de dinero -- si la probabilidad estuviera mal
calibrada, esa cuenta también saldría mal.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from crean_invest.config import CALIBRATION_METHOD, RANDOM_SEED
from crean_invest.logic.target import select_model_features
from crean_invest.utils.metrics import classification_report_summary


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    # Comprime números muy grandes sin romper los negativos ni el cero
    # (por ejemplo, 10 millones se vuelve un número mucho más chico, pero
    # se mantiene el orden: más plata sigue siendo más plata). Se explica
    # más abajo, en build_preprocessor, por qué hace falta esto.
    return np.sign(x) * np.log1p(np.abs(x))


def densify_matrix(X):
    # Naive Bayes necesita una matriz "normal" (densa), no la versión
    # comprimida que produce el codificador de categorías por defecto.
    # Esto no le cuesta nada a los demás modelos, así que se aplica igual
    # para todos y se mantiene un solo pipeline consistente.
    return X.toarray() if hasattr(X, "toarray") else X


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    drop_first: bool = False,
    log_transform_numeric: bool = False,
) -> ColumnTransformer:
    """Prepara las variables para que un modelo las pueda usar: las
    numéricas se dejan en una escala comparable, y las de categoría
    (segmento, edad, etc.) se convierten a un formato de 0 y 1 que el
    modelo entiende.

    `drop_first`: normalmente se deja en `False` para los modelos de este
    archivo, porque no les afecta tener una columna de categoría "de más".
    Pero para el modelo de monto (`train_volume.py`, que usa
    `statsmodels`), hay que ponerlo en `True` -- si no, el cálculo se
    vuelve inestable (es un problema técnico clásico llamado "trampa de
    la variable dummy": tener todas las categorías completas más una
    constante es información repetida, y eso confunde al cálculo).

    `log_transform_numeric`: comprime los valores de dinero antes de
    escalarlos. También es necesario para el modelo de monto: el dinero
    que invierten los clientes tiene valores muy dispersos (unos pocos
    invierten muchísimo más que la mayoría), y sin comprimir esa escala
    primero, el modelo de monto daba predicciones disparatadas -- de
    hecho, la primera vez que se corrió sin este ajuste, el resultado
    salió sobreestimado en un 600%.
    """
    num_steps = []
    if log_transform_numeric:
        num_steps.append(
            ("log1p", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one"))
        )
    num_steps.append(("scale", StandardScaler()))

    drop = "first" if drop_first else None
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop=drop), categorical_cols),
        ]
    )


def build_candidate_models(random_state: int = RANDOM_SEED) -> dict:
    """El banco de 6 modelos candidatos para "¿adopta o no adopta?", cada
    uno con su razón de estar en la lista:

    - **Regresión logística L2**: la fórmula simple y explicable de
      siempre -- da un coeficiente por variable, fácil de leer para
      negocio. Es el piso de comparación.
    - **Árbol de decisión**: reglas de "si esto, entonces aquello" que se
      pueden dibujar y leer directo, sin necesidad de entender estadística.
    - **Random Forest**: muchos árboles de decisión combinados (votando
      entre sí) -- más robusto que un árbol solo, y captura relaciones no
      lineales entre variables sin que haya que especificarlas a mano.
    - **Naive Bayes Gaussiano**: un modelo probabilístico barato, incluido
      a propósito como referencia de piso. Asume que las variables son
      independientes entre sí dado el resultado -- algo que ya sabemos
      que NO se cumple acá (ingreso, patrimonio y liquidez están
      correlacionados). Se espera que rinda peor, y que rinda peor
      confirma justamente por qué hacía falta un modelo más sofisticado.
    - **LightGBM**: el modelo ganador de la primera versión del proyecto
      -- muchos árboles entrenados uno detrás de otro, cada uno corrigiendo
      los errores del anterior (boosting).
    - **HistGradientBoosting**: otra implementación de boosting (la que
      trae scikit-learn de fábrica, por histogramas) -- una segunda
      mirada a la misma familia de LightGBM, para no depender de una sola
      librería.

    **Deliberadamente NO se incluyen** K-Nearest Neighbors ni Support
    Vector Machines: ninguno de los dos escala bien a 676,911 filas sin
    aproximaciones -- KNN necesita comparar cada predicción contra toda la
    base, y SVM con un núcleo no lineal entrena peor que O(n²). Es una
    decisión de alcance declarada, no un descuido.
    """
    return {
        "Regresión logística L2": LogisticRegression(
            penalty="l2", C=1.0, class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "Árbol de decisión": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Naive Bayes Gaussiano": GaussianNB(),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, class_weight="balanced", random_state=random_state
        ),
    }


def run_model_bakeoff(
    table: pd.DataFrame, n_splits: int = 5, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Entrena los 6 modelos candidatos con validación cruzada de 5
    pliegues y los compara. Devuelve (tabla_resumen, detalle_por_pliegue,
    nombre_del_ganador).

    Regla de decisión (la misma idea que ya usaba el proyecto, ahora
    aplicada a 6 modelos en vez de 2): gana el que tenga el AUC promedio
    más alto. Si el ganador es más complejo que la regresión logística,
    solo se prefiere sobre ella si la mejora es de al menos 0.02 puntos
    de AUC -- si la mejora es más chica que eso, no vale la pena perder
    la interpretabilidad del modelo simple por una diferencia marginal.
    """
    X, numeric_cols, categorical_cols = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = build_candidate_models(random_state)

    summary_rows = []
    fold_rows = []
    for name, estimator in models.items():
        aucs, kss, aps = [], [], []
        for fold_i, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            preprocessor = build_preprocessor(numeric_cols, categorical_cols)
            pipe = Pipeline(
                [
                    ("prep", preprocessor),
                    ("densify", FunctionTransformer(densify_matrix)),
                    ("clf", clone(estimator)),
                ]
            )
            pipe.fit(X.iloc[train_idx], y[train_idx])
            proba = pipe.predict_proba(X.iloc[test_idx])[:, 1]
            metrics = classification_report_summary(y[test_idx], proba)
            aucs.append(metrics["auc"])
            kss.append(metrics["ks"])
            aps.append(metrics["average_precision"])
            fold_rows.append({"modelo": name, "pliegue": fold_i, **metrics})

        summary_rows.append(
            {
                "modelo": name,
                "auc_promedio": round(float(np.mean(aucs)), 4),
                "auc_desviacion": round(float(np.std(aucs)), 4),
                "ks_promedio": round(float(np.mean(kss)), 4),
                "precision_promedio": round(float(np.mean(aps)), 4),
            }
        )

    comparison = pd.DataFrame(summary_rows).sort_values("auc_promedio", ascending=False).reset_index(drop=True)
    fold_details = pd.DataFrame(fold_rows)

    baseline_auc = comparison.loc[comparison["modelo"] == "Regresión logística L2", "auc_promedio"].item()
    top = comparison.iloc[0]
    if top["modelo"] != "Regresión logística L2" and (top["auc_promedio"] - baseline_auc) < 0.02:
        winner = "Regresión logística L2"
    else:
        winner = top["modelo"]

    return comparison, fold_details, winner


def fit_final_pipeline(table: pd.DataFrame, model_name: str, random_state: int = RANDOM_SEED) -> Pipeline:
    """Ya elegido el ganador del banco de modelos, lo vuelve a entrenar
    una vez más, esta vez con TODOS los datos disponibles (no solo 4/5
    partes como en cada pliegue de la validación cruzada) -- para
    aprovechar toda la información posible en el modelo que de verdad se
    va a usar."""
    X, numeric_cols, categorical_cols = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    estimator = build_candidate_models(random_state)[model_name]
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("densify", FunctionTransformer(densify_matrix)),
            ("clf", estimator),
        ]
    )
    pipe.fit(X, y)
    return pipe


def calibrate(pipe: Pipeline, X_calib: pd.DataFrame, y_calib: np.ndarray) -> CalibratedClassifierCV:
    """Ajusta las probabilidades del modelo ganador para que sean
    confiables (ver la explicación al inicio del archivo)."""
    calibrated = CalibratedClassifierCV(pipe, method=CALIBRATION_METHOD, cv=5)
    calibrated.fit(X_calib, y_calib)
    return calibrated


def _neutral_estimator(estimator):
    """Copia el modelo pero le apaga el ajuste automático de clases
    (`class_weight='balanced'`) cuando ya se va a balancear la clase por
    otro camino (SMOTE o submuestreo) -- aplicar los dos ajustes a la vez
    sería corregir el desbalance dos veces, y eso distorsiona las
    probabilidades en vez de mejorarlas."""
    est = clone(estimator)
    if "class_weight" in est.get_params():
        est.set_params(class_weight=None)
    return est


def compare_balance_strategies(
    table: pd.DataFrame, model_name: str, n_splits: int = 5, random_state: int = RANDOM_SEED
) -> pd.DataFrame:
    """Compara, con el modelo ya ganador del banco de arriba, tres formas
    de lidiar con que solo el ~5.5% de los clientes adopta:

    - **`class_weight='balanced'` (la que se usa hoy)**: no toca los
      datos, solo le dice al modelo "presta más atención a los pocos
      casos que sí adoptan al calcular su error".
    - **SMOTE**: genera clientes "sintéticos" de la clase minoritaria,
      interpolando entre clientes reales parecidos que sí adoptaron.
    - **Submuestreo aleatorio**: en vez de inventar datos, borra al azar
      clientes de la clase mayoritaria (los que no adoptan) hasta
      emparejar las cantidades.

    El balanceo (SMOTE o submuestreo) se hace **solo con los datos de
    entrenamiento de cada pliegue**, nunca con los de prueba -- para eso
    se usa el `Pipeline` de la librería `imbalanced-learn`, que aplica el
    balanceo únicamente durante el entrenamiento y nunca durante la
    predicción. Si el balanceo tocara también los datos de prueba, el
    resultado se vería mejor de lo que realmente es (fuga de información).
    """
    X, numeric_cols, categorical_cols = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    base_estimator = build_candidate_models(random_state)[model_name]

    strategies = {
        "class_weight='balanced' (actual)": ("balanced", None),
        "SMOTE (sobremuestreo sintético)": ("neutral", SMOTE(random_state=random_state)),
        "Submuestreo aleatorio": ("neutral", RandomUnderSampler(random_state=random_state)),
    }

    rows = []
    for strat_name, (weight_mode, sampler) in strategies.items():
        aucs, kss = [], []
        for train_idx, test_idx in skf.split(X, y):
            estimator = clone(base_estimator) if weight_mode == "balanced" else _neutral_estimator(base_estimator)
            preprocessor = build_preprocessor(numeric_cols, categorical_cols)
            steps = [("prep", preprocessor), ("densify", FunctionTransformer(densify_matrix))]
            if sampler is not None:
                steps.append(("balance", clone(sampler)))
            steps.append(("clf", estimator))
            pipe = ImbPipeline(steps)
            pipe.fit(X.iloc[train_idx], y[train_idx])
            proba = pipe.predict_proba(X.iloc[test_idx])[:, 1]
            metrics = classification_report_summary(y[test_idx], proba)
            aucs.append(metrics["auc"])
            kss.append(metrics["ks"])
        rows.append(
            {
                "estrategia": strat_name,
                "auc_promedio": round(float(np.mean(aucs)), 4),
                "auc_desviacion": round(float(np.std(aucs)), 4),
                "ks_promedio": round(float(np.mean(kss)), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("auc_promedio", ascending=False).reset_index(drop=True)
