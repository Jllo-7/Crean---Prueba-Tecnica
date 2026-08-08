"""Este es el archivo más importante del proyecto: aquí se decide QUÉ
significa "cliente propenso a invertir" y cómo se calcula cuánta plata
tiene disponible para hacerlo. Todo lo demás (los modelos, el tablero)
depende de las definiciones que hay aquí.

Este archivo nunca abre las bases de datos directamente — solo usa la
tabla ya limpia y revisada que entregan `pipeline` y `architecture`. Así
nos aseguramos de que la lógica de negocio y la lectura de datos crudos
nunca se mezclen en el mismo lugar.

La idea clave de cómo se define "adoptó" (explicada con calma en
docs/MODELING.md y en docs/MANUAL_DEL_PROYECTO.md): un cliente cuenta
como "propenso" si, en un momento del pasado, NO tenía ningún producto de
inversión (Fiducuenta/CDT/Inversión Virtual/Invesbot), y el resultado
("sí invirtió" o "no invirtió") es lo que ese mismo cliente hizo de
verdad después. No usamos una regla inventada tipo "ya tiene algo
parecido" — usamos un hecho real que pasó en los datos, para no caer en
la trampa de predecir quién ya invierte en vez de quién va a empezar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from crean_invest.config import (
    DEFAULT_YIELD_SCENARIO,
    LIQUIDITY_BUFFER_MIN_COP,
    LIQUIDITY_BUFFER_MONTHS,
    YIELD_SCENARIOS,
)
from crean_invest.pipeline.features import build_feature_panel
from crean_invest.pipeline.panel import wide_latest_balance

_INVEST_TABLES = ["fiducuenta", "inv_virtual_cdt", "invesbot"]
_LIQUID_SALDO_COLS = [
    "saldo_aho_cte_cuenta_de_ahorro",
    "saldo_aho_cte_cuenta_de_corriente",
    "saldo_bolsillos_bolsillos",
]


def _invest_saldo_cols(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if any(c.startswith(f"saldo_{t}_") for t in _INVEST_TABLES)]


def split_investor_population(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa a los clientes en dos grupos: los que ya tienen algún
    producto de inversión, y los que no. Si no hay ningún registro para un
    cliente en esos productos, se asume que no tiene nada (no que falta
    el dato)."""
    invest_cols = _invest_saldo_cols(panel)
    aum_actual = panel[invest_cols].fillna(0.0).sum(axis=1)
    is_investor = aum_actual > 0
    non_investors = panel.loc[~is_investor].copy()
    investors = panel.loc[is_investor].copy()
    return non_investors, investors


def label_adoption(
    clean: dict[str, pd.DataFrame],
    candidate_ids: pd.Series,
    cutoff: str | pd.Timestamp,
    outcome_end: str | pd.Timestamp,
) -> pd.DataFrame:
    """Para cada cliente candidato (los que no invertían en la fecha de
    corte), revisa qué pasó después: ¿terminó invirtiendo antes de
    `outcome_end`, y con cuánta plata?

    Como estos clientes partían de cero en productos de inversión, el
    último saldo que se les ve en la ventana de tiempo que estamos
    mirando ES directamente lo que invirtieron — no hace falta restarle
    nada, porque no tenían nada antes.
    """
    boundary = pd.Timestamp(outcome_end) + pd.Timedelta(days=1)
    aum_end = pd.DataFrame({"numero_id": candidate_ids}).drop_duplicates()

    for table in _INVEST_TABLES:
        wide = wide_latest_balance(clean[table], boundary, prefix=table)
        aum_end = aum_end.merge(wide, on="numero_id", how="left")

    saldo_cols = [c for c in aum_end.columns if c.startswith("saldo_")]
    aum_end["monto_adoptado"] = aum_end[saldo_cols].fillna(0.0).sum(axis=1)
    aum_end["adopto"] = aum_end["monto_adoptado"] > 0
    return aum_end[["numero_id", "adopto", "monto_adoptado"]]


def compute_whitespace_yield_gap(
    panel: pd.DataFrame, yield_scenario: str = DEFAULT_YIELD_SCENARIO
) -> pd.DataFrame:
    """Calcula, para cada cliente, cuánta plata tiene disponible para
    invertir y cuánto está perdiendo al año por no hacerlo. Las fórmulas
    exactas y por qué se eligieron están explicadas en config.py y en
    docs/MODELING.md — aquí solo se aplican."""
    df = panel.copy()
    rates = YIELD_SCENARIOS[yield_scenario]

    liquid_present = [c for c in _LIQUID_SALDO_COLS if c in df.columns]
    df["liquidez_total"] = df[liquid_present].fillna(0.0).sum(axis=1)

    egresos = df["total_egresos_mensuales"].fillna(0.0)
    df["colchon_liquidez"] = np.maximum(
        LIQUIDITY_BUFFER_MONTHS * egresos, LIQUIDITY_BUFFER_MIN_COP
    )
    # Lo que le sobra al cliente después de guardar su colchón de
    # seguridad. Nunca puede ser negativo: si no le alcanza ni para el
    # colchón, simplemente no tiene espacio disponible para invertir (0).
    df["whitespace_nuevo"] = (df["liquidez_total"] - df["colchon_liquidez"]).clip(lower=0.0)

    invest_cols = _invest_saldo_cols(df)
    df["aum_actual_inversion"] = df[invest_cols].fillna(0.0).sum(axis=1)

    df["yield_gap_anual"] = df["whitespace_nuevo"] * (
        rates.tasa_inversion_ea - rates.tasa_ahorro_ea
    )
    return df


def build_ratio_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Calcula un par de relaciones financieras simples (cuánto gana
    respecto a lo que gasta, cuánto debe respecto a lo que tiene)."""
    df = panel.copy()
    ingresos = df["ingresos_mensuales"].fillna(0.0)
    egresos = df["total_egresos_mensuales"].fillna(0.0)
    df["ratio_ingreso_egreso"] = ingresos / egresos.clip(lower=1)
    # Le ponemos un techo a esta relación para que un cliente con gastos
    # reportados casi en cero no dispare un número absurdo (por ejemplo,
    # "gana 400 veces lo que gasta") solo por un problema de datos.
    df["ratio_ingreso_egreso"] = df["ratio_ingreso_egreso"].clip(upper=50)
    df["ratio_pasivo_activo"] = df["total_pasivos"].fillna(0.0) / df["total_activos"].fillna(0.0).clip(lower=1)
    df["ratio_pasivo_activo"] = df["ratio_pasivo_activo"].clip(upper=10)
    return df


def build_training_table(
    clean: dict[str, pd.DataFrame],
    cutoff: str,
    outcome_end: str,
    yield_scenario: str = DEFAULT_YIELD_SCENARIO,
) -> pd.DataFrame:
    """Junta todos los pasos anteriores para armar la tabla con la que se
    entrena y se comprueba el modelo: arma el panel en la fecha de corte,
    se queda solo con quienes no invertían todavía, les calcula la plata
    disponible y el costo de no invertir, y por último les pega la
    "respuesta correcta" (si adoptaron de verdad y cuánto). El resultado
    es una fila por cliente elegible."""
    panel = build_feature_panel(clean, cutoff)
    non_investors, _investors = split_investor_population(panel)
    non_investors = compute_whitespace_yield_gap(non_investors, yield_scenario)
    non_investors = build_ratio_features(non_investors)

    labels = label_adoption(clean, non_investors["numero_id"], cutoff, outcome_end)
    table = non_investors.merge(labels, on="numero_id", how="left")
    table["adopto"] = table["adopto"].fillna(False)
    table["monto_adoptado"] = table["monto_adoptado"].fillna(0.0)
    return table


# Estas son las variables que sí se meten al modelo. La lista salió de
# probar cada variable por separado contra lo que realmente pasó (ver el
# checkpoint en docs/EDA.md) -- no es una lista "a ojo".
NUMERIC_MODEL_FEATURES = [
    "yield_gap_anual",
    "ratio_ingreso_egreso",
    "ratio_pasivo_activo",
    "ingresos_mensuales",
    "estimador_ingreso",
    "total_patrimonio",
    "total_activos",
    "total_pasivos",
    "total_egresos_mensuales",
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
CATEGORICAL_MODEL_FEATURES = [
    "grupo_edad",
    "desc_segmento",
    "desc_genero",
    "tipo_vivienda_informado",
    "estimador_ingreso_informado",
    "tiene_bolsillos",
    "tiene_aho_cte",
]
# Ojo: "whitespace_nuevo" y "liquidez_total" NO están en la lista de
# arriba, aunque suenan importantes. Se dejaron afuera a propósito porque
# dicen casi exactamente lo mismo que "yield_gap_anual" (es la misma plata
# disponible, solo que multiplicada por una tasa) -- meter las tres sería
# repetir la misma información tres veces. Sí se conservan como columnas
# para mostrar en el tablero (para la frase "este cliente pierde $X al
# año"), solo que no entran al cálculo del modelo.


def add_presence_flags(table: pd.DataFrame) -> pd.DataFrame:
    """Agrega una marca de sí/no que dice si el cliente tiene algún
    historial en Bolsillos y en Ahorros/Corriente. Esto es necesario
    porque, más abajo, los huecos de información se rellenan con 0 -- y
    sin esta marca, el modelo no podría distinguir entre "no tiene
    historial" y "su historial de verdad vale 0"."""
    df = table.copy()
    df["tiene_bolsillos"] = df["n_obs_bolsillos"].notna()
    df["tiene_aho_cte"] = df["n_obs_aho_cte"].notna()
    return df


def select_model_features(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Prepara las columnas que va a usar el modelo: rellena con 0 los
    huecos de comportamiento (ya con las marcas de sí/no puestas), y deja
    las variables de categoría (segmento, edad, etc.) listas para que el
    modelo las entienda."""
    df = add_presence_flags(table)
    X = df[NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES].copy()
    X[NUMERIC_MODEL_FEATURES] = X[NUMERIC_MODEL_FEATURES].fillna(0.0)
    X[CATEGORICAL_MODEL_FEATURES] = X[CATEGORICAL_MODEL_FEATURES].astype(str)
    return X, NUMERIC_MODEL_FEATURES, CATEGORICAL_MODEL_FEATURES


def validate_feature_signal(
    table: pd.DataFrame, candidate_features: list[str]
) -> pd.DataFrame:
    """Este es el chequeo honesto: para cada variable candidata, revisa
    si de verdad ayuda a distinguir quién adoptó y quién no.

    Se reportan dos números, no solo uno:
    - **AUC**: qué tan bien distingue la variable (0.5 = no sirve, como
      tirar una moneda; 1.0 = predice perfecto).
    - **p-valor de Mann-Whitney U**: la prueba de hipótesis formal detrás
      de ese AUC (de hecho, son la misma prueba -- el AUC es el
      estadístico U de Mann-Whitney, solo que expresado como porcentaje
      en vez de como p-valor). Un p-valor chico (< 0.05) dice: "la
      diferencia que se ve entre adoptantes y no-adoptantes en esta
      variable no es casualidad". Con casi 677 mil clientes, hasta una
      diferencia mínima puede salir "estadísticamente significativa" sin
      ser importante en la práctica -- por eso el AUC (qué tan GRANDE es
      la diferencia) importa más que el p-valor (si la diferencia existe
      o no) para decidir si una variable sirve de verdad.

    Esto es lo que decide si una variable se queda en el modelo o si hay
    que bajarle el protagonismo, en vez de confiar solo en la intuición
    inicial. El resultado completo está explicado en docs/EDA.md."""
    y = table["adopto"].astype(int)
    rows = []
    for feat in candidate_features:
        x = table[feat].fillna(table[feat].median())
        try:
            auc = roc_auc_score(y, x)
            _, pvalue = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided")
        except ValueError:
            auc = np.nan
            pvalue = np.nan
        rows.append(
            {
                "feature": feat,
                "auc_univariado": round(auc, 4) if auc == auc else np.nan,
                "p_valor_mannwhitney": pvalue,
                "media_adoptantes": table.loc[y == 1, feat].mean(),
                "media_no_adoptantes": table.loc[y == 0, feat].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("auc_univariado", ascending=False, na_position="last")


def feature_importance_arbol(
    table: pd.DataFrame,
    numeric_features: list[str] = NUMERIC_MODEL_FEATURES,
    categorical_features: list[str] = CATEGORICAL_MODEL_FEATURES,
    random_state: int = 42,
) -> pd.DataFrame:
    """Segunda forma de ver qué variables importan, distinta al AUC
    univariado de arriba: en vez de mirar cada variable sola, se entrena
    un Random Forest (un conjunto de árboles de decisión) con TODAS las
    variables juntas, y se mide cuánto usó cada una para separar a los
    clientes (importancia de Gini -- entre más veces y más "limpio" el
    corte que logra una variable, más importancia acumula).

    La diferencia clave con el AUC univariado: un árbol SÍ puede
    aprovechar combinaciones entre variables. Por ejemplo, una variable
    que sola no dice nada (AUC≈0.50) podría importarle al árbol si
    combinada con otra sí distingue bien -- eso es una interacción, y el
    chequeo univariado no la puede ver. Comparar los dos rankings (este y
    el de `validate_feature_signal`) muestra si las variables que
    importan son las mismas vistas desde los dos ángulos, o si hay
    sorpresas."""
    df = add_presence_flags(table)
    X_num = df[numeric_features].fillna(0.0)
    X_cat = pd.get_dummies(df[categorical_features].astype(str), drop_first=True)
    X = pd.concat([X_num, X_cat], axis=1)
    y = df["adopto"].astype(int)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X, y)

    return (
        pd.DataFrame({"feature": X.columns, "importancia_gini": rf.feature_importances_})
        .sort_values("importancia_gini", ascending=False)
        .reset_index(drop=True)
    )
