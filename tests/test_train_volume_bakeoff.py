"""Pruebas del banco de modelos de monto: que el bake-off corra los 4
candidatos (incluyendo el GLM Gamma, que no es de scikit-learn) y que el
`VolumeModel` sepa predecir sin importar cuál de los dos tipos ganó."""

import numpy as np

from crean_invest.logic.train_volume import (
    build_candidate_regressors,
    estimate_dispersion,
    fit_final_volume_model,
    run_volume_bakeoff,
)
from tests._synthetic import make_synthetic_table


def test_run_volume_bakeoff_evalua_los_4_candidatos():
    table = make_synthetic_table(n=500, seed=4)
    comparison, fold_details, winner, oof_predictions = run_volume_bakeoff(table, n_splits=3)

    nombres_candidatos = set(build_candidate_regressors().keys())
    assert set(comparison["modelo"]) == nombres_candidatos
    assert set(oof_predictions.keys()) == nombres_candidatos
    assert winner in nombres_candidatos
    # el ganador se elige por sesgo agregado más cercano a cero, no por MAE
    assert comparison.iloc[0]["sesgo_abs_promedio"] == comparison["sesgo_abs_promedio"].min()

    # la dispersión estimada a partir de las predicciones fuera de muestra
    # del ganador debe ser un número positivo utilizable en la simulación
    y_true, y_pred = oof_predictions[winner]
    dispersion = estimate_dispersion(y_true, y_pred)
    assert dispersion > 0


def test_volume_model_predict_funciona_para_glm_y_para_sklearn():
    table = make_synthetic_table(n=400, seed=5)

    modelo_glm = fit_final_volume_model(table, "GLM Gamma (actual)")
    modelo_sklearn = fit_final_volume_model(table, "LightGBM Regressor")

    from crean_invest.logic.target import select_model_features

    adoptantes = table[table["adopto"]]
    X, _, _ = select_model_features(adoptantes)

    pred_glm = modelo_glm.predict(X)
    pred_sklearn = modelo_sklearn.predict(X)

    assert len(pred_glm) == len(X)
    assert len(pred_sklearn) == len(X)
    assert np.all(pred_glm > 0)  # el GLM Gamma nunca predice montos negativos


def test_estimate_dispersion_no_explota_por_un_solo_valor_casi_cero():
    # esto reproduce el bug real que se encontró en la corrida completa:
    # un modelo (LightGBM) predijo casi cero para un cliente que en
    # realidad invirtió millones -- con la fórmula anterior (promedio),
    # ese único caso disparaba la dispersión a billones y colapsaba toda
    # la simulación de logic.sizing. Con la mediana, ese caso no domina.
    y_true = np.array([1_000_000.0] * 99 + [50_000_000.0])
    y_pred = np.array([1_050_000.0] * 99 + [0.01])  # el último caso: predicción casi cero
    dispersion = estimate_dispersion(y_true, y_pred)
    assert dispersion < 1.0  # la dispersión típica de los otros 99 casos, no el caso extremo


def test_volume_model_predict_nunca_da_negativo_ni_con_datos_raros():
    # a diferencia del GLM Gamma, un LightGBM Regressor SÍ puede predecir
    # negativo al extrapolar con datos fuera de lo que vio entrenando --
    # justo lo que tumbó la corrida real la primera vez. Se prueba con
    # clientes "raros" (valores muy altos, fuera del rango normal) para
    # forzar esa extrapolación.
    table = make_synthetic_table(n=400, seed=8)
    modelo = fit_final_volume_model(table, "LightGBM Regressor")

    from crean_invest.logic.target import select_model_features

    adoptantes = table[table["adopto"]].copy()
    X, numeric_cols, _ = select_model_features(adoptantes)
    X[numeric_cols] = X[numeric_cols] * 1000  # valores muy fuera de lo normal, a propósito

    pred = modelo.predict(X)
    assert (pred >= 1.0).all()
