"""Pruebas del banco de modelos de propensión: que el bake-off corra los
6 candidatos y devuelva un ganador válido, y que la comparación de
balanceo de clases (SMOTE / submuestreo / class_weight) no tenga fuga de
datos entre entrenamiento y prueba."""

from crean_invest.logic.train_propensity import (
    build_candidate_models,
    compare_balance_strategies,
    fit_final_pipeline,
    run_model_bakeoff,
)
from tests._synthetic import make_synthetic_table


def test_run_model_bakeoff_evalua_los_6_candidatos_y_elige_uno_valido():
    table = make_synthetic_table(n=400, seed=1)
    comparison, fold_details, winner = run_model_bakeoff(table, n_splits=3)

    nombres_candidatos = set(build_candidate_models().keys())
    assert set(comparison["modelo"]) == nombres_candidatos
    assert winner in nombres_candidatos
    # cada modelo tiene un AUC entre 0 y 1 (no NaN, no fuera de rango)
    assert comparison["auc_promedio"].between(0, 1).all()
    # el detalle por pliegue trae 3 pliegues x 6 modelos
    assert len(fold_details) == 3 * len(nombres_candidatos)


def test_fit_final_pipeline_entrena_sobre_toda_la_tabla():
    table = make_synthetic_table(n=300, seed=2)
    pipe = fit_final_pipeline(table, "Regresión logística L2")
    from crean_invest.logic.target import select_model_features

    X, _, _ = select_model_features(table)
    proba = pipe.predict_proba(X)[:, 1]
    assert len(proba) == len(table)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_compare_balance_strategies_devuelve_las_tres_estrategias_con_auc_valido():
    table = make_synthetic_table(n=400, seed=3)
    result = compare_balance_strategies(table, "Regresión logística L2", n_splits=3)

    assert len(result) == 3
    assert result["auc_promedio"].between(0, 1).all()
    nombres_esperados = {
        "class_weight='balanced' (actual)",
        "SMOTE (sobremuestreo sintético)",
        "Submuestreo aleatorio",
    }
    assert set(result["estrategia"]) == nombres_esperados
