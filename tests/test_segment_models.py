"""Pruebas de la comparación modelo único vs. modelo por segmento: que un
grupo con muy pocos adoptantes no intente entrenar un modelo separado por
su cuenta, que la prueba de hipótesis pareada produzca una decisión por
cada grupo, y que el enrutador (`SegmentRouter`) nunca cambie el
resultado cuando ningún segmento gana con significancia real."""

import numpy as np
import pandas as pd

from crean_invest.logic.segment_models import (
    SegmentRouter,
    build_segment_router,
    compare_unified_vs_segmented,
    evaluate_separate_model_for_group,
)
from crean_invest.logic.train_propensity import calibrate, fit_final_pipeline
from crean_invest.logic.target import select_model_features
from tests._synthetic import make_synthetic_table


def test_evaluate_separate_model_avisa_cuando_hay_muy_pocos_adoptantes():
    table = make_synthetic_table(n=100, seed=6)
    # fuerza un grupo con casi ningún adoptante real
    table["desc_segmento"] = "grupo_chico"
    table.loc[table.index[:3], "adopto"] = True
    table.loc[table.index[3:], "adopto"] = False

    result = evaluate_separate_model_for_group(table, "Regresión logística L2", "desc_segmento", "grupo_chico", n_splits=3)
    assert result["fold_aucs"] == []
    assert "aviso" in result
    assert np.isnan(result["auc_promedio"])


def test_compare_unified_vs_segmented_da_una_decision_con_prueba_de_hipotesis_por_grupo():
    table = make_synthetic_table(n=600, seed=7)
    comparison, significance, decision = compare_unified_vs_segmented(
        table, ["Regresión logística L2"], group_col="desc_segmento", n_splits=3
    )
    grupos_en_datos = set(table["desc_segmento"].astype(str).unique())
    assert set(decision["grupo"]) <= grupos_en_datos
    # cada fila de significancia debe traer su p-valor (o NaN si no hubo suficientes pliegues)
    assert "p_valor" in significance.columns
    # la decisión solo dice "separado gana" si la prueba fue significativa
    for _, row in decision.iterrows():
        if "separado" in row["enfoque_ganador"]:
            assert row["p_valor"] < 0.05


def test_segment_router_sin_segmentos_enrutados_da_lo_mismo_que_el_modelo_unico():
    table = make_synthetic_table(n=400, seed=9)
    pipe = fit_final_pipeline(table, "Regresión logística L2")
    X, _, _ = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    calibrated = calibrate(pipe, X, y)

    # sin ningún segmento en el diccionario, el router debe comportarse
    # exactamente igual que llamar al modelo único directamente
    router = SegmentRouter(default_model=calibrated, segment_models={})
    proba_router = router.predict_proba(X)[:, 1]
    proba_directo = calibrated.predict_proba(X)[:, 1]
    assert np.allclose(proba_router, proba_directo)


def test_build_segment_router_no_enruta_nada_si_ningun_segmento_gana():
    table = make_synthetic_table(n=500, seed=10)
    pipe = fit_final_pipeline(table, "Regresión logística L2")
    X, _, _ = select_model_features(table)
    y = table["adopto"].astype(int).to_numpy()
    calibrated = calibrate(pipe, X, y)

    # una tabla de decisión donde nadie gana separado (el caso típico)
    decision = pd.DataFrame(
        [{"grupo": "personal", "enfoque_ganador": "modelo único (sin diferencia significativa, o el único gana)", "modelo_ganador": "x", "p_valor": 0.8}]
    )
    router, segmentos_enrutados = build_segment_router(table, decision, calibrated)
    assert segmentos_enrutados == []
    assert router.segment_models == {}
