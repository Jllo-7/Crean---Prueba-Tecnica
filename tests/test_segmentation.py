"""Pruebas del análisis de segmentación: que la prueba de hipótesis
detecte una diferencia real cuando de verdad existe, que el clustering
sea reproducible con la misma semilla, y que la tabla de contingencia
tenga la forma esperada (filas que suman 1)."""

import numpy as np
import pandas as pd

from crean_invest.logic.segmentation import (
    BEHAVIOR_COLS,
    cluster_by_behavior,
    compare_signal_segmento_vs_cluster,
    contingency_cluster_vs_segmento,
    kruskal_segmento_explica_riqueza,
    significancia_combinar_cluster,
)


def _table_con_riqueza_distinta_por_segmento(n_por_grupo=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    medias = {"personal": 2_000_000, "plus": 10_000_000, "preferencial": 50_000_000}
    for segmento, media in medias.items():
        patrimonio = rng.normal(media, media * 0.1, n_por_grupo)
        ingresos = rng.normal(media / 10, media * 0.01, n_por_grupo)
        rows.append(
            pd.DataFrame(
                {"desc_segmento": segmento, "total_patrimonio": patrimonio, "ingresos_mensuales": ingresos}
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_kruskal_detecta_diferencia_real_de_riqueza_entre_segmentos():
    table = _table_con_riqueza_distinta_por_segmento()
    result = kruskal_segmento_explica_riqueza(table)
    # con medias tan distintas entre segmentos, el p-valor debe ser
    # prácticamente cero -- no es casualidad, la diferencia es real
    assert (result["p_valor"] < 0.001).all()


def test_cluster_by_behavior_es_reproducible_con_la_misma_semilla():
    rng = np.random.default_rng(1)
    n = 300
    table = pd.DataFrame({col: rng.normal(0, 1, n) for col in BEHAVIOR_COLS})
    table["desc_segmento"] = rng.choice(["personal", "plus"], n)

    out1, _, _ = cluster_by_behavior(table, k=3, random_state=42)
    out2, _, _ = cluster_by_behavior(table, k=3, random_state=42)
    assert (out1["cluster_comportamiento"] == out2["cluster_comportamiento"]).all()


def test_contingency_cluster_vs_segmento_filas_suman_uno():
    rng = np.random.default_rng(2)
    n = 300
    table = pd.DataFrame({col: rng.normal(0, 1, n) for col in BEHAVIOR_COLS})
    table["desc_segmento"] = rng.choice(["personal", "plus", "preferencial"], n)
    table_with_cluster, _, _ = cluster_by_behavior(table, k=3, random_state=42)

    contingency = contingency_cluster_vs_segmento(table_with_cluster)
    row_sums = contingency.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=0.01)


def _table_con_cluster_y_adopcion(n=600, seed=3):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({col: rng.normal(0, 1, n) for col in BEHAVIOR_COLS})
    table["desc_segmento"] = rng.choice(["personal", "plus", "preferencial"], n)
    table["adopto"] = rng.choice([0, 1], n, p=[0.7, 0.3])
    table_with_cluster, _, _ = cluster_by_behavior(table, k=3, random_state=42)
    return table_with_cluster


def test_compare_signal_devuelve_resumen_y_detalle_por_pliegue():
    table_with_cluster = _table_con_cluster_y_adopcion()
    summary, fold_aucs_por_combo = compare_signal_segmento_vs_cluster(table_with_cluster, random_state=42)
    assert set(summary["variables_usadas"]) == set(fold_aucs_por_combo.keys())
    for combo, aucs in fold_aucs_por_combo.items():
        assert len(aucs) == 5


def test_significancia_combinar_cluster_da_un_pvalor_valido_y_es_reproducible():
    table_with_cluster = _table_con_cluster_y_adopcion()
    _, fold_aucs_1 = compare_signal_segmento_vs_cluster(table_with_cluster, random_state=42)
    _, fold_aucs_2 = compare_signal_segmento_vs_cluster(table_with_cluster, random_state=42)

    result_1 = significancia_combinar_cluster(fold_aucs_1)
    result_2 = significancia_combinar_cluster(fold_aucs_2)

    pvalue = result_1["p_valor"].item()
    assert 0.0 <= pvalue <= 1.0
    assert result_1["p_valor"].item() == result_2["p_valor"].item()
    assert result_1["conclusion"].item() in {
        "combinar cluster y segmento gana (significativo)",
        "sin diferencia significativa",
    }
