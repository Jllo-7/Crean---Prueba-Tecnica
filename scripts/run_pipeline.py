"""Este es el script que hace TODO el proceso, de principio a fin: trae
los datos, los limpia, define quién adoptó de verdad, valida qué
variables sirven (y cuáles no, con evidencia), revisa si el segmento de
negocio es la mejor forma de agrupar a los clientes, entrena y compara un
banco amplio de modelos (no solo dos), decide si conviene un modelo por
segmento, entrena los modelos ganadores, calcula la recomendación con la
información más reciente, y guarda todos los resultados en la carpeta
`artifacts/`.

Esta versión es más completa (y más lenta) que la primera: entre el banco
de 6 modelos de propensión con validación cruzada de 5 pliegues, el banco
de 4 modelos de monto, el análisis de segmentación y la comparación de
balanceo de clases, correr esto completo toma entre 30 y 90 minutos según
el computador.

Este sería el proceso que se corre periódicamente para
mantener los resultados actualizados (ver docs/OPERATING_MODEL.md).

Cómo correrlo: python scripts/run_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from crean_invest.config import (
    ARTIFACTS_DIR,
    CANNIBALIZATION_MIGRATION_RATE,
    OUTLIER_CAPS_COP,
    SCORING_CUTOFF,
    TRAIN_CUTOFF,
    TRAIN_OUTCOME_END,
)
from crean_invest.logic.score import build_scoring_panel, score_investors, score_non_investors
from crean_invest.logic.segment_models import build_segment_router, compare_unified_vs_segmented
from crean_invest.logic.segmentation import run_segmentation_analysis
from crean_invest.logic.sizing import sizing_by_segment, sizing_summary, top_priority_clients
from crean_invest.logic.target import (
    NUMERIC_MODEL_FEATURES,
    build_training_table,
    feature_importance_arbol,
    select_model_features,
    validate_feature_signal,
)
from crean_invest.logic.train_propensity import (
    calibrate,
    compare_balance_strategies,
    fit_final_pipeline,
    run_model_bakeoff,
)
from crean_invest.logic.train_volume import estimate_dispersion, fit_final_volume_model, run_volume_bakeoff
from crean_invest.pipeline.clean import clean_all
from crean_invest.pipeline.ingest import read_all_raw
from crean_invest.utils.logging import get_logger

log = get_logger("run_pipeline")


def _save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(ARTIFACTS_DIR / name, index=False)


def main() -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    t_start = time.time()

    # Paso 1: traer las 7 tablas tal cual y dejarlas limpias (sin
    # duplicados, sin valores absurdos) -- ver pipeline/ingest.py y clean.py
    log.info("1/10 Ingesta + limpieza")
    raw = read_all_raw()
    clean = clean_all(raw)

    # Cuántos duplicados se eliminaron y cuántos valores absurdos se
    # capearon en clientes.db (columnas "<col>_outlier_capped" que crea
    # pipeline/clean.py, y que no sobreviven más allá de este punto) -- se
    # guarda como artifact para que el tablero lo muestre sin escribir el
    # número a mano.
    outlier_caps_rows = []
    for col in OUTLIER_CAPS_COP:
        n = int(clean["clientes"][f"{col}_outlier_capped"].sum())
        outlier_caps_rows.append(
            {"variable": col, "filas_ajustadas": n, "pct": round(100 * n / len(clean["clientes"]), 4)}
        )
    data_quality_summary = {
        "duplicados_clientes_eliminados": int(len(raw["clientes"]) - len(clean["clientes"])),
        "outlier_caps": outlier_caps_rows,
    }
    with open(ARTIFACTS_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(data_quality_summary, f, indent=2, ensure_ascii=False)

    # Paso 2: armar la tabla de entrenamiento -- quién no invertía en la
    # fecha de corte y quién sí terminó invirtiendo después (evento real,
    # no inventado). Ver logic/target.py y docs/MODELING.md.
    log.info("2/10 Construcción de target (cutoff=%s, outcome_end=%s)", TRAIN_CUTOFF, TRAIN_OUTCOME_END)
    table = build_training_table(clean, TRAIN_CUTOFF, TRAIN_OUTCOME_END)
    log.info("   población elegible=%d, tasa de adopción=%.4f", len(table), table["adopto"].mean())

    # Paso 3: antes de confiar en ninguna variable, se comprueba qué tan
    # bien predice cada una por separado -- con AUC, el p-valor formal de
    # Mann-Whitney, y una segunda mirada desde un Random Forest (que sí
    # puede ver combinaciones entre variables).
    log.info("3/10 Validación de variables (AUC + Mann-Whitney + importancia por árbol)")
    signal = validate_feature_signal(table, NUMERIC_MODEL_FEATURES)
    _save_csv(signal, "feature_signal_validation.csv")
    importance = feature_importance_arbol(table)
    _save_csv(importance, "feature_importance_tree.csv")

    # Paso 4: ¿el segmento de negocio ya es la mejor forma de agrupar a
    # los clientes, o hay una estructura de comportamiento distinta que
    # no está capturando? Ver logic/segmentation.py.
    log.info("4/10 Análisis de segmentación (Kruskal-Wallis + K-means + comparación de señal)")
    seg_result = run_segmentation_analysis(table)
    _save_csv(seg_result["kruskal_riqueza_por_segmento"], "segmentation_kruskal.csv")
    _save_csv(seg_result["silhouette_por_k"], "segmentation_silhouette.csv")
    _save_csv(seg_result["contingencia_cluster_vs_segmento"].reset_index(), "segmentation_contingency.csv")
    _save_csv(seg_result["comparacion_senal_segmento_vs_cluster"], "segmentation_signal_comparison.csv")
    _save_csv(seg_result["significancia_combinar_cluster"], "segmentation_signal_significance.csv")
    table_with_cluster = seg_result["table_with_cluster"]
    log.info("   k elegido=%d", seg_result["k_elegido"])
    log.info("   %s", seg_result["comparacion_senal_segmento_vs_cluster"].to_dict("records"))
    log.info("   significancia: %s", seg_result["significancia_combinar_cluster"].to_dict("records"))

    # Paso 5: el banco de 6 modelos candidatos para "adopta o no adopta",
    # comparados con validación cruzada de 5 pliegues -- no solo 2 modelos.
    log.info("5/10 Banco de modelos de propensión (6 candidatos x 5 pliegues)")
    t0 = time.time()
    propensity_comparison, propensity_folds, propensity_winner = run_model_bakeoff(table, n_splits=5)
    log.info("   tiempo=%.0fs, ganador=%s", time.time() - t0, propensity_winner)
    log.info("   %s", propensity_comparison.to_dict("records"))
    _save_csv(propensity_comparison, "propensity_bakeoff_comparison.csv")
    _save_csv(propensity_folds, "propensity_bakeoff_folds.csv")

    # Paso 6: sobre el modelo ganador, se compara el balanceo de clases
    # actual (class_weight='balanced') contra SMOTE y submuestreo -- con
    # evidencia, no solo con el argumento teórico de "hay datos de sobra".
    log.info("6/10 Comparación de balanceo de clases (class_weight vs. SMOTE vs. submuestreo)")
    t0 = time.time()
    balance_comparison = compare_balance_strategies(table, propensity_winner, n_splits=5)
    log.info("   tiempo=%.0fs", time.time() - t0)
    log.info("   %s", balance_comparison.to_dict("records"))
    _save_csv(balance_comparison, "propensity_balance_comparison.csv")

    # Paso 7: ¿ayuda de verdad separar el modelo por segmento (o por
    # cluster de comportamiento), o el modelo único alcanza? Se prueban
    # los 2 mejores del banco de modelos, no solo el ganador -- y la
    # decisión ahora se toma con una prueba de hipótesis pareada (t-test
    # sobre los 5 pliegues), no comparando cuál promedio se ve más alto.
    log.info("7/10 Modelo único vs. modelo por segmento/cluster (prueba de hipótesis pareada)")
    top2_models = propensity_comparison.head(2)["modelo"].tolist()
    t0 = time.time()
    seg_vs_unified_comp, seg_vs_unified_signif, seg_vs_unified_decision = compare_unified_vs_segmented(
        table_with_cluster, top2_models, group_col="desc_segmento"
    )
    cluster_vs_unified_comp, cluster_vs_unified_signif, cluster_vs_unified_decision = compare_unified_vs_segmented(
        table_with_cluster, top2_models, group_col="cluster_comportamiento"
    )
    log.info("   tiempo=%.0fs", time.time() - t0)
    log.info("   significancia por segmento: %s", seg_vs_unified_signif.to_dict("records"))
    _save_csv(seg_vs_unified_comp, "segment_vs_unified_by_segmento.csv")
    _save_csv(seg_vs_unified_signif, "segment_vs_unified_by_segmento_significance.csv")
    _save_csv(seg_vs_unified_decision, "segment_vs_unified_by_segmento_decision.csv")
    _save_csv(cluster_vs_unified_comp, "segment_vs_unified_by_cluster.csv")
    _save_csv(cluster_vs_unified_signif, "segment_vs_unified_by_cluster_significance.csv")
    _save_csv(cluster_vs_unified_decision, "segment_vs_unified_by_cluster_decision.csv")

    # Paso 8: con el ganador ya elegido y comprobado, se entrena una
    # última vez con TODOS los datos, y se calibran sus probabilidades.
    # Después, SOLO para los segmentos de negocio donde separar ganó con
    # significancia estadística real (no solo un promedio más alto), se
    # entrena un modelo dedicado y se arma el enrutador -- si ninguno
    # ganó (lo más probable, según lo visto hasta ahora), el enrutador
    # se comporta exactamente igual que el modelo único.
    log.info("8/10 Entrenamiento final del modelo de propensión + calibración + enrutamiento por segmento")
    final_pipe = fit_final_pipeline(table, propensity_winner)
    X_full, _, _ = select_model_features(table)
    y_full = table["adopto"].astype(int).to_numpy()
    calibrated_model = calibrate(final_pipe, X_full, y_full)

    router, segmentos_enrutados = build_segment_router(table, seg_vs_unified_decision, calibrated_model)
    if segmentos_enrutados:
        log.info("   segmentos con modelo propio (ganaron con significancia real): %s", segmentos_enrutados)
    else:
        log.info("   ningún segmento ganó con significancia real -- se usa el modelo único para todos")

    # Paso 9: mismo trato para "cuánto invierte" -- banco de 4 candidatos,
    # el que quede con menor sesgo agregado gana (ver train_volume.py).
    log.info("9/10 Banco de modelos de monto (4 candidatos x 5 pliegues)")
    t0 = time.time()
    volume_comparison, volume_folds, volume_winner, volume_oof = run_volume_bakeoff(table, n_splits=5)
    log.info("   tiempo=%.0fs, ganador=%s", time.time() - t0, volume_winner)
    log.info("   %s", volume_comparison.to_dict("records"))
    _save_csv(volume_comparison, "volume_bakeoff_comparison.csv")
    _save_csv(volume_folds, "volume_bakeoff_folds.csv")

    y_true_winner, y_pred_winner = volume_oof[volume_winner]
    dispersion = estimate_dispersion(y_true_winner, y_pred_winner)
    volume_model = fit_final_volume_model(table, volume_winner)

    # Paso 10: con los dos modelos ya entrenados, calcular la
    # recomendación real de hoy, y sumar todo para obtener el tamaño total
    # del negocio, con su rango de incertidumbre (simulado, no inventado).
    log.info("10/10 Scoring del corte actual + dimensionamiento agregado (%s)", SCORING_CUTOFF)
    non_investors, investors = build_scoring_panel(clean)
    scored_non_investors = score_non_investors(non_investors, router, volume_model)
    scored_investors = score_investors(investors)

    summary, montecarlo_sims = sizing_summary(
        scored_non_investors, scored_investors, dispersion, return_simulations=True
    )
    summary["fecha_corte"] = str(pd.Timestamp(SCORING_CUTOFF).date())
    summary["tasa_migracion_canibalizacion_supuesta"] = CANNIBALIZATION_MIGRATION_RATE
    summary["horizonte_outcome_observado_meses"] = round(
        (pd.Timestamp(TRAIN_OUTCOME_END) - pd.Timestamp(TRAIN_CUTOFF)).days / 30.44, 1
    )
    by_segmento = sizing_by_segment(scored_non_investors, "desc_segmento")
    by_edad = sizing_by_segment(scored_non_investors, "grupo_edad")
    top_clients = top_priority_clients(scored_non_investors, n=5000)

    log.info("Guardando artefactos en %s", ARTIFACTS_DIR)
    scored_non_investors.to_parquet(ARTIFACTS_DIR / "scored_non_investors.parquet", index=False)
    scored_investors.to_parquet(ARTIFACTS_DIR / "scored_investors.parquet", index=False)
    by_segmento.to_parquet(ARTIFACTS_DIR / "sizing_by_segmento.parquet", index=False)
    by_edad.to_parquet(ARTIFACTS_DIR / "sizing_by_edad.parquet", index=False)
    top_clients.to_parquet(ARTIFACTS_DIR / "top_priority_clients.parquet", index=False)
    table_with_cluster.to_parquet(ARTIFACTS_DIR / "training_table.parquet", index=False)
    # Las simulaciones crudas (no solo P10/P50/P90) quedan guardadas para
    # poder mostrar el histograma completo en el tablero -- respaldo
    # visual del rango de incertidumbre, no solo tres números sueltos.
    pd.DataFrame({"dinero_nuevo_simulado": montecarlo_sims}).to_parquet(
        ARTIFACTS_DIR / "montecarlo_simulaciones.parquet", index=False
    )

    with open(ARTIFACTS_DIR / "sizing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(ARTIFACTS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "propensity_winner": propensity_winner,
                "propensity_winner_metrics": propensity_comparison.iloc[0].to_dict(),
                "propensity_baseline_metrics": propensity_comparison[
                    propensity_comparison["modelo"] == "Regresión logística L2"
                ].iloc[0].to_dict(),
                "volume_winner": volume_winner,
                "volume_winner_metrics": volume_comparison.iloc[0].to_dict(),
                "dispersion_estimada": round(dispersion, 4),
                "k_clusters_elegido": seg_result["k_elegido"],
                "segmentos_enrutados": segmentos_enrutados,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    joblib.dump(router, ARTIFACTS_DIR / "propensity_model.joblib")
    joblib.dump(volume_model, ARTIFACTS_DIR / "volume_model.joblib")

    log.info(
        "Listo en %.1fs (%.1f min). Dinero nuevo esperado: %.0f COP",
        time.time() - t_start,
        (time.time() - t_start) / 60,
        summary["dinero_nuevo_esperado"],
    )


if __name__ == "__main__":
    main()
