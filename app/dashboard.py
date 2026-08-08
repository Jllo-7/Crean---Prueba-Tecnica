"""Tablero CREAN — App de Inversiones.

Esta pantalla NUNCA vuelve a entrenar ni a calcular nada pesado por su
cuenta -- solo lee los resultados que ya dejó guardados
`scripts/run_pipeline.py` (en la carpeta `artifacts/`). La única
excepción es el "yield gap" (cuánto pierde el cliente por no invertir):
eso sí se recalcula al vuelo cuando alguien cambia el escenario de tasas
en el menú de la izquierda, porque es solo una multiplicación simple
sobre un número que ya está calculado, no algo costoso.

Estructura: una sola pestaña narrativa (`tab_proyecto`) que responde las
2 preguntas de negocio paso a paso -- datos, metodología, segmentación,
variables, modelos, simulaciones, resultados y ficha técnica -- y dos
pestañas de herramienta operativa (`Cliente 360`, `Priorización
comercial`) para consultas puntuales del día a día.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from crean_invest.config import (
    ARTIFACTS_DIR,
    CALIBRATION_METHOD,
    CANNIBALIZATION_MIGRATION_RATE,
    DATA_END,
    DATA_START,
    LIQUIDITY_BUFFER_MIN_COP,
    LIQUIDITY_BUFFER_MONTHS,
    N_BOOTSTRAP,
    OUTLIER_CAPS_COP,
    RANDOM_SEED,
    SCORING_CUTOFF,
    TRAIN_CUTOFF,
    TRAIN_OUTCOME_END,
    YIELD_SCENARIOS,
)
from crean_invest.utils.metrics import format_cop

# Colores fijos para cada concepto. Cada concepto de negocio
# SIEMPRE usa el mismo color en todo el tablero, para no confundir a quien
# lo está mirando (por ejemplo, "dinero nuevo" siempre es azul)

COLOR_NUEVO = "#0072B2"
COLOR_CANIBALIZADO = "#D55E00"
COLOR_WHITESPACE = "#56B4E9"
COLOR_NEUTRAL = "#666666"
CATEGORICAL_SEQUENCE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]

st.set_page_config(page_title="CREAN — App de Inversiones", layout="wide")


def _paired_ttest_top2(
    folds: pd.DataFrame,
    comparison: pd.DataFrame,
    rank_col: str,
    value_col: str,
    ascending: bool = False,
    use_abs: bool = False,
) -> dict | None:
    """¿El 1er lugar del banco de modelos le gana al 2do de verdad, o son
    dos promedios que se ven distintos por azar entre pliegues? Une el
    detalle por pliegue (`propensity_bakeoff_folds.csv` /
    `volume_bakeoff_folds.csv`, generados por el pipeline pero antes sin
    ningún consumidor) con una prueba t pareada (`scipy.stats.ttest_rel`),
    misma lógica que ya se usa para decidir si conviene un modelo por
    segmento."""
    if folds.empty or comparison.empty or len(comparison) < 2:
        return None
    top2 = comparison.sort_values(rank_col, ascending=ascending)["modelo"].tolist()[:2]
    a = folds.loc[folds["modelo"] == top2[0]].sort_values("pliegue")[value_col].to_numpy()
    b = folds.loc[folds["modelo"] == top2[1]].sort_values("pliegue")[value_col].to_numpy()
    if use_abs:
        a, b = np.abs(a), np.abs(b)
    if len(a) == 0 or len(a) != len(b):
        return None
    stat, pvalue = stats.ttest_rel(a, b)
    return {
        "modelo_1": top2[0],
        "modelo_2": top2[1],
        "diferencia": float(np.mean(a - b)),
        "estadistico_t": float(stat),
        "p_valor": float(pvalue),
    }


@st.cache_data
def load_artifacts():
    missing = not (ARTIFACTS_DIR / "sizing_summary.json").exists()
    if missing:
        return None

    def _csv(name):
        path = ARTIFACTS_DIR / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    def _json(name):
        path = ARTIFACTS_DIR / name
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    with open(ARTIFACTS_DIR / "sizing_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    with open(ARTIFACTS_DIR / "model_metrics.json", encoding="utf-8") as f:
        model_metrics = json.load(f)

    return {
        "summary": summary,
        "model_metrics": model_metrics,
        "data_quality": _json("data_quality_summary.json"),
        "scored_non_investors": pd.read_parquet(ARTIFACTS_DIR / "scored_non_investors.parquet"),
        "scored_investors": pd.read_parquet(ARTIFACTS_DIR / "scored_investors.parquet"),
        "sizing_by_segmento": pd.read_parquet(ARTIFACTS_DIR / "sizing_by_segmento.parquet"),
        "sizing_by_edad": pd.read_parquet(ARTIFACTS_DIR / "sizing_by_edad.parquet"),
        "top_priority_clients": pd.read_parquet(ARTIFACTS_DIR / "top_priority_clients.parquet"),
        "training_table": pd.read_parquet(ARTIFACTS_DIR / "training_table.parquet"),
        "feature_signal": _csv("feature_signal_validation.csv"),
        "feature_importance_tree": _csv("feature_importance_tree.csv"),
        "segmentation_kruskal": _csv("segmentation_kruskal.csv"),
        "segmentation_silhouette": _csv("segmentation_silhouette.csv"),
        "segmentation_contingency": _csv("segmentation_contingency.csv"),
        "segmentation_signal_comparison": _csv("segmentation_signal_comparison.csv"),
        "segmentation_signal_significance": _csv("segmentation_signal_significance.csv"),
        "propensity_bakeoff": _csv("propensity_bakeoff_comparison.csv"),
        "propensity_bakeoff_folds": _csv("propensity_bakeoff_folds.csv"),
        "propensity_balance": _csv("propensity_balance_comparison.csv"),
        "volume_bakeoff": _csv("volume_bakeoff_comparison.csv"),
        "volume_bakeoff_folds": _csv("volume_bakeoff_folds.csv"),
        "segment_vs_unified_segmento": _csv("segment_vs_unified_by_segmento.csv"),
        "segment_vs_unified_segmento_significance": _csv("segment_vs_unified_by_segmento_significance.csv"),
        "segment_vs_unified_segmento_decision": _csv("segment_vs_unified_by_segmento_decision.csv"),
        "segment_vs_unified_cluster": _csv("segment_vs_unified_by_cluster.csv"),
        "segment_vs_unified_cluster_significance": _csv("segment_vs_unified_by_cluster_significance.csv"),
        "segment_vs_unified_cluster_decision": _csv("segment_vs_unified_by_cluster_decision.csv"),
        "montecarlo_simulaciones": (
            pd.read_parquet(ARTIFACTS_DIR / "montecarlo_simulaciones.parquet")
            if (ARTIFACTS_DIR / "montecarlo_simulaciones.parquet").exists()
            else pd.DataFrame()
        ),
    }


data = load_artifacts()

st.title("CREAN — App de Inversiones")
st.caption(
    "Propensión de adopción y dimensionamiento de whitespace de inversión, "
    f"con datos {DATA_START} → {DATA_END}."
)

if data is None:
    st.error(
        "No se encontraron artefactos en `artifacts/`. Corre primero:\n\n"
        "`python scripts/run_pipeline.py`"
    )
    st.stop()

with st.sidebar:
    st.header("¿Cuánto se pierde por no invertir?")
    st.caption(
        "Elegí qué tan optimista es el supuesto de tasas de interés del mercado. Esto "
        "cambia cuánto calculamos que pierde al año un cliente por dejar su plata "
        "quieta en vez de invertirla."
    )
    scenario_labels = {"bajo": "Conservador", "base": "Más probable", "alto": "Optimista"}
    scenario = st.radio(
        "Escenario de tasas",
        options=list(YIELD_SCENARIOS.keys()),
        index=list(YIELD_SCENARIOS.keys()).index("base"),
        format_func=lambda s: scenario_labels.get(s, s.capitalize()),
    )
    rates = YIELD_SCENARIOS[scenario]
    diferencia_tasas = rates.tasa_inversion_ea - rates.tasa_ahorro_ea
    st.metric("Si deja la plata quieta, gana", f"{rates.tasa_ahorro_ea:.1%} al año")
    st.metric("Si la invierte, podría ganar", f"{rates.tasa_inversion_ea:.1%} al año")
    st.caption(
        f"Diferencia: **{diferencia_tasas:.1%} al año** -- ese porcentaje es lo que se "
        "multiplica por la plata disponible de cada cliente para calcular cuánto está "
        "perdiendo hoy por no invertir."
    )
    st.caption(
        "Son tasas supuestas, no un dato real (ninguna tabla trae una tasa de interés). "
        "El resto del tablero siempre usa el escenario 'Más probable' -- este selector "
        "solo cambia el número de 'lo que se pierde por no invertir' que se ve más abajo."
    )
    with st.expander("Detalles técnicos del corte de datos"):
        st.caption(f"Corte de entrenamiento: {TRAIN_CUTOFF} → {TRAIN_OUTCOME_END}")
        st.caption(f"Corte de scoring: {SCORING_CUTOFF}")
        st.caption(f"Colchón de liquidez: {LIQUIDITY_BUFFER_MONTHS} meses de gasto")
        st.caption(f"Tasa de migración por canibalización: {CANNIBALIZATION_MIGRATION_RATE:.0%}")

spread = rates.tasa_inversion_ea - rates.tasa_ahorro_ea
non_inv = data["scored_non_investors"].copy()
inv = data["scored_investors"].copy()
non_inv["yield_gap_anual"] = non_inv["whitespace_nuevo"] * spread
inv["yield_gap_anual"] = inv["whitespace_nuevo"] * spread
yield_gap_total = non_inv["yield_gap_anual"].sum() + inv["yield_gap_anual"].sum()

summary = data["summary"]
mm = data["model_metrics"]
prop_winner_m = mm["propensity_winner_metrics"]
prop_baseline_m = mm["propensity_baseline_metrics"]
vol_winner_m = mm["volume_winner_metrics"]
table = data["training_table"]

tab_proyecto, tab_cliente, tab_priorizacion = st.tabs(
    ["CREAN — App de inversiones", "Cliente 360", "Priorización comercial"]
)

# =============================================================================
# TAB ÚNICA: el flujo completo, de punta a punta
# =============================================================================
with tab_proyecto:
    n_total = summary["n_clientes_no_inversionistas"] + summary["n_clientes_ya_inversionistas"]

    st.header("Las preguntas de negocio")
    st.markdown(
        """
CREAN va a lanzar una App para que sus clientes actuales inviertan desde
el celular. Antes de lanzarla, el negocio necesitaba responder dos
preguntas concretas:

1. **¿Qué clientes tienen mayor probabilidad de adoptar la nueva App de inversiones?**
2. **¿Cuánto dinero podrían invertir en los próximos 12 meses?**

Con esas dos respuestas se generan los insumos para tres decisiones de
negocio: a quién priorizar comercialmente, cómo segmentar la base de
clientes, y qué tan grande es la oportunidad para dimensionar el
lanzamiento. Todo lo que sigue muestra, con números reales de la última
corrida del proyecto, cómo se llegó a esas respuestas y por qué se puede
confiar en ellas -- desde los datos crudos hasta el resultado final.
"""
    )
    st.markdown(
        """
**Contenido de esta página:** 1) Los datos · 2) Metodología: whitespace y
yield gap · 3) Definición de la variable objetivo · 4) Segmentación por
tipo de cliente · 5) Variables importantes · 6) Modelos usados ·
7) Simulaciones (Monte Carlo) · 8) Resultados · 9) Ficha técnica y
reproducibilidad.
"""
    )

    # -------------------------------------------------------------------
    st.divider()
    st.header("1. Los datos")

    st.subheader("1.1 Fuentes de datos")
    sources = pd.DataFrame(
        [
            {"tabla": "clientes", "qué contiene": "Datos sociodemográficos y financieros base (edad, segmento, ingresos, gastos, activos, pasivos)", "grano": "1 fila por cliente"},
            {"tabla": "estimador_ing", "qué contiene": "Ingreso mensual estimado por el banco a partir del movimiento de la cuenta", "grano": "1 fila por cliente"},
            {"tabla": "crean_aho_cte", "qué contiene": "Saldo en cuenta de ahorros y cuenta corriente", "grano": "Historial con fecha"},
            {"tabla": "crean_bolsillos", "qué contiene": "Saldo en Bolsillos (subcuentas de ahorro para metas)", "grano": "Historial con fecha"},
            {"tabla": "crean_fiducuenta", "qué contiene": "Saldo en Fiducuenta (producto de inversión)", "grano": "Historial con fecha"},
            {"tabla": "crean_inv_virtual_cdt", "qué contiene": "Saldo en CDT e Inversión Virtual", "grano": "Historial con fecha"},
            {"tabla": "invesbot", "qué contiene": "Saldo en Invesbot (inversión automática)", "grano": "Historial con fecha"},
        ]
    )
    st.dataframe(sources, use_container_width=True, hide_index=True)
    st.caption(
        f"Las tablas con historial cubren {DATA_START} a {DATA_END} (casi 13 meses). Detalle "
        "completo de cómo se conectan las 7 tablas en `docs/DATA_MODEL.md`."
    )

    st.subheader("1.2 Limpieza: duplicados y valores atípicos")
    dq = data["data_quality"]
    if dq:
        st.markdown(
            f"- **{dq['duplicados_clientes_eliminados']} clientes** venían duplicados exactamente "
            "igual en la tabla base -- se dejó una sola copia de cada uno.\n"
            "- Algunos valores de ingresos, gastos y patrimonio eran absurdos para una persona "
            "natural (números como 9 mil millones de pesos de ingreso mensual) -- errores de "
            "carga de datos, no clientes reales. Se les puso un techo razonable (mucho más alto "
            "que cualquier cliente real) para que no distorsionen los promedios, sin borrar al "
            "cliente de la base:"
        )
        caps_df = pd.DataFrame(dq["outlier_caps"]).rename(
            columns={"variable": "Variable", "filas_ajustadas": "Filas ajustadas", "pct": "% del total"}
        )
        caps_df["Techo aplicado"] = caps_df["Variable"].map(lambda v: format_cop(OUTLIER_CAPS_COP[v]))
        caps_df["% del total"] = caps_df["% del total"].astype(str) + "%"
        st.dataframe(caps_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "El artifact `data_quality_summary.json` todavía no existe -- corre "
            "`python scripts/run_pipeline.py` para generarlo."
        )

    st.subheader("1.3 Cobertura de la información")
    cov_vivienda = table["tipo_vivienda_informado"].mean()
    cov_ingreso = table["estimador_ingreso_informado"].mean()
    c1, c2 = st.columns(2)
    c1.metric("Tipo de vivienda informado", f"{cov_vivienda:.1%}")
    c2.metric("Estimador de ingreso del banco informado", f"{cov_ingreso:.1%}")
    st.caption(
        "En ambos casos, al dato faltante NO se le inventó un valor -- se dejó una columna "
        "aparte (`*_informado`) para que el modelo distinga 'no sabemos' de un valor real."
    )

    st.subheader("1.4 Caracterización de la base de clientes elegibles")
    col1, col2 = st.columns(2)
    with col1:
        seg_counts = table["desc_segmento"].value_counts().reset_index()
        seg_counts.columns = ["segmento", "clientes"]
        fig = px.bar(seg_counts, x="segmento", y="clientes", color_discrete_sequence=[COLOR_NEUTRAL])
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
        st.markdown("**Distribución por segmento**")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        edad_counts = table["grupo_edad"].value_counts().sort_index().reset_index()
        edad_counts.columns = ["grupo_edad", "clientes"]
        fig = px.bar(edad_counts, x="grupo_edad", y="clientes", color_discrete_sequence=[COLOR_NEUTRAL])
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
        st.markdown("**Distribución por grupo de edad**")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Tasa de adopción real observada, por segmento y edad**")
    st.caption(
        "Tasa de clientes que SÍ adquirieron un producto de inversión entre "
        f"{TRAIN_CUTOFF} y {TRAIN_OUTCOME_END} (evento real observado, no supuesto)."
    )
    col3, col4 = st.columns(2)
    with col3:
        rate_seg = table.groupby("desc_segmento")["adopto"].mean().reset_index()
        fig = px.bar(rate_seg, x="desc_segmento", y="adopto", color_discrete_sequence=[COLOR_NUEVO])
        fig.update_layout(
            yaxis_title="Tasa de adopción", yaxis_tickformat=".1%", height=300,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        rate_edad = table.groupby("grupo_edad")["adopto"].mean().sort_index().reset_index()
        fig = px.bar(rate_edad, x="grupo_edad", y="adopto", color_discrete_sequence=[COLOR_NUEVO])
        fig.update_layout(
            yaxis_title="Tasa de adopción", yaxis_tickformat=".1%", height=300,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Ver distribución de ingresos, adoptantes vs. no adoptantes"):
        hist_df = table[["ingresos_mensuales", "adopto"]].copy()
        hist_df["grupo"] = hist_df["adopto"].map({True: "Adoptó", False: "No adoptó"})
        fig = px.histogram(
            hist_df[hist_df["ingresos_mensuales"] < hist_df["ingresos_mensuales"].quantile(0.99)],
            x="ingresos_mensuales",
            color="grupo",
            histnorm="probability density",
            barmode="overlay",
            color_discrete_sequence=[COLOR_NEUTRAL, COLOR_NUEVO],
        )
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------------------------
    st.divider()
    st.header("2. Metodología: whitespace y yield gap")
    st.markdown(
        """
Antes de entrar al análisis, dos conceptos que sostienen todo lo que
sigue. Lo que en la industria se conoce como **"share of wallet"** --
cuánto de la billetera del cliente todavía no captura el banco -- es lo
que en este proyecto se llama **whitespace**: espacio disponible para
invertir que hoy no está siendo usado.
"""
    )
    st.code(
        "Espacio disponible (whitespace) = máximo(0, Plata líquida total − Colchón de seguridad)\n"
        "Plata líquida total             = Ahorros + Corriente + Bolsillos\n"
        f"Colchón de seguridad             = máximo({LIQUIDITY_BUFFER_MONTHS} × gasto mensual, {format_cop(LIQUIDITY_BUFFER_MIN_COP)})\n"
        "Lo que ya tiene invertido        = Fiducuenta + CDT + Inversión Virtual + Invesbot\n"
        "Yield gap anual                  = Espacio disponible × (tasa de invertir − tasa de tener plata parada)",
        language=None,
    )
    st.markdown(
        """
No se usó el patrimonio total ni el total de activos como base del
cálculo, porque esos números pueden incluir cosas que no se pueden
invertir de un día para otro (una casa, un carro) y que los datos no
permiten separar de la plata líquida real.

Las tasas para calcular el yield gap **no vienen de los datos** --
ninguna tabla trae una tasa de interés real. Se usó un supuesto de
mercado, con un caso base y dos escenarios alternativos (el selector de
la izquierda cambia cuál se usa para el número que se ve más abajo):
"""
    )
    scenarios_df = pd.DataFrame(
        [
            {
                "Escenario": nombre.capitalize(),
                "Tasa de tener plata parada": f"{r.tasa_ahorro_ea:.1%} EA",
                "Tasa de invertir": f"{r.tasa_inversion_ea:.1%} EA",
                "Spread": f"{r.tasa_inversion_ea - r.tasa_ahorro_ea:.1%}",
            }
            for nombre, r in YIELD_SCENARIOS.items()
        ]
    )
    st.dataframe(scenarios_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------
    st.divider()
    st.header("3. Definición de la variable objetivo")
    st.markdown(
        f"""
El proyecto arrancó revisando los datos reales que entregó el banco (7
bases de datos, **{n_total:,} clientes** en total) antes de asumir nada
del enunciado. Ahí se encontró el hallazgo que definió todo el diseño:
las tablas de productos tienen fecha, así que en vez de adivinar quién
iba a invertir, se podía ver **el momento real en que cada cliente
empezó a invertir por primera vez** -- un hecho que ya había pasado en
los datos, no una suposición.

La forma fácil (y equivocada) habría sido decir "propenso a invertir" =
"ya tiene algo parecido a un producto de inversión" -- eso predeciría
quién *ya* invierte, no quién *va a empezar*. En cambio, se tomó una
fecha de corte ({TRAIN_CUTOFF}), se miró quién NO tenía ningún producto
de inversión en ese momento, y se comprobó quién de esos sí terminó
invirtiendo después:
"""
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Clientes sin inversión en el corte", f"{len(table):,}")
    c2.metric("De esos, adoptaron después", f"{int(table['adopto'].sum()):,}")
    c3.metric("Tasa de adopción real", f"{table['adopto'].mean():.2%}")
    st.caption(
        f"Se probaron 4 fechas de corte candidatas; ganó {TRAIN_CUTOFF} porque deja ver casi 10 "
        "meses hacia adelante (el máximo posible con los ~13 meses de datos disponibles) sin "
        "quedarse con muy poca historia hacia atrás -- la comparación completa de las 4 fechas "
        "está en `docs/EDA.md`, sección 4."
    )

    # -------------------------------------------------------------------
    st.divider()
    st.header("4. Segmentación por tipo de cliente, con evidencia estadística")
    st.caption(
        "Un segmento bancario casi siempre es, por diseño, una función de la riqueza del "
        "cliente. Agrupar (K-means) usando esas mismas variables de riqueza solo "
        "'redescubriría' el segmento -- por eso el clustering de acá usa SOLO variables de "
        "comportamiento financiero (nunca el nivel de riqueza), buscando una estructura que "
        "el segmento actual no esté capturando."
    )

    st.markdown("**Paso 1 -- ¿el segmento ya es una función de la riqueza? (prueba de Kruskal-Wallis)**")
    kruskal = data["segmentation_kruskal"]
    if not kruskal.empty:
        st.dataframe(kruskal, use_container_width=True, hide_index=True)
        st.caption(
            "Un p-valor prácticamente en cero confirma que sí -- los 3 segmentos tienen "
            "niveles de riqueza estadísticamente distintos, no es casualidad."
        )

    st.markdown("**Paso 2 -- ¿cuántos grupos de comportamiento hay realmente? (silhouette score)**")
    silhouette = data["segmentation_silhouette"]
    if not silhouette.empty:
        fig = px.line(silhouette, x="k", y="silhouette", markers=True, color_discrete_sequence=[COLOR_NUEVO])
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Silhouette (más alto = grupos mejor separados)")
        st.plotly_chart(fig, use_container_width=True)
        k_elegido = mm.get("k_clusters_elegido")
        st.caption(f"Se eligió k = {k_elegido} -- el punto donde el silhouette deja de mejorar de forma importante.")

    st.markdown("**Paso 3 -- ¿los clusters de comportamiento son solo el segmento con otro nombre?**")
    contingency = data["segmentation_contingency"]
    if not contingency.empty:
        contingency_display = contingency.set_index(contingency.columns[0])
        fig = px.imshow(
            contingency_display,
            text_auto=".2f",
            color_continuous_scale="Blues",
            labels=dict(x="Segmento de negocio", y="Cluster de comportamiento", color="Proporción"),
        )
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Si cada fila estuviera concentrada casi toda en una sola columna, el cluster no "
            "aportaría nada nuevo. Filas repartidas entre varios segmentos muestran una "
            "estructura de comportamiento que el segmento actual no estaba capturando."
        )

    st.markdown("**Paso 4 -- ¿quién predice mejor la adopción real: el segmento, el cluster, o los dos?**")
    sig_comp = data["segmentation_signal_comparison"]
    if not sig_comp.empty:
        fig = go.Figure(
            go.Bar(
                x=sig_comp["auc_promedio_cv"],
                y=sig_comp["variables_usadas"],
                orientation="h",
                marker_color=COLOR_NUEVO,
                error_x=dict(type="data", array=sig_comp["auc_desviacion_cv"]),
            )
        )
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="AUC promedio (validación cruzada)")
        st.plotly_chart(fig, use_container_width=True)

    sig_signif = data["segmentation_signal_significance"]
    if not sig_signif.empty:
        st.markdown(
            "¿Esa mejora al combinar segmento y cluster es real, o dos promedios que se ven "
            "distintos por azar entre pliegues? Prueba t pareada sobre el AUC de cada uno de "
            "los 5 pliegues, comparando 'segmento y cluster juntos' contra 'solo segmento':"
        )
        st.dataframe(sig_signif, use_container_width=True, hide_index=True)
        p = sig_signif["p_valor"].iloc[0]
        st.success(
            f"**{sig_signif['conclusion'].iloc[0]}** (t={sig_signif['estadistico_t'].iloc[0]:.2f}, "
            f"p{'<0.001' if p < 0.001 else f'={p:.3f}'}) -- el segmento de negocio por sí solo "
            "deja información sobre la mesa."
        )

    st.markdown("**Paso 5 -- ¿conviene entrenar un modelo separado por grupo, o el modelo único alcanza?**")
    st.caption(
        "Se toman los 2 mejores modelos del banco de candidatos (sección 6) y se comparan, "
        "grupo por grupo, con una prueba t pareada: para cada uno de los 5 pliegues de la "
        "validación cruzada se compara el AUC del modelo único contra el del modelo separado "
        "-- son 5 parejas de números medidas sobre exactamente los mismos clientes de prueba. "
        "Solo si el p-valor da menor a 0.05 se considera que un enfoque le gana al otro *de "
        "verdad*; si no, gana el modelo único, por ser más simple de mantener."
    )
    segmentos_enrutados = mm.get("segmentos_enrutados", [])
    if segmentos_enrutados:
        st.success(
            f"**Con evidencia real, se enrutaron a un modelo propio**: {', '.join(segmentos_enrutados)} "
            "-- estos segmentos mostraron una ventaja estadísticamente significativa al separar, "
            "así que el sistema de scoring (`propensity_model.joblib`) usa un modelo dedicado "
            "para ellos, y el modelo único para el resto."
        )
    else:
        st.info(
            "**Ningún segmento ganó con significancia estadística real** -- por eso el modelo "
            "desplegado sigue siendo uno solo para todos los clientes. No es que no se haya "
            "comprobado la alternativa: se comprobó con una prueba formal, y la evidencia no "
            "respalda la complejidad adicional de mantener varios modelos. El sistema queda "
            "listo para enrutar automáticamente si en una corrida futura algún segmento gana."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Por segmento de negocio** (esta sí puede enrutar a producción)")
        signif_seg = data["segment_vs_unified_segmento_significance"]
        if not signif_seg.empty:
            st.dataframe(signif_seg, use_container_width=True, hide_index=True)
        decision_seg = data["segment_vs_unified_segmento_decision"]
        if not decision_seg.empty:
            st.dataframe(decision_seg, use_container_width=True, hide_index=True)
        with st.expander("Ver AUC promedio por segmento (sin la prueba de hipótesis)"):
            st.dataframe(data["segment_vs_unified_segmento"], use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Por cluster de comportamiento** (solo informativo, no enruta producción)")
        st.caption(
            "Los clusters son útiles para *entender* si el segmento de negocio capta toda la "
            "señal (Paso 4 de arriba), pero no son un concepto de negocio estable como para "
            "enrutar clientes reales -- por eso esta comparación queda como evidencia, no "
            "cambia el modelo desplegado."
        )
        signif_cluster = data["segment_vs_unified_cluster_significance"]
        if not signif_cluster.empty:
            st.dataframe(signif_cluster, use_container_width=True, hide_index=True)
        decision_cluster = data["segment_vs_unified_cluster_decision"]
        if not decision_cluster.empty:
            st.dataframe(decision_cluster, use_container_width=True, hide_index=True)
        with st.expander("Ver AUC promedio por cluster (sin la prueba de hipótesis)"):
            st.dataframe(data["segment_vs_unified_cluster"], use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------
    st.divider()
    st.header("5. Variables importantes, con evidencia estadística")
    st.markdown(
        """
- **Método PRINCIPAL — prueba de hipótesis no paramétrica (Mann-Whitney U / AUC univariado)**:
  esta es la que decide qué variables entran al modelo (`NUMERIC_MODEL_FEATURES` en el
  código). Compara cada variable SOLA contra la adopción real, y da dos números
  equivalentes: el AUC (0.5 = no sirve, 1.0 = perfecta) y el p-valor formal de la prueba
  (son, matemáticamente, la misma prueba).
- **Método SECUNDARIO / confirmatorio — importancia de un Random Forest**: no decide
  inclusión ni exclusión de ninguna variable. Se corre DESPUÉS, sobre las variables que ya
  quedaron seleccionadas por el método principal, para ver si el orden de importancia
  cambia cuando se miran todas juntas en vez de una por una -- y si aparecen interacciones
  que el chequeo univariado no puede detectar.
"""
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**1. AUC + Mann-Whitney (principal — decide qué entra al modelo)**")
        sig = data["feature_signal"].sort_values("auc_univariado", ascending=True)
        fig = go.Figure(
            go.Bar(x=sig["auc_univariado"], y=sig["feature"], orientation="h", marker_color=COLOR_NUEVO)
        )
        fig.add_vline(x=0.5, line_dash="dash", line_color=COLOR_NEUTRAL, annotation_text="sin señal (0.50)")
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="AUC univariado")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**2. Random Forest (secundario — solo confirma/cuestiona, no decide)**")
        imp = data["feature_importance_tree"].head(19).sort_values("importancia_gini", ascending=True)
        fig = go.Figure(
            go.Bar(x=imp["importancia_gini"], y=imp["feature"], orientation="h", marker_color=COLOR_CANIBALIZADO)
        )
        fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Importancia (Gini)")
        st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Si una variable aparece baja en el ranking de la izquierda pero alta en el de la "
        "derecha, es una señal de que esa variable participa en interacciones con otras que "
        "el chequeo univariado no puede ver por sí solo -- es justamente lo que pasa con las "
        "variables de 'disciplina de ahorro' en Bolsillos y Ahorros."
    )
    with st.expander("Ver tabla completa con p-valores de Mann-Whitney"):
        st.dataframe(data["feature_signal"], use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------
    st.divider()
    st.header("6. Modelos usados")

    st.subheader("6.1 Modelo de propensión (6 candidatos)")
    st.caption(
        "Cada modelo se evaluó con validación cruzada estratificada de 5 pliegues (no un "
        "solo split train/test) -- se reporta el promedio y la desviación entre los 5 "
        "pliegues, más confiable que un solo número."
    )
    bakeoff = data["propensity_bakeoff"]
    fig = go.Figure(
        go.Bar(
            x=bakeoff["auc_promedio"],
            y=bakeoff["modelo"],
            orientation="h",
            marker_color=COLOR_NUEVO,
            error_x=dict(type="data", array=bakeoff["auc_desviacion"]),
        )
    )
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="AUC promedio (± desviación entre pliegues)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(bakeoff, use_container_width=True, hide_index=True)
    delta = prop_winner_m["auc_promedio"] - prop_baseline_m["auc_promedio"]
    st.success(
        f"Modelo elegido: **{mm['propensity_winner']}** -- regla pre-declarada: un modelo más "
        f"complejo que la regresión logística solo gana si mejora el AUC en ≥ 0.02. Mejora "
        f"observada: {delta:.3f}."
    )
    st.caption(
        "Por qué NO se incluyeron KNN ni SVM: ninguno de los dos escala razonablemente a "
        "676,911 filas sin aproximaciones -- KNN compara cada predicción contra toda la base, "
        "y SVM con núcleo no lineal entrena peor que O(n²). Decisión de alcance declarada."
    )
    prop_folds = data["propensity_bakeoff_folds"]
    prop_test = _paired_ttest_top2(prop_folds, bakeoff, rank_col="auc_promedio", value_col="auc", ascending=False)
    if prop_test:
        conclusion = "gana (significativo)" if prop_test["p_valor"] < 0.05 and prop_test["diferencia"] > 0 else "sin diferencia significativa"
        p_txt = "<0.001" if prop_test["p_valor"] < 0.001 else f"{prop_test['p_valor']:.3f}"
        st.caption(
            f"¿El 1º lugar le gana al 2º de verdad, o es ruido entre pliegues? Prueba t "
            f"pareada sobre el AUC de cada uno de los 5 pliegues: **{prop_test['modelo_1']}** vs. "
            f"**{prop_test['modelo_2']}**, diferencia {prop_test['diferencia']:+.4f}, "
            f"t={prop_test['estadistico_t']:.2f}, p={p_txt} -- **{conclusion}**."
        )

    st.subheader("6.2 Tratamiento del desbalance de clases")
    st.caption(
        "Comparación con evidencia, no solo con el argumento teórico -- sobre el modelo ya "
        "ganador de arriba, con el balanceo aplicado SOLO en los datos de entrenamiento de "
        "cada pliegue (nunca en los de prueba, para no inflar el resultado con fuga de datos)."
    )
    balance = data["propensity_balance"]
    if not balance.empty:
        st.dataframe(balance, use_container_width=True, hide_index=True)
        ganador_balance = balance.iloc[0]["estrategia"]
        st.success(f"Estrategia con mejor AUC: **{ganador_balance}**")

    st.subheader("6.3 Modelo de monto (4 candidatos)")
    vol_bakeoff = data["volume_bakeoff"]
    st.dataframe(vol_bakeoff, use_container_width=True, hide_index=True)
    st.success(f"Modelo elegido: **{mm['volume_winner']}**")
    st.caption(
        "El ganador se elige por el sesgo agregado más cercano a cero, no por el MAE más "
        "bajo -- este modelo alimenta una SUMA de ~640 mil clientes (`logic.sizing`), así que "
        "lo que más importa es que el total quede cerca de la realidad. Se comprobó en la "
        "práctica que la regresión cuantílica (mediana) puede ganar en MAE y aun así "
        "subestimar el total en decenas de puntos porcentuales -- la mediana de una "
        "distribución con cola pesada queda por debajo del promedio."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Sesgo agregado del ganador", f"{vol_winner_m['sesgo_pct_promedio']:.1f}%")
    c2.metric("MAE del ganador", format_cop(vol_winner_m["mae_promedio"]))
    c3.metric("Dispersión estimada (para la simulación)", f"{mm['dispersion_estimada']:.3f}")
    vol_folds = data["volume_bakeoff_folds"]
    vol_test = _paired_ttest_top2(
        vol_folds, vol_bakeoff, rank_col="sesgo_abs_promedio", value_col="sesgo_pct", ascending=True, use_abs=True
    )
    if vol_test:
        conclusion = (
            "gana (significativo)" if vol_test["p_valor"] < 0.05 and vol_test["diferencia"] < 0 else "sin diferencia significativa"
        )
        p_txt = "<0.001" if vol_test["p_valor"] < 0.001 else f"{vol_test['p_valor']:.3f}"
        st.caption(
            f"¿El 1º lugar por sesgo agregado le gana al 2º de verdad? Prueba t pareada sobre "
            f"el sesgo absoluto de cada uno de los 5 pliegues: **{vol_test['modelo_1']}** vs. "
            f"**{vol_test['modelo_2']}**, diferencia {vol_test['diferencia']:+.2f} puntos "
            f"porcentuales, t={vol_test['estadistico_t']:.2f}, p={p_txt} -- **{conclusion}**."
        )

    # -------------------------------------------------------------------
    st.divider()
    st.header("7. Simulaciones (Monte Carlo)")
    sims_df = data["montecarlo_simulaciones"]
    if not sims_df.empty:
        st.caption(
            f"{len(sims_df):,} repeticiones del proceso completo: en cada una, cada uno de los "
            f"{summary['n_clientes_no_inversionistas']:,} clientes 'tira una moneda' cargada con SU "
            "probabilidad de adopción calibrada, y a los que salen cara se les asigna un monto "
            "que sigue la misma dispersión que encontró el modelo de monto en los datos reales "
            "-- nunca un rango inventado a mano. El histograma es la distribución completa de "
            f"esas {len(sims_df):,} repeticiones, no solo los tres percentiles."
        )
        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Histogram(
                x=sims_df["dinero_nuevo_simulado"],
                nbinsx=60,
                marker_color=COLOR_NUEVO,
                opacity=0.85,
                name="Simulaciones",
            )
        )
        for valor, etiqueta in [
            (summary["dinero_nuevo_p10"], "P10"),
            (summary["dinero_nuevo_p50"], "Mediana"),
            (summary["dinero_nuevo_p90"], "P90"),
        ]:
            fig_mc.add_vline(
                x=valor,
                line_dash="dash",
                line_color=COLOR_NEUTRAL,
                annotation_text=f"{etiqueta}: {format_cop(valor)}",
                annotation_position="top",
            )
        fig_mc.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="Dinero nuevo total simulado (COP)",
            yaxis_title="Cuántas simulaciones cayeron en ese rango",
            showlegend=False,
        )
        st.plotly_chart(fig_mc, use_container_width=True)
        c_a, c_b = st.columns(2)
        c_a.metric("Desviación estándar de la simulación", format_cop(summary.get("dinero_nuevo_desviacion_simulada", 0)))
        c_b.metric(
            "Qué tan angosto es el rango (P90-P10 / mediana)",
            f"{(summary['dinero_nuevo_p90'] - summary['dinero_nuevo_p10']) / summary['dinero_nuevo_p50']:.1%}",
            help="Entre más chico este número, más concentrado (menos incierto) es el resultado -- con ~640 mil clientes sumados, la ley de los grandes números hace que el total se concentre bastante, aunque cada cliente individual sea muy incierto.",
        )

    # -------------------------------------------------------------------
    st.divider()
    st.header("8. Resultados: respuesta a las 2 preguntas")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes que hoy no invierten", f"{summary['n_clientes_no_inversionistas']:,}")
    c2.metric("Con adopción esperada", f"{summary['clientes_priorizados_esperados']:,.0f}")
    c3.metric(
        "Plata nueva esperada",
        format_cop(summary["dinero_nuevo_esperado"]),
        help=f"Rango simulado: {format_cop(summary['dinero_nuevo_p10'])} – {format_cop(summary['dinero_nuevo_p90'])}",
    )
    c4.metric("Lo que se pierde hoy por no invertir", format_cop(yield_gap_total))

    st.markdown(
        f"""
**¿Qué clientes tienen mayor probabilidad de adoptar?** Cada uno de los
{summary['n_clientes_no_inversionistas']:,} clientes que hoy no invierten
tiene una probabilidad de adopción calculada por **{mm['propensity_winner']}**,
que comparando un cliente que sí invirtió contra uno que no, identifica
correctamente cuál era el más propenso en el {prop_winner_m['auc_promedio']:.1%}
de las comparaciones (AUC promedio en validación cruzada de 5 pliegues) --
comprobado contra una adopción real observada, y comparado contra otros 5
modelos candidatos antes de elegirlo.

**¿Cuánto invertirían en los próximos 12 meses?** Cada cliente también
tiene un monto esperado, calculado por **{mm['volume_winner']}**, entrenado
sobre lo que clientes reales invirtieron después de empezar -- no un monto
inventado, y elegido entre 4 candidatos por su sesgo agregado, que es lo
que más le importa a esta cuenta. Multiplicando probabilidad por monto, y
simulando con la dispersión real del modelo ganador, se llega al tamaño
total de la oportunidad:

- **Plata nueva esperada**: {format_cop(summary['dinero_nuevo_esperado'])}, con un rango de
  {format_cop(summary['dinero_nuevo_p10'])} a {format_cop(summary['dinero_nuevo_p90'])}.
- **Plata que podría migrar desde otros productos del banco** (no es plata nueva, es un
  traslado interno): {format_cop(summary['dinero_canibalizado_esperado'])}.
- **Horizonte real comprobado**: {summary['horizonte_outcome_observado_meses']:.1f} meses (no
  los 12 pedidos por negocio -- es lo máximo que permiten los datos disponibles, una
  limitación declarada, no escondida).
"""
    )

    st.subheader("8.1 Dinero nuevo vs. dinero canibalizado")
    st.caption(
        "No es lo mismo: dinero nuevo es liquidez ociosa que hoy NO está en ningún "
        "producto de inversión del banco; canibalizado es AUM que ya está invertido "
        "en otro producto (Fiducuenta/CDT/Inversión Virtual/Invesbot) y simplemente "
        "migraría de producto si el cliente usa la App."
    )
    pool_df = pd.DataFrame(
        {
            "concepto": ["Dinero nuevo (modelado)", "Dinero canibalizado (potencial)", "Whitespace adicional en inversionistas (referencial)"],
            "monto": [
                summary["dinero_nuevo_esperado"],
                summary["dinero_canibalizado_esperado"],
                summary["whitespace_adicional_inversionistas_actuales"],
            ],
        }
    )
    fig = go.Figure(
        go.Bar(
            x=pool_df["monto"],
            y=pool_df["concepto"],
            orientation="h",
            marker_color=[COLOR_NUEVO, COLOR_CANIBALIZADO, COLOR_WHITESPACE],
            text=[format_cop(v) for v in pool_df["monto"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis_title="COP", yaxis_title=None, height=300, margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("8.2 Segmentos prioritarios")
    seg = data["sizing_by_segmento"]
    fig2 = go.Figure(
        go.Bar(
            x=seg["desc_segmento"],
            y=seg["dinero_nuevo_esperado"],
            marker_color=COLOR_NUEVO,
            text=[format_cop(v) for v in seg["dinero_nuevo_esperado"]],
            textposition="outside",
        )
    )
    fig2.update_layout(
        yaxis_title="Dinero nuevo esperado (COP)",
        xaxis_title=None,
        height=330,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(
        seg.assign(
            dinero_nuevo_esperado=lambda d: d["dinero_nuevo_esperado"].map(format_cop),
            p_adopcion_prom=lambda d: (d["p_adopcion_prom"] * 100).round(1).astype(str) + "%",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        """
**Lo que hace confiable esta respuesta** no es solo tener un número, sino
que cada paso se comprobó contra los datos reales antes de confiar en él:
el target evita la trampa de circularidad, las variables se validaron con
AUC y con una prueba de hipótesis formal, se comprobó con evidencia si el
segmento de negocio alcanza o hacía falta ver el comportamiento con más
detalle, el modelo ganador se eligió entre varios candidatos por
comparación (con prueba t pareada, no por preferencia), y hasta el
balanceo de clases se comparó contra alternativas en vez de asumirse. Las
limitaciones que quedan están declaradas explícitamente en la sección
siguiente, no escondidas.
"""
    )

    # -------------------------------------------------------------------
    st.divider()
    st.header("9. Ficha técnica y reproducibilidad")

    st.subheader("9.1 Parámetros que definen el resultado (config.py)")
    st.markdown(
        f"""
| Parámetro | Valor | Por qué |
|---|---|---|
| `TRAIN_CUTOFF` / `TRAIN_OUTCOME_END` | {TRAIN_CUTOFF} → {TRAIN_OUTCOME_END} | Fecha de corte para entrenar y comprobar el target -- ganó entre 4 fechas candidatas por dejar ver el mayor horizonte hacia adelante (~10 meses) sin perder historia hacia atrás |
| `SCORING_CUTOFF` | {SCORING_CUTOFF} | Fecha de corte para la recomendación real de hoy -- usa toda la historia disponible, un día después del último dato |
| `LIQUIDITY_BUFFER_MONTHS` / `LIQUIDITY_BUFFER_MIN_COP` | {LIQUIDITY_BUFFER_MONTHS} meses / {format_cop(LIQUIDITY_BUFFER_MIN_COP)} | Regla clásica de finanzas personales (colchón antes de invertir), con un piso para clientes que reportan gastos casi en cero |
| `CANNIBALIZATION_MIGRATION_RATE` | {CANNIBALIZATION_MIGRATION_RATE:.0%} | Qué tanto de lo ya invertido en otro producto del banco migraría a la App -- supuesto de negocio explícito, no viene de los datos |
| `RANDOM_SEED` | {RANDOM_SEED} | Fija la semilla al azar en todo el proyecto -- misma corrida, mismo resultado, siempre |
| `CALIBRATION_METHOD` | {CALIBRATION_METHOD} | Forma en que se ajustan las probabilidades del modelo de propensión para que sean confiables |
| `N_BOOTSTRAP` | {N_BOOTSTRAP:,} | Cuántas repeticiones tiene la simulación Monte Carlo de la sección 7 |
"""
    )

    st.subheader("9.2 Reproducibilidad")
    st.markdown(
        """
- El entorno de instalación está fijado en `requirements.txt` (versiones exactas) -- se
  probó instalando desde cero en un ambiente limpio y el resultado numérico coincidió
  exactamente con la corrida original.
- 37 pruebas automáticas (`pytest tests/`) cubren limpieza de datos, cálculo del target,
  segmentación, entrenamiento y dimensionamiento -- corren en segundos, no en minutos.
- `notebooks/01` a `04` narran el mismo proceso paso a paso, llamando a las mismas
  funciones de `src/crean_invest/` que usa este tablero -- nada está duplicado.
"""
    )

    st.subheader("9.3 Limitaciones conocidas")
    st.markdown(
        f"""
- **Horizonte de validación real:** {summary['horizonte_outcome_observado_meses']} meses, no los 12 meses pedidos por negocio — es lo máximo que permiten los ~13 meses de datos disponibles ({DATA_START} a {DATA_END}). El scoring final se enmarca como "próximos 12 meses" por extrapolación del comportamiento validado, no como un resultado observado a 12 meses.
- **`clientes.db` es un corte único**, no observado exactamente en `{TRAIN_CUTOFF}` — riesgo leve de look-ahead en variables sociodemográficas/financieras al entrenar.
- **`desc_tipo_de_vivienda`** tiene {1 - cov_vivienda:.1%} de nulos — se usa solo como flag de "informado/no informado", no como categoría directa.
- **`estimador_ingreso`** cubre {cov_ingreso:.0%} de los clientes elegibles — el resto se imputa con el flag `estimador_ingreso_informado` + 0, no con un valor inventado.
- El modelo de monto ganador tiene sesgo agregado de {vol_winner_m['sesgo_pct_promedio']:.1f}% en validación cruzada — aceptable para dimensionamiento agregado, no para predicción cliente a cliente de alta precisión.
- La canibalización es un supuesto de tasa fija, no modelada — es la limitación más fuerte del dimensionamiento total.
- El enrutamiento de un modelo dedicado por segmento (sección 4, Paso 5) ya está construido y listo (`logic.segment_models.build_segment_router`) — hoy no enruta ningún segmento porque, con la evidencia de la última corrida, ninguno ganó con significancia real. Se re-evalúa automáticamente cada vez que corre `scripts/run_pipeline.py` con datos nuevos.
"""
    )
    st.caption("La historia completa del proyecto, contada de principio a fin, está en `docs/MANUAL_DEL_PROYECTO.md`.")

# =============================================================================
with tab_cliente:
    st.subheader("Consulta individual")
    st.caption(
        "`numero_id` es un identificador hash de 64 bits (puede ser negativo y "
        "excede el rango entero seguro de JS) -- se ingresa como texto, no como número."
    )
    numero_id_str = st.text_input(
        "Número de identificación del cliente (numero_id)", value=str(non_inv["numero_id"].iloc[0])
    )
    try:
        numero_id = int(numero_id_str.strip())
    except ValueError:
        st.warning("Ingresa un numero_id numérico válido.")
        st.stop()
    row = non_inv[non_inv["numero_id"] == numero_id]
    if row.empty:
        row = inv[inv["numero_id"] == numero_id]
        es_inversionista = True
    else:
        es_inversionista = False

    if row.empty:
        st.warning("No se encontró ese numero_id entre los clientes elegibles del corte de scoring.")
    else:
        r = row.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Segmento", r["desc_segmento"])
        c2.metric("Grupo de edad", r["grupo_edad"])
        c3.metric("Whitespace nuevo", format_cop(r["whitespace_nuevo"]))

        if es_inversionista:
            st.info("Este cliente YA tiene un producto de inversión del banco.")
            st.metric("AUM actual en inversión", format_cop(r["aum_actual_inversion"]))
            st.metric(
                "Canibalización potencial hacia la App",
                format_cop(r["aum_actual_inversion"] * CANNIBALIZATION_MIGRATION_RATE),
            )
        else:
            c4, c5 = st.columns(2)
            c4.metric("Probabilidad de adopción (calibrada)", f"{r['p_adopcion']:.1%}")
            c5.metric("Monto esperado si adopta", format_cop(r["monto_esperado_si_adopta"]))

        yg = r["whitespace_nuevo"] * spread
        st.markdown(
            f"> **Narrativa de negocio:** este cliente mantiene "
            f"{format_cop(r['whitespace_nuevo'])} en liquidez ociosa por encima de su "
            f"colchón de {LIQUIDITY_BUFFER_MONTHS} meses de gasto. Al no estar invertido, "
            f"pierde aproximadamente **{format_cop(yg)} al año** en el escenario de tasas "
            f"'{scenario}' (spread {spread:.1%})."
        )

# =============================================================================
with tab_priorizacion:
    st.subheader("Top clientes por valor esperado")
    top = data["top_priority_clients"]
    col1, col2 = st.columns(2)
    seg_filter = col1.multiselect("Segmento", sorted(top["desc_segmento"].unique()))
    edad_filter = col2.multiselect("Grupo de edad", sorted(top["grupo_edad"].unique()))
    filtered = top.copy()
    if seg_filter:
        filtered = filtered[filtered["desc_segmento"].isin(seg_filter)]
    if edad_filter:
        filtered = filtered[filtered["grupo_edad"].isin(edad_filter)]

    st.caption(f"{len(filtered):,} clientes en la vista actual (de {len(top):,} en el top priorizado)")
    display = filtered.copy()
    for col in ["monto_esperado_si_adopta", "valor_esperado", "yield_gap_anual", "whitespace_nuevo"]:
        display[col] = display[col].map(format_cop)
    display["p_adopcion"] = (filtered["p_adopcion"] * 100).round(1).astype(str) + "%"
    st.dataframe(display, use_container_width=True, hide_index=True, height=450)
    st.download_button(
        "Descargar CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="clientes_priorizados_crean.csv",
        mime="text/csv",
    )
