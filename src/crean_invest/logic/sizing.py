"""Aquí se calcula el número final que le importa al negocio: ¿cuánta
plata nueva se puede esperar en total, y con qué margen de incertidumbre?

Para el margen de incertidumbre no se usó una distribución "inventada" ni
un porcentaje a ojo. Se simula el proceso real, miles de veces: para cada
cliente, se tira una moneda cargada con SU probabilidad de adopción (la
que calculó el modelo), y si "sale cara", se le asigna un monto invertido
que sigue la misma forma estadística que aprendió el modelo de monto. Se
suma todo, se repite esto mil veces, y así se obtiene un rango realista
("podría ser desde tanto hasta tanto") en vez de un solo número seco.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crean_invest.config import N_BOOTSTRAP, RANDOM_SEED


def simulate_dinero_nuevo(
    p_adopcion: np.ndarray, monto_esperado: np.ndarray, gamma_scale: float, n_sims: int = N_BOOTSTRAP
) -> np.ndarray:
    """Repite la simulación `n_sims` veces y devuelve el total de plata
    nueva que dio cada repetición (así se arma después el rango de
    incertidumbre). `gamma_scale` es un número que salió directo del
    modelo de monto entrenado -- mide qué tan disperso es el monto
    invertido alrededor de su promedio -- y se usa aquí para que la
    simulación no invente su propia variación, sino que use la que el
    modelo realmente encontró en los datos."""
    rng = np.random.default_rng(RANDOM_SEED)
    n_clients = len(p_adopcion)
    shape = 1.0 / gamma_scale
    totals = np.empty(n_sims)
    for i in range(n_sims):
        # Para cada cliente, "tira una moneda" con su propia probabilidad
        # de adopción -- así, en cada repetición, un grupo distinto de
        # clientes termina "adoptando".
        adopts = rng.random(n_clients) < p_adopcion
        # A los que sí adoptaron en esta repetición, se les asigna un
        # monto invertido al azar, pero siguiendo la misma distribución
        # (Gamma) y el mismo promedio que calculó el modelo -- no es un
        # monto fijo, varía un poco cada vez, como pasaría en la realidad.
        montos = rng.gamma(shape=shape, scale=monto_esperado[adopts] * gamma_scale)
        totals[i] = montos.sum()
    return totals


def sizing_summary(
    scored_non_investors: pd.DataFrame,
    scored_investors: pd.DataFrame,
    gamma_scale: float,
    return_simulations: bool = False,
):
    """Junta todos los números clave del dimensionamiento en un solo
    resumen: cuántos clientes, cuánta plata nueva se espera (con su
    rango), cuánta plata podría migrar desde otros productos, y cuánto se
    está perdiendo hoy por no invertir.

    Si `return_simulations=True`, además del resumen devuelve el arreglo
    completo de las `N_BOOTSTRAP` simulaciones (no solo los percentiles
    P10/P50/P90) -- para poder mostrar la distribución completa (un
    histograma, no solo tres números) como respaldo visual del rango de
    incertidumbre, en vez de solo describirlo."""
    dinero_nuevo_esperado = float(scored_non_investors["valor_esperado"].sum())
    sims = simulate_dinero_nuevo(
        scored_non_investors["p_adopcion"].to_numpy(),
        scored_non_investors["monto_esperado_si_adopta"].to_numpy(),
        gamma_scale,
    )
    p10, p50, p90 = np.percentile(sims, [10, 50, 90])

    summary = {
        "n_clientes_no_inversionistas": int(len(scored_non_investors)),
        "n_clientes_ya_inversionistas": int(len(scored_investors)),
        "clientes_priorizados_esperados": float(scored_non_investors["p_adopcion"].sum()),
        "dinero_nuevo_esperado": dinero_nuevo_esperado,
        "dinero_nuevo_p10": float(p10),
        "dinero_nuevo_p50": float(p50),
        "dinero_nuevo_p90": float(p90),
        "dinero_nuevo_desviacion_simulada": float(np.std(sims)),
        "dinero_canibalizado_esperado": float(scored_investors["canibalizacion_potencial"].sum()),
        "whitespace_adicional_inversionistas_actuales": float(
            scored_investors["whitespace_nuevo"].sum()
        ),
        "yield_gap_total_no_capturado": float(
            pd.concat(
                [scored_non_investors["yield_gap_anual"], scored_investors["yield_gap_anual"]]
            ).sum()
        ),
    }
    if return_simulations:
        return summary, sims
    return summary


def sizing_by_segment(scored_non_investors: pd.DataFrame, by: str = "desc_segmento") -> pd.DataFrame:
    """El mismo resumen de arriba, pero separado por grupo (por ejemplo,
    por segmento o por edad) -- para poder ver en qué grupo conviene
    enfocar primero el lanzamiento."""
    agg = scored_non_investors.groupby(by).agg(
        n_clientes=("numero_id", "size"),
        p_adopcion_prom=("p_adopcion", "mean"),
        clientes_priorizados_esperados=("p_adopcion", "sum"),
        dinero_nuevo_esperado=("valor_esperado", "sum"),
        yield_gap_total=("yield_gap_anual", "sum"),
    )
    return agg.reset_index().sort_values("dinero_nuevo_esperado", ascending=False)


def top_priority_clients(scored_non_investors: pd.DataFrame, n: int = 1000) -> pd.DataFrame:
    """Devuelve la lista de los clientes con mayor "valor esperado" --
    los primeros a los que valdría la pena contactar."""
    cols = [
        "numero_id",
        "grupo_edad",
        "desc_segmento",
        "p_adopcion",
        "monto_esperado_si_adopta",
        "valor_esperado",
        "yield_gap_anual",
        "whitespace_nuevo",
    ]
    return scored_non_investors[cols].sort_values("valor_esperado", ascending=False).head(n)
