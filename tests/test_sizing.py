"""Pruebas de la simulación que calcula el rango de incertidumbre del
dimensionamiento: que el promedio de miles de simulaciones se parezca al
cálculo directo (probabilidad × monto), y que el resumen agregado sume
bien los números de cada grupo de clientes."""

import numpy as np
import pandas as pd

from crean_invest.logic.sizing import simulate_dinero_nuevo, sizing_summary


def test_simulate_dinero_nuevo_mean_converges_to_expected_value():
    rng = np.random.default_rng(0)
    n = 5000
    p = np.full(n, 0.1)
    monto = np.full(n, 1_000_000.0)
    sims = simulate_dinero_nuevo(p, monto, gamma_scale=0.5, n_sims=300)
    expected = (p * monto).sum()
    # Con suficientes clientes y suficientes repeticiones de la simulación,
    # el promedio de todas las repeticiones debería acercarse bastante al
    # cálculo directo (probabilidad × monto) -- se deja un margen generoso
    # porque cada repetición tiene su propio azar.
    assert abs(sims.mean() - expected) / expected < 0.05


def test_simulate_dinero_nuevo_zero_probability_gives_zero_total():
    p = np.zeros(100)
    monto = np.full(100, 1_000_000.0)
    sims = simulate_dinero_nuevo(p, monto, gamma_scale=0.5, n_sims=20)
    assert (sims == 0).all()


def test_sizing_summary_aggregates_counts_correctly():
    non_investors = pd.DataFrame(
        {
            "numero_id": [1, 2, 3],
            "p_adopcion": [0.1, 0.2, 0.3],
            "monto_esperado_si_adopta": [1_000_000.0, 2_000_000.0, 3_000_000.0],
            "valor_esperado": [100_000.0, 400_000.0, 900_000.0],
            "yield_gap_anual": [10_000.0, 20_000.0, 30_000.0],
        }
    )
    investors = pd.DataFrame(
        {
            "numero_id": [4, 5],
            "canibalizacion_potencial": [500_000.0, 1_500_000.0],
            "whitespace_nuevo": [200_000.0, 300_000.0],
            "yield_gap_anual": [5_000.0, 15_000.0],
        }
    )
    summary = sizing_summary(non_investors, investors, gamma_scale=0.5)
    assert summary["n_clientes_no_inversionistas"] == 3
    assert summary["n_clientes_ya_inversionistas"] == 2
    assert summary["dinero_nuevo_esperado"] == 1_400_000.0
    assert summary["dinero_canibalizado_esperado"] == 2_000_000.0
    assert summary["whitespace_adicional_inversionistas_actuales"] == 500_000.0
    assert summary["yield_gap_total_no_capturado"] == 80_000.0
