"""Pruebas de los "formularios oficiales" de salida: que acepten un caso
válido sin quejarse, y que rechacen casos que no tienen sentido (una
probabilidad mayor a 1, un monto negativo, un "valor esperado" que no
cuadra con probabilidad × monto)."""

import pytest
from pydantic import ValidationError

from crean_invest.architecture.contracts import ClientScore, OpportunitySizing


def _valid_client_score_kwargs():
    return dict(
        numero_id=1,
        fecha_scoring="2026-07-01",
        segmento="personal",
        grupo_edad="26-35",
        p_adopcion=0.2,
        monto_esperado_si_adopta_cop=10_000_000.0,
        valor_esperado_cop=2_000_000.0,
        whitespace_nuevo_cop=5_000_000.0,
        yield_gap_anual_cop=400_000.0,
        decil_prioridad=2,
    )


def test_client_score_accepts_valid_row():
    score = ClientScore(**_valid_client_score_kwargs())
    assert score.numero_id == 1


def test_client_score_rejects_probability_out_of_range():
    kwargs = _valid_client_score_kwargs()
    kwargs["p_adopcion"] = 1.5
    with pytest.raises(ValidationError):
        ClientScore(**kwargs)


def test_client_score_rejects_inconsistent_valor_esperado():
    kwargs = _valid_client_score_kwargs()
    kwargs["valor_esperado_cop"] = 999_000_000.0  # no es p_adopcion * monto
    with pytest.raises(ValidationError):
        ClientScore(**kwargs)


def test_opportunity_sizing_accepts_valid_summary():
    sizing = OpportunitySizing(
        fecha_corte="2026-07-01",
        n_clientes_no_inversionistas=640_007,
        n_clientes_ya_inversionistas=220_216,
        clientes_priorizados_esperados=34_849.8,
        dinero_nuevo_esperado_cop=469_692_926_291.0,
        dinero_nuevo_p10_cop=455_153_312_252.0,
        dinero_nuevo_p50_cop=469_652_538_469.0,
        dinero_nuevo_p90_cop=485_491_658_483.0,
        dinero_canibalizado_esperado_cop=1_508_887_552_298.0,
        whitespace_adicional_inversionistas_cop=1_497_208_181_335.0,
        yield_gap_total_no_capturado_cop=174_221_880_786.0,
        tasa_migracion_canibalizacion_supuesta=0.3,
        horizonte_outcome_observado_meses=9.9,
    )
    assert sizing.n_clientes_no_inversionistas == 640_007


def test_opportunity_sizing_rejects_negative_amount():
    with pytest.raises(ValidationError):
        OpportunitySizing(
            fecha_corte="2026-07-01",
            n_clientes_no_inversionistas=1,
            n_clientes_ya_inversionistas=1,
            clientes_priorizados_esperados=1.0,
            dinero_nuevo_esperado_cop=-1.0,
            dinero_nuevo_p10_cop=0.0,
            dinero_nuevo_p50_cop=0.0,
            dinero_nuevo_p90_cop=0.0,
            dinero_canibalizado_esperado_cop=0.0,
            whitespace_adicional_inversionistas_cop=0.0,
            yield_gap_total_no_capturado_cop=0.0,
            tasa_migracion_canibalizacion_supuesta=0.3,
            horizonte_outcome_observado_meses=9.9,
        )
