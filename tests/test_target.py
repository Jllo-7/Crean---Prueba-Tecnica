"""Pruebas de la parte más delicada del proyecto: la definición de quién
cuenta como "adoptó de verdad". Se arma un mini-mundo de 4 clientes a
mano, con un resultado que ya sabemos de antemano (quién debería quedar
adentro, quién debería quedar afuera, quién adoptó y quién no), para
comprobar que la función hace exactamente lo que promete."""

import pandas as pd

from crean_invest.logic.target import build_training_table


def _mini_clean():
    clientes = pd.DataFrame(
        {
            "numero_id": [1, 2, 3, 4],
            "grupo_edad": ["18-25", "26-35", "36-49", "50-65"],
            "desc_genero": ["femenino", "masculino", "femenino", "masculino"],
            "desc_segmento": ["personal", "personal", "plus", "personal"],
            "desc_tipo_de_vivienda": [None, "PROPIA", None, "ARRENDADA"],
            "tipo_vivienda_informado": [False, True, False, True],
            "ingresos_mensuales": [2_000_000.0, 3_000_000.0, 5_000_000.0, 1_000_000.0],
            "total_egresos_mensuales": [500_000.0, 1_000_000.0, 1_000_000.0, 900_000.0],
            "total_activos": [0.0, 0.0, 0.0, 0.0],
            "total_pasivos": [0.0, 0.0, 0.0, 0.0],
            "total_patrimonio": [0.0, 0.0, 0.0, 0.0],
        }
    )

    def saldo_df(rows):
        return pd.DataFrame(rows, columns=["numero_id", "fecha", "producto", "saldo"]).assign(
            fecha=lambda d: pd.to_datetime(d["fecha"])
        )

    # Cliente 1: no tiene plata guardada en ningún lado -> nunca invierte.
    # Cliente 2: tiene bastante plata ociosa antes de la fecha de corte, y
    #            de verdad abre una Fiducuenta después -> debe contar como "sí adoptó".
    # Cliente 3: YA tenía un CDT antes de la fecha de corte -> no debería
    #            entrar a la lista de "candidatos a adoptar" (ya invierte).
    # Cliente 4: tiene algo de plata, pero no llega a invertir en la ventana de tiempo que miramos.
    aho_cte = saldo_df(
        [
            [2, "2025-07-01", "CUENTA DE AHORRO", 20_000_000.0],
            [4, "2025-07-01", "CUENTA DE AHORRO", 3_000_000.0],
        ]
    )
    bolsillos = saldo_df([])
    fiducuenta = saldo_df(
        [
            [2, "2025-11-01", "FIDUCUENTA", 15_000_000.0],
        ]
    )
    inv_virtual_cdt = saldo_df(
        [
            [3, "2025-07-01", "CDT", 50_000_000.0],
        ]
    )
    invesbot = saldo_df([])
    estimador_ing = pd.DataFrame(
        {"numero_id": [1, 2, 3, 4], "producto": ["ESTIMADOR INGRESO"] * 4, "estimador_ingreso": [1e6] * 4}
    )

    return {
        "clientes": clientes,
        "aho_cte": aho_cte,
        "bolsillos": bolsillos,
        "fiducuenta": fiducuenta,
        "inv_virtual_cdt": inv_virtual_cdt,
        "invesbot": invesbot,
        "estimador_ing": estimador_ing,
    }


def test_build_training_table_excludes_existing_investors():
    clean = _mini_clean()
    table = build_training_table(clean, cutoff="2025-09-01", outcome_end="2026-01-01")
    # el cliente 3 ya invertía antes del corte -> no debería aparecer aquí
    assert 3 not in table["numero_id"].values
    assert set(table["numero_id"]) == {1, 2, 4}


def test_build_training_table_labels_real_transition_correctly():
    clean = _mini_clean()
    table = build_training_table(clean, cutoff="2025-09-01", outcome_end="2026-01-01")
    row2 = table.set_index("numero_id").loc[2]
    row1 = table.set_index("numero_id").loc[1]
    row4 = table.set_index("numero_id").loc[4]

    assert row2["adopto"] == True  # noqa: E712
    assert row2["monto_adoptado"] == 15_000_000.0
    assert row1["adopto"] == False  # noqa: E712
    assert row4["adopto"] == False  # noqa: E712


def test_whitespace_and_yield_gap_are_nonnegative_and_zero_when_no_liquidity():
    clean = _mini_clean()
    table = build_training_table(clean, cutoff="2025-09-01", outcome_end="2026-01-01")
    assert (table["whitespace_nuevo"] >= 0).all()
    assert (table["yield_gap_anual"] >= 0).all()
    # el cliente 1 no tiene ninguna plata guardada -> no le queda nada disponible para invertir
    assert table.set_index("numero_id").loc[1, "whitespace_nuevo"] == 0.0
    # el cliente 2 tiene 20 millones ahorrados y un colchón de solo 3 millones -> sí le sobra algo
    assert table.set_index("numero_id").loc[2, "whitespace_nuevo"] > 0
