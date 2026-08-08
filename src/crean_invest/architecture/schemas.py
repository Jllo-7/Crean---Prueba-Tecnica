"""Piensa en este archivo como un "guardia de seguridad" entre los pasos
del proyecto: define exactamente qué forma debe tener cada tabla (qué
columnas, de qué tipo, con qué valores permitidos) y, si algo no cuadra,
lo frena ahí mismo con un mensaje claro.

¿Por qué hace falta esto? Porque si en algún momento cambia una fuente de
datos (por ejemplo, le cambian el nombre a una columna, o empieza a traer
un tipo de dato distinto), preferimos que el proyecto se detenga
inmediatamente con un error entendible, en vez de seguir corriendo y
entregar un resultado calculado con información mal leída sin que nadie
se dé cuenta.

Regla del proyecto: nada pasa de `pipeline` a `logic` sin pasar primero
por uno de estos chequeos.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

# Cómo debe verse la tabla de clientes después de limpiarla.
clientes_clean_schema = pa.DataFrameSchema(
    {
        "numero_id": pa.Column(int, unique=True),
        "grupo_edad": pa.Column(
            str, pa.Check.isin(["18-25", "26-35", "36-49", "50-65", "65+"])
        ),
        "desc_genero": pa.Column(str, nullable=True),
        "desc_segmento": pa.Column(
            str, pa.Check.isin(["personal", "plus", "preferencial"])
        ),
        "desc_tipo_de_vivienda": pa.Column(str, nullable=True),
        "tipo_vivienda_informado": pa.Column(bool),
        "ingresos_mensuales": pa.Column(float, pa.Check.ge(0), nullable=True),
        "total_egresos_mensuales": pa.Column(float, pa.Check.ge(0), nullable=True),
        "total_activos": pa.Column(float, pa.Check.ge(0), nullable=True),
        "total_pasivos": pa.Column(float, pa.Check.ge(0), nullable=True),
        "total_patrimonio": pa.Column(float, nullable=True),  # sí puede ser negativo (debe más de lo que tiene)
    },
    strict=False,  # se permiten columnas extra, como las de "_outlier_capped"
    coerce=True,
)

# Cómo debe verse cualquiera de las 5 tablas de saldo después de limpiarlas
# (todas comparten la misma forma: cliente, fecha, producto y saldo).
saldo_clean_schema = pa.DataFrameSchema(
    {
        "numero_id": pa.Column(int),
        "fecha": pa.Column(pd.Timestamp),
        "producto": pa.Column(str),
        "saldo": pa.Column(float),
    },
    coerce=True,
)

# Cómo debe verse la tabla del ingreso estimado por el banco.
estimador_ing_clean_schema = pa.DataFrameSchema(
    {
        "numero_id": pa.Column(int, unique=True),
        "producto": pa.Column(str),
        "estimador_ingreso": pa.Column(float, pa.Check.ge(0)),
    },
    coerce=True,
)

# La tabla final (una fila por cliente) cambia de columnas según la fecha
# de corte que se use, así que aquí solo se exige lo mínimo indispensable:
# que cada cliente aparezca una sola vez.
feature_panel_schema = pa.DataFrameSchema(
    {
        "numero_id": pa.Column(int, unique=True),
    },
    strict=False,
    coerce=False,
)


def validate_clientes_clean(df: pd.DataFrame) -> pd.DataFrame:
    return clientes_clean_schema.validate(df)


def validate_saldo_clean(df: pd.DataFrame) -> pd.DataFrame:
    return saldo_clean_schema.validate(df)


def validate_estimador_ing_clean(df: pd.DataFrame) -> pd.DataFrame:
    return estimador_ing_clean_schema.validate(df)


def validate_feature_panel(df: pd.DataFrame) -> pd.DataFrame:
    return feature_panel_schema.validate(df)
