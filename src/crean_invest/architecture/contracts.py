"""Estos son los "formularios oficiales" con los que este proyecto le
entrega resultados a otras partes del banco (el canal comercial, el
tablero, el monitoreo). Cada clase de aquí define exactamente qué campos
trae la salida final, de qué tipo, y dentro de qué rango tiene sentido.

La diferencia con `schemas.py`: aquellos vigilan los datos INTERNOS
mientras se procesan; estos vigilan el resultado FINAL que sale del
proyecto hacia afuera. Si algún día se necesita agregar o quitar un campo
de la salida, es un cambio que hay que avisarle a quien consuma esa
información — no es un detalle interno cualquiera.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, field_validator


class ClientScore(BaseModel):
    """La ficha de un cliente que todavía no invierte: qué tan probable es
    que empiece a invertir, y cuánto se espera que invierta. Esto es lo
    que usaría el equipo comercial para decidir a quién contactar."""

    numero_id: int
    fecha_scoring: date
    segmento: str
    grupo_edad: str
    p_adopcion: float = Field(ge=0, le=1)
    monto_esperado_si_adopta_cop: float = Field(ge=0)
    valor_esperado_cop: float = Field(ge=0)
    whitespace_nuevo_cop: float = Field(ge=0)
    yield_gap_anual_cop: float = Field(ge=0)
    decil_prioridad: int = Field(ge=1, le=10)

    @field_validator("valor_esperado_cop")
    @classmethod
    def _valor_esperado_consistente(cls, v, info):
        # Chequeo de sentido común: el "valor esperado" siempre debe ser
        # probabilidad × monto. Si algún día alguien cambia el cálculo en
        # otro lado del código y se rompe esa relación, mejor que truene
        # aquí con un mensaje claro, y no que quede un número raro dando
        # vueltas por el tablero sin que nadie note el error.
        p = info.data.get("p_adopcion")
        monto = info.data.get("monto_esperado_si_adopta_cop")
        if p is not None and monto is not None:
            expected = p * monto
            if abs(v - expected) > max(1.0, expected * 0.01):
                raise ValueError(
                    f"valor_esperado_cop ({v}) no coincide con p_adopcion*monto ({expected})"
                )
        return v


class OpportunitySizing(BaseModel):
    """El resumen del tamaño del negocio: cuántos clientes, cuánta plata
    nueva, cuánta plata migrada de otros productos. Esto es lo que
    responde directamente la pregunta de "cuál es la oportunidad"."""

    fecha_corte: date
    n_clientes_no_inversionistas: int = Field(ge=0)
    n_clientes_ya_inversionistas: int = Field(ge=0)
    clientes_priorizados_esperados: float = Field(ge=0)
    dinero_nuevo_esperado_cop: float = Field(ge=0)
    dinero_nuevo_p10_cop: float = Field(ge=0)
    dinero_nuevo_p50_cop: float = Field(ge=0)
    dinero_nuevo_p90_cop: float = Field(ge=0)
    dinero_canibalizado_esperado_cop: float = Field(ge=0)
    whitespace_adicional_inversionistas_cop: float = Field(ge=0)
    yield_gap_total_no_capturado_cop: float = Field(ge=0)
    tasa_migracion_canibalizacion_supuesta: float = Field(ge=0, le=1)
    horizonte_outcome_observado_meses: float = Field(
        gt=0,
        description="Cuántos meses reales se pudieron comprobar contra los 12 meses que pidió el negocio (una limitación real, no oculta)",
    )


class ModelHealthReport(BaseModel):
    """El "chequeo médico" del modelo: se llena periódicamente para saber
    si sigue funcionando bien o si ya toca entrenarlo de nuevo."""

    fecha_evaluacion: date
    modelo: str
    auc: float = Field(ge=0, le=1)
    ks: float = Field(ge=0, le=1)
    tasa_adopcion_observada: float = Field(ge=0, le=1)
    tasa_adopcion_esperada: float = Field(ge=0, le=1)
    drift_psi_features: float = Field(ge=0)
    requiere_reentrenamiento: bool
