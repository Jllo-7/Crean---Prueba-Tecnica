"""Funciones de apoyo para medir qué tan bien funciona un modelo, y para
mostrar los números de plata de forma legible (por ejemplo, "$470M" en
vez de "470000000"). Estas funciones no saben nada de negocio -- no saben
qué es "whitespace" ni "adopción" -- las usan tanto `logic` como el
tablero, cada uno para lo que necesite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mide qué tan bien separa el modelo a los dos grupos (los que
    adoptan y los que no). Es una métrica clásica en el mundo bancario
    para evaluar modelos de este tipo -- cero significa que no separa
    nada, y valores más altos significan mejor separación."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def classification_report_summary(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Junta en un solo resumen las métricas que se usan para decidir si
    un modelo es bueno: qué tan bien acierta (AUC), qué tan bien separa
    (KS), y otra métrica de precisión adicional."""
    return {
        "auc": round(roc_auc_score(y_true, y_score), 4),
        "average_precision": round(average_precision_score(y_true, y_score), 4),
        "ks": round(ks_statistic(y_true, y_score), 4),
        "n": len(y_true),
        "tasa_positiva": round(float(np.mean(y_true)), 4),
    }


def lift_by_decile(y_true: np.ndarray, y_score: np.ndarray) -> pd.DataFrame:
    """Divide a los clientes en 10 grupos según qué tan alto les dio el
    modelo (el grupo 0 es el de mayor probabilidad), y compara qué tanto
    más seguido adoptan los del grupo top comparado con el promedio
    general. Sirve para responder "¿de verdad vale la pena priorizar a
    los que el modelo marca como más probables?"."""
    df = pd.DataFrame({"y": y_true, "score": y_score})
    df["decil"] = pd.qcut(df["score"].rank(method="first"), 10, labels=False)
    df["decil"] = 9 - df["decil"]  # 0 = el grupo con el score más alto
    base_rate = df["y"].mean()
    agg = df.groupby("decil").agg(n=("y", "size"), positivos=("y", "sum"), tasa=("y", "mean"))
    agg["lift"] = (agg["tasa"] / base_rate).round(2)
    return agg.reset_index().sort_values("decil")


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Comprueba si las probabilidades del modelo son confiables: agrupa
    a los clientes por la probabilidad que les dio el modelo, y compara
    esa probabilidad contra lo que realmente pasó en cada grupo. Si están
    bien calibradas, un grupo al que el modelo le puso "20% de
    probabilidad" debería tener, de verdad, cerca de un 20% de adopción."""
    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    agg = df.groupby("bin").agg(n=("y", "size"), p_predicho=("p", "mean"), tasa_observada=("y", "mean"))
    return agg.reset_index()


def format_cop(value: float) -> str:
    """Convierte un número de pesos en algo fácil de leer: por ejemplo,
    470,000,000 se muestra como "$470.0M" en vez del número completo."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "$0"
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000_000:
        return f"{sign}${value / 1_000_000_000:,.1f}B"
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:,.1f}M"
    if value >= 1_000:
        return f"{sign}${value / 1_000:,.0f}K"
    return f"{sign}${value:,.0f}"
