"""Configura los mensajes que se imprimen en pantalla mientras corre el
proceso (por ejemplo, "1/7 Ingesta + limpieza"), para que todos se vean
con el mismo formato en cualquier parte del proyecto."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
