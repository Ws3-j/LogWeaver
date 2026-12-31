"""Shared logger construction.

Replaces the per-class boilerplate that built a console + file handler in
every module. Calling :func:`get_logger` twice with the same name returns the
same logger without duplicating handlers.
"""
import logging
import sys

from config.paths import LOG_ROOT, SESSION

_FORMAT = "%(asctime)s - %(name)s - " + SESSION + " - %(levelname)s: %(message)s"


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Create or reuse a logger with console + optional file handlers.

    Args:
        name: Logger name.
        log_file: File name (placed under ``LOG_ROOT``). When ``None`` only
            the console handler is attached.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file:
        import os
        fh = logging.FileHandler(os.path.join(LOG_ROOT, log_file))
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
