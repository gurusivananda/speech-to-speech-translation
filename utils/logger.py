"""
utils/logger.py  —  Structured logging setup
"""
import logging
import sys
from pathlib import Path


def setup_logger(debug: bool = False, log_file: str = None):
    level = logging.DEBUG if debug else logging.INFO

    fmt = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
    datefmt = "%H:%M:%S"

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)

    # Quieten noisy third-party loggers
    for noisy in ["httpx", "httpcore", "urllib3", "transformers", "torch"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
