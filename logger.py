import logging
import os
from logging.handlers import RotatingFileHandler

LOG_FILE = os.getenv("LOG_FILE", "data/app.log")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_TO_FILE = os.getenv("LOG_TO_FILE", "false").lower() == "true"

def get_logger(name: str):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(LOG_LEVEL)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File handler
        if LOG_TO_FILE:
            os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
            fh = RotatingFileHandler(LOG_FILE, maxBytes=1024*1024*5, backupCount=5)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            
    return logger
