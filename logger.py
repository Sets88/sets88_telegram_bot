import logging
import os
from logging.handlers import RotatingFileHandler


# A directory, because a single file mounted to docker can't be renamed
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'log.txt')
MAX_LOG_SIZE = 5 * 1024 * 1024
LOG_BACKUPS = 5


def create_logger(name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    fh = RotatingFileHandler(LOG_PATH, maxBytes=MAX_LOG_SIZE, backupCount=LOG_BACKUPS, encoding='utf-8', delay=True)
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


logger = create_logger('bot')
