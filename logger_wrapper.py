import logging
import os
import sys
from logging.handlers import RotatingFileHandler


def setup_logger(logger_name, log_file, log_level_env, backup_count=10, max_bytes=20000000):
    """Setup a logger with rotating file handler."""
    log_dir = os.getenv("LOG_DIRECTORY", "./")
    logger_file_path = os.path.join(str(log_dir), log_file)

    # Set log level based on environment variable
    log_level_dict = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    log_level = log_level_dict.get(log_level_env, logging.INFO)
    logging.basicConfig(
        filename=logger_file_path,
        filemode="a",
        format="[%(asctime)s] [%(levelname)s] [%(filename)s] [ %(lineno)s:%(funcName)5s()] %(message)s",
        datefmt="%Y-%b-%d %H:%M:%S",
    )
    # Initialize logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(log_level)
    logger.propagate = False

    # Prevent duplicate handlers when module is re-imported (e.g., uvicorn --reload).
    if logger.handlers:
        return logger, log_level

    # Create a rotating file handler
    handler = RotatingFileHandler(logger_file_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(filename)s] [ %(lineno)s:%(funcName)5s()] %(message)s",
            datefmt="%Y-%b-%d %H:%M:%S",
        )
    )

    # Stream Handler (for console logging with UTF-8 support)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(filename)s] [%(lineno)s:%(funcName)5s()] %(message)s",
            datefmt="%Y-%b-%d %H:%M:%S",
        )
    )

    console_handler.stream.reconfigure(encoding="utf-8")  # Ensure console output supports UTF-8


    # Add handlers to logger
    logger.addHandler(handler)
    logger.addHandler(console_handler)

    return logger, log_level


# Setup LOGGER
log_level_env = os.getenv("LOG_LEVEL", "INFO")
LOGGER, LOG_LEVEL = setup_logger("TOOLKIT_LOGGER", "tool_kit.log", log_level_env)
