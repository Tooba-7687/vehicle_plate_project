"""
Logging configuration for Vehicle Plate Detection project
"""
import logging
import os
from config import LOG_DIR, LOG_LEVEL, LOG_FORMAT

def setup_logger(name, log_file=None):
    """
    Setup logger with both file and console handlers
    
    Args:
        name (str): Logger name
        log_file (str): Optional log file path
    
    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL))
    
    # Create formatter
    formatter = logging.Formatter(LOG_FORMAT)
    console_handler.setFormatter(formatter)
    
    # Add console handler
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        log_path = os.path.join(LOG_DIR, log_file)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(getattr(logging, LOG_LEVEL))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Create main logger
logger = setup_logger('vehicle_plate_detection', 'app.log')
