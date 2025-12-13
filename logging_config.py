# Logging Configuration for Mining AI Service
"""
Centralized logging configuration with file and console output.
Includes structured JSON logging for production use.
"""

import logging
import logging.handlers
import os
import json
from datetime import datetime
from typing import Optional

# =============================================================================
# Configuration
# =============================================================================
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
LOG_FILE = os.path.join(LOG_DIR, "mining_ai.log")
ERROR_LOG_FILE = os.path.join(LOG_DIR, "errors.log")

# Create logs directory if it doesn't exist
os.makedirs(LOG_DIR, exist_ok=True)

# Log levels
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# =============================================================================
# Custom JSON Formatter
# =============================================================================
class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record):
        log_obj = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, "extra"):
            log_obj["extra"] = record.extra
        
        return json.dumps(log_obj, ensure_ascii=False)


# =============================================================================
# Logger Setup Functions
# =============================================================================
def setup_logger(
    name: str = "mining_ai",
    level: str = LOG_LEVEL,
    enable_file: bool = True,
    enable_console: bool = True
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        enable_file: Enable file logging
        enable_console: Enable console logging
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level, logging.INFO))
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Console Handler
    if enable_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(
            logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        )
        logger.addHandler(console_handler)
    
    # File Handler (rotating, max 10MB, keep 5 backups)
    if enable_file:
        file_handler = logging.handlers.RotatingFileHandler(
            LOG_FILE,
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
        )
        logger.addHandler(file_handler)
        
        # Separate error log file
        error_handler = logging.handlers.RotatingFileHandler(
            ERROR_LOG_FILE,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8"
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(JSONFormatter())
        logger.addHandler(error_handler)
    
    return logger


# =============================================================================
# Pre-configured Loggers
# =============================================================================
# Main application logger
app_logger = setup_logger("mining_ai")

# API logger
api_logger = setup_logger("mining_ai.api")

# RAG logger
rag_logger = setup_logger("mining_ai.rag")

# ML logger
ml_logger = setup_logger("mining_ai.ml")


# =============================================================================
# Logging Helper Functions
# =============================================================================
def log_api_request(
    endpoint: str,
    method: str,
    client_ip: str,
    status_code: int,
    duration_ms: float,
    error: Optional[str] = None
):
    """Log API request with structured data."""
    log_data = {
        "endpoint": endpoint,
        "method": method,
        "client_ip": client_ip,
        "status_code": status_code,
        "duration_ms": round(duration_ms, 2)
    }
    
    if error:
        log_data["error"] = error
        api_logger.error(f"API Request Failed: {json.dumps(log_data)}")
    else:
        api_logger.info(f"API Request: {json.dumps(log_data)}")


def log_rag_operation(operation: str, details: dict, success: bool = True):
    """Log RAG operations."""
    msg = f"RAG {operation}: {json.dumps(details)}"
    if success:
        rag_logger.info(msg)
    else:
        rag_logger.error(msg)


def log_ml_prediction(model: str, input_summary: str, duration_ms: float):
    """Log ML predictions."""
    ml_logger.info(f"ML Prediction | Model: {model} | Input: {input_summary} | Duration: {duration_ms:.2f}ms")


def log_error(message: str, exc_info: bool = True, extra: Optional[dict] = None):
    """Log error with exception info."""
    app_logger.error(message, exc_info=exc_info, extra=extra)


def log_warning(message: str):
    """Log warning message."""
    app_logger.warning(message)


def log_info(message: str):
    """Log info message."""
    app_logger.info(message)


def log_debug(message: str):
    """Log debug message."""
    app_logger.debug(message)


# =============================================================================
# Test
# =============================================================================
if __name__ == "__main__":
    print(f"Log directory: {LOG_DIR}")
    print(f"Main log file: {LOG_FILE}")
    print(f"Error log file: {ERROR_LOG_FILE}")
    
    # Test logging
    log_info("Test info message")
    log_warning("Test warning message")
    log_error("Test error message", exc_info=False)
    
    log_api_request("/api/ai/llm/recommend", "POST", "127.0.0.1", 200, 150.5)
    log_api_request("/api/ai/rag/chat", "POST", "127.0.0.1", 500, 50.0, "Database error")
    
    log_rag_operation("search", {"query": "test", "results": 5})
    log_ml_prediction("weather_classifier", "5 features", 25.3)
    
    print("\n✓ Logging test complete! Check logs/ directory.")
