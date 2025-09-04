# Configure logging with thread info and UTF-8 encoding
import logging


log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s')

# Create file handler with UTF-8 encoding
file_handler = logging.FileHandler('pdf_processor.log', encoding='utf-8')
file_handler.setFormatter(log_formatter)

# Create console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, console_handler]
)
logger = logging.getLogger(__name__)