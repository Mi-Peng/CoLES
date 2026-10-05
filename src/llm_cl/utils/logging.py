import logging 
from datetime import datetime

logger = logging.getLogger(__name__)

class LoggingSession:
    def __init__(
        self,
        add_stream_handler,
        add_file_handler,
        filename,
        filemode, 
        verbosity=logging.INFO, 
        ignore_package={
            "httpx": logging.WARNING, 
            "urllib3": logging.WARNING
        }
    ):
        self.verbosity = verbosity
        self.add_stream_handler = add_stream_handler
        self.add_file_handler = add_file_handler
        self.filename = filename or f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
        self.filemode = filemode
        self.ignore_package = ignore_package

        self.handlers = []
        self.logger = logging.getLogger()

    def __enter__(self):
        self.logger.setLevel(self.verbosity)
        # ======== Mute the "ignore_package" logs which are too verbose ======== #
        for package, level in self.ignore_package.items():
            logging.getLogger(package).setLevel(level)

        # Stream Handler:
        if self.add_stream_handler:
            std_handler = logging.StreamHandler()
            std_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-8s [%(name)s:%(lineno)d] %(message)s",
                    datefmt="%Y-%m-%d_%H:%M:%S",
                )
            )
            self.logger.addHandler(std_handler)
            self.handlers.append(std_handler)
        
        # File Handler
        if self.add_file_handler:
            file_handler = logging.FileHandler(
                self.filename, mode=self.filemode, encoding="utf-8",
            )
            file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-8s [%(name)s:%(lineno)d] %(message)s",
                    datefmt="%Y-%m-%d_%H:%M:%S",
                )
            )
            self.logger.addHandler(file_handler)
            self.handlers.append(file_handler)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Clean up all handler created by LoggingSession
        for handler in self.handlers:
            handler.close()
            self.logger.removeHandler(handler)