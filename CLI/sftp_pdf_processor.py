import os
import time
import json
import logging
import threading
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Set, Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Event
import signal
import sys
from CLI.Logger import *
from CLI.app_cli_adapter import AppToCLIAdapter

class SFTPPDFProcessor:
    def __init__(self,
                 sftp_server: str,
                 sftp_username: str,
                 sftp_password: str,
                 sftp_remote_input: str,
                 sftp_remote_output: str,
                 local_work_dir: str = "temp_input",
                 output_directory: str = "output",
                 min_age_seconds: int = 300,
                 poll_interval_seconds: int = 3600,
                 state_file: str = "processed_files.json",
                 max_retries: int = 3,
                 max_workers: int = 4,
                 processing_timeout: int = 300,
                 force_success: bool = False):
        """
        Initialize the SFTP-enabled PDF processor.

        Args:
            sftp_server: SFTP server in the format host:port
            sftp_username: Username for SFTP
            sftp_password: Password for SFTP
            sftp_remote_input: Remote input directory path
            sftp_remote_output: Remote output directory path
            local_work_dir: Local directory to temporarily store incoming PDFs
            output_directory: Local output directory for processed files
            min_age_seconds: Minimum age in seconds before processing a file
            poll_interval_seconds: How often to check for new files
            state_file: JSON file to store processing state
            max_retries: Max retry attempts for failed files
            max_workers: Max concurrent workers
            processing_timeout: Timeout for individual file processing
            force_success: Force all processing to succeed (for debugging)
        """
        # SFTP configuration
        self.sftp_server = sftp_server
        self.sftp_username = sftp_username
        self.sftp_password = sftp_password
        self.sftp_remote_input = sftp_remote_input
        self.sftp_remote_output = sftp_remote_output

        # Local working directories
        self.pdf_directory = Path(local_work_dir)
        self.output_directory = Path(output_directory)
        self.pdf_directory.mkdir(parents=True, exist_ok=True)
        self.output_directory.mkdir(parents=True, exist_ok=True)

        # Configuration
        self.min_age_seconds = min_age_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.state_file = state_file
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.processing_timeout = processing_timeout
        self.force_success = force_success

        logger.info("Initialized SFTP PDF processor:")
        logger.info("Debug Info:")
        logger.info(f"  Local input directory: {self.pdf_directory} (exists: {self.pdf_directory.exists()})")
        logger.info(f"  Local output directory: {self.output_directory} (exists: {self.output_directory.exists()})")
        logger.info(f"  Remote input dir: {self.sftp_remote_input}")
        logger.info(f"  Remote output dir: {self.sftp_remote_output}")
        logger.info(f"  SFTP server: {self.sftp_server}")
        logger.info(f"  Force success mode: {self.force_success}")

        # Thread-safe state tracking
        self.state_lock = Lock()
        self.processed_files: Set[str] = set()
        self.processed_file_data = {}
        self.failed_files: Dict[str, int] = {}
        self.processing_files: Set[str] = set()
        self.processing_stats = {
            'total_processed': 0,
            'total_failed': 0,
            'current_session_processed': 0,
            'current_session_failed': 0,
            'concurrent_processed': 0
        }

        # Load processing state from file
        self.load_state()

        # Thread control
        self.running = False
        self.stop_event = Event()
        self.executor = None

        # Signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self.app_cli_adapter = AppToCLIAdapter()