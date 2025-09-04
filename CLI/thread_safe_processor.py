#!/usr/bin/env python3
"""
Multi-Worker PDF Processing Cron Simulator

This program polls a directory for PDF files every hour, processes them
concurrently using multiple workers when they're old enough, maintains 
a thread-safe list of processed files, and retries failed processing attempts.
"""

import os
import posixpath
import time
import json
import paramiko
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

class ThreadSafePDFProcessor:
    def __init__(self, 
                 pdf_directory: str, 
                 output_directory: str = "output",
                 min_age_seconds: int = 300,
                 poll_interval_seconds: int = 3600,
                 state_file: str = "processed_files.json",
                 max_retries: int = 3,
                 max_workers: int = 4,
                 processing_timeout: int = 300,
                 force_success: bool = False,
                 sftp_server: str = None,
                 sftp_username: str = None,
                 sftp_password: str = None,
                 sftp_remote_input: str = None,
                 sftp_remote_output: str = None,
                 return_master_zip = False):
        """
        Initialize the multi-worker PDF processor.

        Args:
            pdf_directory: Directory to monitor for PDF files (local temp if SFTP is enabled)
            output_directory: Directory to copy successfully processed files
            min_age_seconds: Minimum age in seconds before processing a file
            poll_interval_seconds: How often to check for new files (default: 1 hour)
            state_file: JSON file to store processing state
            max_retries: Maximum number of retry attempts for failed files
            max_workers: Maximum number of concurrent workers
            processing_timeout: Timeout for individual file processing (seconds)
            force_success: Force all processing to succeed (for debugging)
            sftp_enabled: Set to True to enable SFTP mode
            sftp_server: SFTP server in format host:port
            sftp_username: SFTP login username
            sftp_password: SFTP login password
            sftp_remote_input: Remote input directory path on SFTP server
            sftp_remote_output: Remote output directory path on SFTP server
        """
        # Local directories
        self.pdf_directory = Path(pdf_directory)
        self.output_directory = Path(output_directory)
        self.pdf_directory.mkdir(parents=True, exist_ok=True)
        self.output_directory.mkdir(parents=True, exist_ok=True)

        # General config
        self.min_age_seconds = min_age_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.state_file = state_file
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.processing_timeout = processing_timeout
        self.force_success = force_success
        self.return_master_zip = return_master_zip
        self.downloaded_files = []

        # SFTP config
        self.sftp_enabled = sftp_server and sftp_username and sftp_password and sftp_remote_input and sftp_remote_output
        self.sftp_server = sftp_server
        self.sftp_username = sftp_username
        self.sftp_password = sftp_password
        self.sftp_remote_input = sftp_remote_input
        self.sftp_remote_output = sftp_remote_output

        logger.info(f"Initialized PDF processor:")
        logger.info(f"  Input directory: {self.pdf_directory} (exists: {self.pdf_directory.exists()})")
        logger.info(f"  Output directory: {self.output_directory} (exists: {self.output_directory.exists()})")
        logger.info(f"  Force success mode: {self.force_success}")
        if self.sftp_enabled:
            logger.info("  SFTP Mode: ENABLED")
            logger.info(f"    Server: {self.sftp_server}")
            logger.info(f"    Remote input: {self.sftp_remote_input}")
            logger.info(f"    Remote output: {self.sftp_remote_output}")
            try:
                if not self.sftp_server or ":" not in self.sftp_server:
                    raise ValueError("SFTP server must be in the format 'host:port'")
                if not all([self.sftp_username, self.sftp_password, self.sftp_remote_input]):
                    raise ValueError("SFTP credentials and remote input directory must be provided")

                print(f"Validating SFTP connection to {self.sftp_server}...")
                host, port = self.sftp_server.split(":")
                port = int(port)

                transport = paramiko.Transport((host, port))
                transport.connect(username=self.sftp_username, password=self.sftp_password)
                sftp = paramiko.SFTPClient.from_transport(transport)

                # Check if remote input folder exists
                try:
                    sftp.chdir(self.sftp_remote_input)
                except IOError:
                    raise ValueError(f"Remote input directory '{self.sftp_remote_input}' not found on server.")

                logger.info(f"Verified SFTP connection and remote directory: {self.sftp_remote_input}")
                sftp.close()
                transport.close()

            except Exception as e:
                logger.error(f"SFTP validation failed: {e}")
                raise RuntimeError(f"SFTP initialization failed: {e}")
        else:
            logger.info("  SFTP Mode: DISABLED")

        # Thread-safe state tracking
        self.state_lock = Lock()
        self.processed_files: Set[str] = set()
        self.processed_file_data = {}
        self.failed_files: Dict[str, int] = {}
        self.processing_files: Set[str] = set()
        self.continuously_failed_files: Set[str] = set()
        self.processed_files_in_session: Set[str] = set()
        self.processing_stats = {
            'total_processed': 0,
            'total_failed': 0,
            'current_session_processed': 0,
            'current_session_failed': 0,
            'concurrent_processed': 0
        }

        # Load state from disk
        self.load_state()

        # Threading
        self.running = False
        self.stop_event = Event()
        self.executor = None

        # Signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        # Adapter for CLI log streaming or status
        self.app_cli_adapter = AppToCLIAdapter()
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.stop()
        
    def load_state(self):
        """Load processing state from JSON file."""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    state = json.load(f)
                    self.processed_files = set(state.get('processed_files', []))
                    self.processed_file_data = {}
                    self.failed_files = state.get('failed_files', {})
                    self.processing_stats.update(state.get('stats', {}))
                    # Clear any stale processing_files from previous runs
                    self.processing_files = set()
                logger.info(f"Loaded state: {len(self.processed_files)} processed files, "
                           f"{len(self.failed_files)} failed files")
        except Exception as e:
            logger.error(f"Error loading state file: {e}")
            
    def save_state(self):
        """Save processing state to JSON file (thread-safe)."""
        try:
            with self.state_lock:
                state = {
                    'processed_files': list(self.processed_files),
                    'failed_files': self.failed_files,
                    'stats': self.processing_stats.copy(),
                    'last_updated': datetime.now().isoformat(),
                    'max_workers': self.max_workers
                }
            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving state file: {e}")
            
    def is_file_ready_for_processing(self, file_path: Path) -> bool:
        """
        Check if file is old enough to be processed.
        
        Args:
            file_path: Path to the file
            
        Returns:
            True if file is ready for processing
        """
        try:
            file_creation_time = file_path.stat().st_ctime
            current_time = time.time()
            age_seconds = current_time - file_creation_time
            
            # Add SFTP command check: if this is an SFTP mode, always ready (skip age check)
            if getattr(self, "sftp_enabled", False):
                is_ready = True
            else:
                is_ready = (age_seconds >= self.min_age_seconds)
            
            # Enhanced logging for debugging
            creation_dt = datetime.fromtimestamp(file_creation_time)
            current_dt = datetime.fromtimestamp(current_time)
            
            if not is_ready:
                remaining_time = self.min_age_seconds - age_seconds
                logger.info(f"File {file_path.name} not ready: age={age_seconds:.0f}s, "
                           f"required={self.min_age_seconds}s, needs {remaining_time:.0f}s more "
                           f"(created: {creation_dt.strftime('%Y-%m-%d %H:%M:%S')})")
            else:
                logger.info(f"File {file_path.name} ready for processing: age={age_seconds:.0f}s "
                           f"(created: {creation_dt.strftime('%Y-%m-%d %H:%M:%S')})")
                
            return is_ready
            
        except Exception as e:
            logger.error(f"Error checking file age for {file_path}: {e}")
            return False
            
    def perform_cli_pdf_processing(self, file_path: Path) -> bool:
        try:
            worker_id = threading.current_thread().name
            logger.info(f"[Worker-{worker_id}] Starting to process PDF: {file_path.name}")
            logger.info(f"[Worker-{worker_id}] Input file path: {file_path}")
            logger.info(f"[Worker-{worker_id}] Output directory: {self.output_directory}")
            
            # Check if input file exists and is readable
            if not file_path.exists():
                logger.error(f"[Worker-{worker_id}] Input file does not exist: {file_path}")
                return False
                
            if not file_path.is_file():
                logger.error(f"[Worker-{worker_id}] Input path is not a file: {file_path}")
                return False
                
            # Check if output directory exists and is writable
            if not self.output_directory.exists():
                logger.warning(f"[Worker-{worker_id}] Output directory does not exist, creating: {self.output_directory}")
                self.output_directory.mkdir(parents=True, exist_ok=True)
                
            if not self.output_directory.is_dir():
                logger.error(f"[Worker-{worker_id}] Output path is not a directory: {self.output_directory}")
                return False
                
            # Test write permissions
            test_file = self.output_directory / f"test_write_{worker_id}.tmp"
            try:
                test_file.write_text("test")
                test_file.unlink()
                logger.debug(f"[Worker-{worker_id}] Output directory is writable")
            except Exception as perm_error:
                logger.error(f"[Worker-{worker_id}] Cannot write to output directory: {perm_error}")
                return False

            logger.info(f"[Worker-{worker_id}] Processing simulation result: SUCCESS (always succeed mode)")

            try:
                output_file_path = self.output_directory / file_path.name
                logger.info(f"[Worker-{worker_id}] Attempting to copy to: {output_file_path}")

                # Handle duplicate filenames by adding a counter
                counter = 1
                original_output_path = output_file_path
                while output_file_path.exists():
                    name_stem = original_output_path.stem
                    suffix = original_output_path.suffix
                    output_file_path = self.output_directory / f"{name_stem}_{counter}{suffix}"
                    counter += 1
                    logger.info(f"[Worker-{worker_id}] File exists, trying: {output_file_path}")
                
                # Use the new helper function to copy and verify the file
                if self.perform_operation_on_file(file_path, output_file_path, worker_id):
                    return True
                else:
                    return False
                
            except Exception as copy_error:
                logger.error(f"[Worker-{worker_id}] Failed to copy processed file {file_path.name} "
                            f"to output directory: {copy_error}")
                logger.error(f"[Worker-{worker_id}] Copy error details: {type(copy_error).__name__}: {str(copy_error)}")
                return False

        except Exception as e:
            worker_id = threading.current_thread().name
            logger.error(f"[Worker-{worker_id}] Error processing {file_path.name}: {e}")
            logger.error(f"[Worker-{worker_id}] Error details: {type(e).__name__}: {str(e)}")
            return False

    def perform_operation_on_file(self, src_path, dest_path, worker_id):
        try:
            self.copy_file_with_logging(src_path, dest_path, logger, worker_id)
            return True
        except Exception as e:
            logger.error(f"[Worker-{worker_id}] Exception during file copy: {e}")
            return False
    
    def copy_file_with_logging(self, src_path, dest_path, logger, worker_id):
        logger.info(f"[Worker-{worker_id}] Begin processing")
        adapter = AppToCLIAdapter()
        new_file_data = adapter.run_pdf_pipeline(src_path)
        self.add_data_to_pocessed_files(new_file_data)
        logger.info(f"[Worker-{worker_id}] done processing file name: {new_file_data['original_file_name']}")

    def should_download_file(self, filename, remote_mtime):
        """
        Check if a remote SFTP file should be downloaded based on eligibility criteria:
        - Not currently being processed
        - Old enough (remote mtime)
        - Always download regardless of retry count (retry logic handled after download)
        """
        with self.state_lock:
            # Check if currently being processed
            if filename in self.processing_files:
                logger.info(f"Skipping {filename}: currently being processed by another worker")
                return False
        age_seconds = time.time() - remote_mtime
        if age_seconds < self.min_age_seconds:
            logger.info(f"Skipping {filename}: not old enough (age={age_seconds:.0f}s, required={self.min_age_seconds}s) (SFTP check)")
            return False
        return True

    def download_from_sftp(self):
        """
        Downloads only eligible files from the remote SFTP input directory to the local input directory.
        After a successful, size-verified download, deletes the remote file.
        """
        try:
            host, port = self.sftp_server.split(":")
            port = int(port)

            transport = paramiko.Transport((host, port))
            transport.connect(username=self.sftp_username, password=self.sftp_password)
            sftp = paramiko.SFTPClient.from_transport(transport)

            logger.info(f"Connected to SFTP server {host}:{port}")

            # Check if remote input folder exists
            try:
                sftp.chdir(self.sftp_remote_input)
            except IOError:
                logger.error(f"Remote input directory '{self.sftp_remote_input}' does not exist on SFTP server.")
                sftp.close()
                transport.close()
                return

            logger.info(f"Checking files in {self.sftp_remote_input} for eligibility...")
            os.makedirs(self.pdf_directory, exist_ok=True)

            files = sftp.listdir_attr()  # Get file attributes (including mtime, size, etc.)
            if not files:
                logger.warning(f"No files found in remote directory: {self.sftp_remote_input}")

            self.downloaded_files = []
            for file_attr in files:
                filename = file_attr.filename
                remote_file_path = f"{self.sftp_remote_input}/{filename}"
                local_file_path = os.path.join(self.pdf_directory, filename)
                remote_mtime = file_attr.st_mtime

                # Use should_download_file to check eligibility
                if not self.should_download_file(filename, remote_mtime):
                    continue

                try:
                    sftp.get(remote_file_path, local_file_path)

                    self.downloaded_files.append(filename)
                    logger.info(f"Downloaded: {filename}")

                    # Preserve remote modified time locally
                    os.utime(local_file_path, (remote_mtime, remote_mtime))

                    # # Verify size consistency before deleting remote
                    # local_size = os.path.getsize(local_file_path)
                    # remote_size = file_attr.st_size
                    # if remote_size != local_size:
                    #     logger.warning(
                    #         f"Size mismatch for {filename}: remote={remote_size}, local={local_size}. "
                    #         "Remote file will NOT be deleted."
                    #     )
                    #     continue

                    # # If sizes match, delete remote file
                    # try:
                    #     sftp.remove(remote_file_path)
                    #     logger.info(f"Deleted remote file after verified download: {filename}")
                    # except Exception as del_err:
                    #     logger.error(f"Failed to delete remote file {filename}: {del_err}")

                except Exception as e:
                    logger.error(f"Failed to download {filename}: {e}")

            sftp.close()
            transport.close()
            logger.info("SFTP download (and conditional cleanup) complete.")

        except Exception as e:
            logger.error(f"Error during SFTP download: {e}")

    def upload_to_sftp(self, sftp, zip_data_dict: dict, csv_bytes: bytes, master_zip_data: bytes = None, upload_cumalative_csv = False):
        """
        Uploads:
        - Each individual zip file
        - The cumulative CSV
        - Optionally, the master zip
        
        directly to the remote SFTP server.

        Args:
            sftp: Active SFTP connection (connection management handled by caller)
            zip_data_dict (dict): {name: zip_bytes}
            csv_bytes (bytes): The cumulative CSV as bytes
            master_zip_data (bytes, optional): The master zip file as bytes
        """
        try:
            # Ensure remote output directory exists or create it
            try:
                sftp.chdir(self.sftp_remote_output)
            except IOError:
                logger.info(f"Remote output directory '{self.sftp_remote_output}' not found. Creating it.")
                sftp.mkdir(self.sftp_remote_output)
                sftp.chdir(self.sftp_remote_output)

            # Upload individual zip files
            for zip_name, zip_bytes in zip_data_dict.items():
                if not zip_name.lower().endswith(".zip"):
                    zip_name = f"{os.path.splitext(zip_name)[0]}.zip"
                remote_path = posixpath.join(self.sftp_remote_output, zip_name)
                logger.info(f"Uploading individual zip: {zip_name} → {remote_path}")
                with sftp.file(remote_path, "wb") as f:
                    f.write(zip_bytes)

            # Upload cumulative CSV with timestamped filename
            if upload_cumalative_csv:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_filename = f"{timestamp}_bookmarks_cumulative.csv"
                remote_csv_path = posixpath.join(self.sftp_remote_output, csv_filename)
                logger.info(f"Uploading cumulative CSV: {csv_filename} → {remote_csv_path}")
                with sftp.file(remote_csv_path, "wb") as f:
                    f.write(csv_bytes)

            # Optionally upload the master zip
            if master_zip_data:
                master_zip_filename = f"master_package_{timestamp}.zip"
                remote_master_path = posixpath.join(self.sftp_remote_output, master_zip_filename)
                logger.info(f"Uploading master zip: {master_zip_filename} → {remote_master_path}")
                with sftp.file(remote_master_path, "wb") as f:
                    f.write(master_zip_data)

            logger.info("All uploads to SFTP completed.")
            logger.info("Removing processed files from queue...")
            
            logger.info("Removed processed files from remote queue directory.")

        except Exception as e:
            logger.error(f"Failed to upload to SFTP: {e}")


    def get_pdf_files(self) -> List[Path]:
        """Get all PDF files in the directory."""
        try:
            # Use a dictionary to avoid duplicates based on filename
            unique_files = {}
            
            # Add files matching *.pdf pattern
            for file_path in self.pdf_directory.glob("*.pdf"):
                unique_files[file_path.name] = file_path
            
            # Add files matching *.PDF pattern (only adds new ones due to dict key)
            for file_path in self.pdf_directory.glob("*.PDF"):
                unique_files[file_path.name] = file_path
            
            # Convert back to sorted list
            sorted_files = sorted(unique_files.values())
            
            logger.info(f"Found {len(sorted_files)} unique PDF files in {self.pdf_directory}")
            if sorted_files:
                logger.info(f"PDF files found: {[f.name for f in sorted_files]}")
                # logger.debug(f"Deduplication removed {len(list(self.pdf_directory.glob('*.pdf'))) + len(list(self.pdf_directory.glob('*.PDF'))) - len(sorted_files)} duplicates")
            else:
                logger.warning(f"No PDF files found in directory: {self.pdf_directory}")
                # Check if directory exists and list all files for debugging
                if self.pdf_directory.exists():
                    all_files = list(self.pdf_directory.iterdir())
                    logger.info(f"Directory contains {len(all_files)} total files: {[f.name for f in all_files[:10]]}")
                else:
                    logger.error(f"Directory does not exist: {self.pdf_directory}")
                    
            return sorted_files
        except Exception as e:
            logger.error(f"Error scanning PDF directory: {e}")
            return []
            
    def should_process_file(self, file_path: Path) -> bool:
        """
        Check if a file should be processed (thread-safe).
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            True if file should be processed
        """
        filename = file_path.name
        
        with self.state_lock:
                
            # Check if currently being processed
            if filename in self.processing_files:
                logger.info(f"Skipping {filename}: currently being processed by another worker")
                return False
                
            # Check retry count - but allow processing if file exists locally
                
        # Check if file is ready for processing (this will log age details)
        if not self.is_file_ready_for_processing(file_path):
            return False
            
        logger.info(f"File {filename} is eligible for processing")
        return True
        
    def should_process_file_worker_check(self, file_path: Path) -> bool:
        """
        Check if a file should be processed (worker version - skips "currently processing" check).
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            True if file should be processed
        """
        filename = file_path.name
                
        # Check if file is ready for processing (this will log age details)
        if not self.is_file_ready_for_processing(file_path):
            return False
            
        logger.info(f"Worker check: File {filename} is still eligible for processing")
        return True
        
    def mark_file_processing(self, filename: str) -> bool:
        """
        Mark a file as being processed (thread-safe).
        
        Args:
            filename: Name of the file
            
        Returns:
            True if successfully marked, False if already being processed
        """
        with self.state_lock:
            if filename in self.processing_files:
                return False
            self.processing_files.add(filename)
            return True
            
    def process_file_worker(self, file_path: Path) -> Dict:
        """
        Worker function to process a single PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary with processing results
        """
        filename = file_path.name
        worker_id = threading.current_thread().name
        
        logger.info(f"WORKER {worker_id}: Starting work on {filename}")
        
        # Try to mark file as being processed
        if not self.mark_file_processing(filename):
            logger.info(f"WORKER {worker_id}: File {filename} already being processed")
            return {
                'filename': filename,
                'success': False,
                'reason': 'already_processing',
                'worker_id': worker_id
            }
            
        try:
            # Double-check if we should process (in case state changed)
            # Use worker-specific check that doesn't include "currently processing" check
            if not self.should_process_file_worker_check(file_path):
                logger.info(f"WORKER {worker_id}: File {filename} no longer eligible")
                return {
                    'filename': filename,
                    'success': False,
                    'reason': 'should_not_process',
                    'worker_id': worker_id
                }
                
            logger.info(f"WORKER {worker_id}: About to call cli_pdf_processing for {filename}")
            
            # Attempt processing
            success = self.perform_cli_pdf_processing(file_path)
            
            logger.info(f"WORKER {worker_id}: simulate_cli_pdf_processing returned {success} for {filename}")
            
            # Update state based on result
            with self.state_lock:
                self.processing_files.discard(filename)
                
                if success:
                    # Mark as processed
                    self.processed_files.add(filename)
                    self.processed_files_in_session.add(filename)
                    # Remove from failed files if it was there
                    self.failed_files.pop(filename, None)
                    self.processing_stats['total_processed'] += 1
                    self.processing_stats['current_session_processed'] += 1
                    self.processing_stats['concurrent_processed'] += 1
                    
                else:
                    # Increment retry count
                    retry_count = self.failed_files.get(filename, 0)
                    new_retry_count = retry_count + 1
                    self.failed_files[filename] = new_retry_count
                    self.processing_stats['total_failed'] += 1
                    self.processing_stats['current_session_failed'] += 1
                    
                    # If max retries exceeded, mark as continuously failed and delete local file
                    if new_retry_count >= self.max_retries:
                        logger.warning(f"File {filename} exceeded max retries ({new_retry_count}/{self.max_retries}). Marking as continuously failed and deleting local file.")
                        # Remove from failed_files dict and add to continuously_failed_files
                        self.failed_files.pop(filename, None)
                        self.continuously_failed_files.add(filename)
                        try:
                            if file_path.exists():
                                file_path.unlink()
                                logger.info(f"Deleted local file after max retries: {filename}")
                        except Exception as del_err:
                            logger.error(f"Failed to delete local file {filename}: {del_err}")
                    
            return {
                'filename': filename,
                'success': success,
                'reason': 'processed',
                'worker_id': worker_id
            }
            
        except Exception as e:
            # Ensure file is removed from processing set
            with self.state_lock:
                self.processing_files.discard(filename)
                
            logger.error(f"WORKER {worker_id}: Unexpected error processing {filename}: {e}")
            return {
                'filename': filename,
                'success': False,
                'reason': f'error: {e}',
                'worker_id': worker_id
            }
            
    def get_eligible_files(self) -> List[Path]:
        """Get all files eligible for processing."""
        pdf_files = self.get_pdf_files()
        eligible_files = []
        
        logger.info(f"Checking eligibility of {len(pdf_files)} PDF files...")
        
        for file_path in pdf_files:
            if self.should_process_file(file_path):
                eligible_files.append(file_path)
                
        logger.info(f"Eligible files for processing: {len(eligible_files)} out of {len(pdf_files)}")
        if eligible_files:
            logger.info(f"Will process: {[f.name for f in eligible_files]}")
        else:
            logger.warning("No eligible files found for processing!")
            
        return eligible_files
        
    def process_all_files(self):
        """Process all eligible PDF files using multiple workers."""
        logger.info("=" * 50)
        logger.info("STARTING MULTI-WORKER PDF PROCESSING SCAN")
        logger.info("=" * 50)
        
        # Reset session-specific sets for new processing cycle
        with self.state_lock:
            self.continuously_failed_files.clear()
            self.processed_files_in_session.clear()

        # Check if SFTP mode is enabled
        if self.sftp_enabled:
            logger.info("SFTP mode enabled, downloading files from remote input directory...")
            self.download_from_sftp()
            logger.info("Download complete, proceeding with local processing...")
        
        # Step 1: Get PDF files
        logger.info("STEP 1: Discovering PDF files...")
        pdf_files = self.get_pdf_files()
        
        # Always clean up non-PDF files regardless of whether PDF files are found
        self.delete_non_pdf_files()
        
        if not pdf_files:
            logger.warning("STEP 1 RESULT: No PDF files found - stopping here")
            return
        
        logger.info(f"STEP 1 RESULT: Found {len(pdf_files)} PDF files")
        for i, pdf_file in enumerate(pdf_files, 1):
            logger.info(f"  {i}. {pdf_file.name} ({pdf_file.stat().st_size} bytes)")
        
        # Step 2: Check eligibility  
        logger.info("STEP 2: Checking file eligibility...")
        eligible_files = []
        
        for file_path in pdf_files:
            logger.info(f"CHECKING: {file_path.name}")
            if self.should_process_file(file_path):
                eligible_files.append(file_path)
                logger.info(f"  -> ELIGIBLE: {file_path.name}")
            else:
                logger.info(f"  -> SKIPPED: {file_path.name}")
        
        if not eligible_files:
            logger.warning("STEP 2 RESULT: No eligible files found for processing - stopping here")
            logger.info("Check reasons above for why files were skipped")
            return
            
        logger.info(f"STEP 2 RESULT: {len(eligible_files)} eligible files")
        for i, file_path in enumerate(eligible_files, 1):
            logger.info(f"  {i}. {file_path.name} - WILL PROCESS")
        
        # Step 3: Start processing
        logger.info(f"STEP 3: Starting processing with {self.max_workers} workers")
        logger.info("=" * 50)
        logger.info("")
        
        processed_count = 0
        failed_count = 0
        skipped_count = 0
        
        # Create thread pool and submit all tasks
        with ThreadPoolExecutor(max_workers=self.max_workers, 
                              thread_name_prefix="PDFWorker") as executor:
            self.executor = executor
            
            # Submit all files for processing
            future_to_file = {
                executor.submit(self.process_file_worker, file_path): file_path 
                for file_path in eligible_files
            }
            
            logger.info(f"SUBMITTED {len(future_to_file)} files to worker pool")
            
            # Process completed tasks
            for future in as_completed(future_to_file):
                if self.stop_event.is_set():
                    logger.info("Stop event received, cancelling remaining tasks")
                    # Cancel remaining futures
                    for f in future_to_file:
                        if not f.done():
                            f.cancel()
                    break
                    
                file_path = future_to_file[future]
                try:
                    result = future.result(timeout=10)  # Timeout for getting result
                    
                    if result['success']:
                        processed_count += 1
                        logger.info(f"[OK] [{result['worker_id']}] Completed: {result['filename']}")
                    elif result['reason'] in ['already_processing', 'should_not_process']:
                        skipped_count += 1
                        logger.debug(f"[SKIP] [{result['worker_id']}] Skipped: {result['filename']} ({result['reason']})")
                    else:
                        failed_count += 1
                        logger.error(f"[FAIL] [{result['worker_id']}] Failed: {result['filename']} ({result['reason']})")
                        
                except Exception as e:
                    failed_count += 1
                    logger.error(f"Error getting result for {file_path.name}: {e}")
                    
        self.executor = None
        
        # Save state after processing
        self.save_state()
        results = self.post_process_all_data()
        
        if self.sftp_enabled:
            try:
                host, port = self.sftp_server.split(":")
                port = int(port)

                logger.info(f"Connecting to SFTP server {host}:{port} for upload...")

                transport = paramiko.Transport((host, port))
                transport.connect(username=self.sftp_username, password=self.sftp_password)
                sftp = paramiko.SFTPClient.from_transport(transport)

                if results:
                    logger.info("Uploading processed files to SFTP server...")
                    self.upload_to_sftp(
                        sftp=sftp,
                        zip_data_dict=results["name_to_zip_data"],
                        csv_bytes=results["csv_data"],
                        master_zip_data=results["master_zip_data"] if self.return_master_zip else None
                    )
                
                # Delete files from SFTP
                self.delete_files_on_sftp(sftp)

                sftp.close()
                transport.close()
                logger.info("SFTP operations complete.")
                
            except Exception as e:
                logger.error(f"Failed to perform SFTP operations: {e}")
        else:
            logger.info("SFTP mode disabled, skipping upload and cleanup.")

        # Clean up local input PDF directory after upload
        try:
            for file in self.pdf_directory.glob("*.pdf"):
                try:
                    file.unlink()
                    logger.info(f"Deleted local input file: {file}")
                except Exception as e:
                    logger.error(f"Failed to delete local input file {file}: {e}")
        except Exception as e:
            logger.error(f"Error cleaning up local input directory: {e}")

        logger.info("")
        logger.info("=" * 50)
        logger.info(f"PROCESSING COMPLETE - Processed: {processed_count}, Failed: {failed_count}, Skipped: {skipped_count}")
        logger.info("=" * 50)
        self.print_stats()
        
    def print_stats(self):
        """Print current processing statistics."""
        with self.state_lock:
            stats = self.processing_stats.copy()
            currently_processing = len(self.processing_files)
            
        logger.info("=== Multi-Worker Processing Statistics ===")
        logger.info(f"Max workers: {self.max_workers}")
        logger.info(f"Currently processing: {currently_processing} files")
        logger.info(f"Total files ever processed: {stats['total_processed']}")
        logger.info(f"Total files ever failed: {stats['total_failed']}")
        logger.info(f"Current session processed: {stats['current_session_processed']}")
        logger.info(f"Current session failed: {stats['current_session_failed']}")
        logger.info(f"Concurrent processing count: {stats['concurrent_processed']}")
        logger.info(f"Files pending retry: {len(self.failed_files)}")
        logger.info("=" * 50)
        logger.info("")
        
    def run_diagnostics(self):
        """Run basic diagnostics to check setup."""
        logger.info("=== RUNNING DIAGNOSTICS ===")
        
        # Check directories
        logger.info(f"Input directory: {self.pdf_directory}")
        logger.info(f"  Exists: {self.pdf_directory.exists()}")
        logger.info(f"  Is directory: {self.pdf_directory.is_dir() if self.pdf_directory.exists() else 'N/A'}")
        logger.info(f"  Readable: {os.access(self.pdf_directory, os.R_OK) if self.pdf_directory.exists() else 'N/A'}")
        
        logger.info(f"Output directory: {self.output_directory}")
        logger.info(f"  Exists: {self.output_directory.exists()}")
        logger.info(f"  Is directory: {self.output_directory.is_dir() if self.output_directory.exists() else 'N/A'}")
        logger.info(f"  Writable: {os.access(self.output_directory, os.W_OK) if self.output_directory.exists() else 'N/A'}")
        
        # Check for PDF files
        pdf_files = self.get_pdf_files()
        logger.info(f"PDF files found: {len(pdf_files)}")
        
        if pdf_files:
            for pdf_file in pdf_files[:5]:  # Show first 5 files
                stat_info = pdf_file.stat()
                creation_time = datetime.fromtimestamp(stat_info.st_ctime)
                age_seconds = time.time() - stat_info.st_ctime
                logger.info(f"  {pdf_file.name}: size={stat_info.st_size} bytes, "
                           f"created={creation_time.strftime('%Y-%m-%d %H:%M:%S')}, "
                           f"age={age_seconds:.0f}s")
        
        # Check state file
        logger.info(f"State file: {self.state_file}")
        if os.path.exists(self.state_file):
            with self.state_lock:
                logger.info(f"  Already processed: {len(self.processed_files)} files")
                logger.info(f"  Failed files: {len(self.failed_files)} files")
                if self.processed_files:
                    logger.info(f"  Sample processed: {list(self.processed_files)[:3]}")
        else:
            logger.info("  State file does not exist (will be created)")
        
        # Test eligibility
        eligible_files = self.get_eligible_files()
        logger.info(f"Eligible files for processing: {len(eligible_files)}")
        
        logger.info("=== DIAGNOSTICS COMPLETE ===")
        
        return len(eligible_files) > 0
        
    def run_once(self):
        """Run one processing cycle."""
        self.process_all_files()
        
    def run_continuous(self):
        """Run continuous processing with specified interval."""
        self.running = True
        logger.info("")
        logger.info(f"Starting continuous multi-worker PDF processor...")
        logger.info(f"Input directory: {self.pdf_directory}")
        logger.info(f"Output directory: {self.output_directory}")
        logger.info(f"Workers: {self.max_workers}")
        logger.info(f"Minimum file age: {self.min_age_seconds} seconds")
        logger.info(f"Poll interval: {self.poll_interval_seconds} seconds")
        logger.info(f"Max retries: {self.max_retries}")
        logger.info(f"Processing timeout: {self.processing_timeout} seconds")
        logger.info("")
        
        try:
            while self.running and not self.stop_event.is_set():
                try:
                    cycle_start = time.time()
                    self.process_all_files()
                    cycle_duration = time.time() - cycle_start
                    
                    if self.running:
                        next_run = datetime.now() + timedelta(seconds=self.poll_interval_seconds)
                        logger.info(f"Processing cycle completed in {cycle_duration:.1f}s")
                        logger.info(f"Next processing cycle at: {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
                        logger.info(f"Waiting for {self.poll_interval_seconds} seconds until next cycle...")
                        logger.info("")
                        
                        # Wait for the interval or stop event
                        self.stop_event.wait(self.poll_interval_seconds)
                        
                except KeyboardInterrupt:
                    logger.info("Keyboard interrupt received")
                    break
                except Exception as e:
                    logger.error(f"Error in processing cycle: {e}")
                    # Wait a bit before retrying
                    self.stop_event.wait(10)
                    
        finally:
            self.running = False
            logger.info("Multi-worker PDF processor stopped")
            
    def stop(self):
        """Stop the continuous processing and all workers."""
        logger.info("Stopping multi-worker PDF processor...")
        self.running = False
        self.stop_event.set()
        
        # If we have an active executor, shut it down gracefully
        if self.executor:
            logger.info("Shutting down worker threads...")
            self.executor.shutdown(wait=True, timeout=30)
            
        # Clear any remaining processing files
        with self.state_lock:
            if self.processing_files:
                logger.warning(f"Clearing {len(self.processing_files)} files from processing state")
                self.processing_files.clear()
                self.processed_file_data.clear()
                
        # Save final state
        self.save_state()
        logger.info("Multi-worker PDF processor shutdown complete")
    
    def delete_non_pdf_files(self, local_directory: str = None, sftp_enabled: bool = None, 
                           sftp_server: str = None, sftp_username: str = None, 
                           sftp_password: str = None, sftp_remote_input: str = None):
        """
        Delete non-PDF files from both local directory and SFTP server.
        This prevents accumulation of non-PDF files that were downloaded but not processed.
        
        Args:
            local_directory: Local directory path to clean (defaults to self.pdf_directory)
            sftp_enabled: Whether SFTP cleanup should be performed (defaults to self.sftp_enabled)
            sftp_server: SFTP server host:port (defaults to self.sftp_server)
            sftp_username: SFTP username (defaults to self.sftp_username)
            sftp_password: SFTP password (defaults to self.sftp_password)
            sftp_remote_input: SFTP remote input directory (defaults to self.sftp_remote_input)
        """
        logger.info("Cleaning up non-PDF files...")
        
        # Use provided parameters or fall back to class state
        local_dir = Path(local_directory) if local_directory else self.pdf_directory
        sftp_en = sftp_enabled if sftp_enabled is not None else self.sftp_enabled
        sftp_srv = sftp_server if sftp_server else self.sftp_server
        sftp_user = sftp_username if sftp_username else self.sftp_username
        sftp_pass = sftp_password if sftp_password else self.sftp_password
        sftp_remote = sftp_remote_input if sftp_remote_input else self.sftp_remote_input
        
        # Clean up local non-PDF files
        local_deleted_count = 0
        try:
            for file_path in local_dir.iterdir():
                if file_path.is_file():
                    # Check if file is not a PDF
                    if not file_path.name.lower().endswith('.pdf'):
                        try:
                            file_path.unlink()
                            logger.info(f"Deleted local non-PDF file: {file_path.name}")
                            local_deleted_count += 1
                        except Exception as e:
                            logger.error(f"Failed to delete local non-PDF file {file_path.name}: {e}")
        except Exception as e:
            logger.error(f"Error scanning local directory for non-PDF files: {e}")
        
        # Clean up non-PDF files from SFTP server
        sftp_deleted_count = 0
        if sftp_en and sftp_srv and sftp_user and sftp_pass and sftp_remote:
            try:
                host, port = sftp_srv.split(":")
                port = int(port)

                transport = paramiko.Transport((host, port))
                transport.connect(username=sftp_user, password=sftp_pass)
                sftp = paramiko.SFTPClient.from_transport(transport)

                logger.info(f"Connected to SFTP server {host}:{port} for non-PDF cleanup")

                # Check if remote input folder exists
                try:
                    sftp.chdir(sftp_remote)
                except IOError:
                    logger.error(f"Remote input directory '{sftp_remote}' does not exist on SFTP server.")
                    sftp.close()
                    transport.close()
                    logger.info(f"Non-PDF cleanup complete - Local: {local_deleted_count}, SFTP: 0 (directory not found)")
                    return

                # Get all files in remote directory
                files = sftp.listdir()
                for filename in files:
                    # Check if file is not a PDF
                    if not filename.lower().endswith('.pdf'):
                        remote_file_path = f"{sftp_remote}/{filename}"
                        try:
                            sftp.remove(remote_file_path)
                            logger.info(f"Deleted SFTP non-PDF file: {filename}")
                            sftp_deleted_count += 1
                        except Exception as e:
                            logger.error(f"Failed to delete SFTP non-PDF file {filename}: {e}")

                sftp.close()
                transport.close()
                logger.info(f"SFTP non-PDF cleanup complete")

            except Exception as e:
                logger.error(f"Error during SFTP non-PDF cleanup: {e}")
        
        logger.info(f"Non-PDF cleanup complete - Local: {local_deleted_count}, SFTP: {sftp_deleted_count}")
    
    def add_data_to_pocessed_files(self, data):
        with self.state_lock:
            self.processed_file_data[data["original_file_name"]] = data
    
    def post_process_all_data(self):
        if not self.processed_file_data: 
            logger.info("No processed file data to post-process")
            logger.info("Skipping post-processing step")
            return None

        logger.info("Post-processing all collected data...")
        logger.info(f"Total processed files: {len(self.processed_file_data)}")

        results = self.app_cli_adapter.run_post_processing(self.processed_file_data)

        # clear after processing
        with self.state_lock:
            self.processed_file_data.clear()

        return results
    
    def delete_files_on_sftp(self, sftp):
        """
        Delete successfully processed files and continuously failed files from SFTP.
        
        Args:
            sftp: Active SFTP connection (connection management handled by caller)
        """
        # Delete successfully processed files and continuously failed files from SFTP
        files_to_delete = self.processed_files_in_session.union(self.continuously_failed_files)
        for filename in files_to_delete:
            remote_file_path = posixpath.join(self.sftp_remote_input, filename)
            try:
                sftp.remove(remote_file_path)
                if filename in self.processed_files_in_session:
                    logger.info(f"Deleted successfully processed remote file: {remote_file_path}")
                else:
                    logger.info(f"Deleted continuously failed remote file: {remote_file_path}")
            except Exception as del_err:
                logger.error(f"Failed to delete remote file {remote_file_path}: {del_err}") 
    