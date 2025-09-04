#!/usr/bin/env python3
"""
Multi-Worker PDF Processing Cron Simulator

This program polls a directory for PDF files every hour, processes them
concurrently using multiple workers when they're old enough, maintains 
a thread-safe list of processed files, and retries failed processing attempts.
"""

import os
import time
import json
import logging
import threading
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Set, Dict, List
import subprocess
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Event
import queue
import signal
import sys
import shutil

# Configure logging with thread info and UTF-8 encoding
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
                 force_success: bool = False):
        """
        Initialize the multi-worker PDF processor.
        
        Args:
            pdf_directory: Directory to monitor for PDF files
            output_directory: Directory to copy successfully processed files
            min_age_seconds: Minimum age in seconds before processing a file
            poll_interval_seconds: How often to check for new files (default: 1 hour)
            state_file: JSON file to store processing state
            max_retries: Maximum number of retry attempts for failed files
            max_workers: Maximum number of concurrent workers
            processing_timeout: Timeout for individual file processing (seconds)
            force_success: Force all processing to succeed (for debugging)
        """
        self.pdf_directory = Path(pdf_directory)
        self.output_directory = Path(output_directory)
        self.min_age_seconds = min_age_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.state_file = state_file
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.processing_timeout = processing_timeout
        self.force_success = force_success
        
        # Ensure directories exist
        self.pdf_directory.mkdir(parents=True, exist_ok=True)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized PDF processor:")
        logger.info(f"Debug Info:")
        logger.info(f"  Input directory: {self.pdf_directory} (exists: {self.pdf_directory.exists()})")
        logger.info(f"  Output directory: {self.output_directory} (exists: {self.output_directory.exists()})")
        logger.info(f"  Force success mode: {self.force_success}")
        
        # Thread-safe state tracking
        self.state_lock = Lock()
        self.processed_files: Set[str] = set()
        self.failed_files: Dict[str, int] = {}  # filename -> retry_count
        self.processing_files: Set[str] = set()  # Currently being processed
        self.processing_stats = {
            'total_processed': 0,
            'total_failed': 0,
            'current_session_processed': 0,
            'current_session_failed': 0,
            'concurrent_processed': 0
        }
        
        # Load existing state
        self.load_state()
        
        # Control flags and threading
        self.running = False
        self.stop_event = Event()
        self.executor = None
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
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
            
            is_ready = age_seconds >= self.min_age_seconds
            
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
            
    def simulate_cli_pdf_processing(self, file_path: Path) -> bool:
        """
        Simulate calling a CLI program to process PDF by copying it to output directory.
        This implementation copies the file to the output directory as an indication of success.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            True if processing succeeded, False otherwise
        """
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
            
            # Simulate CLI command execution with timeout
            # In real implementation, this would be something like:
            # result = subprocess.run(['your_pdf_processor', str(file_path)], 
            #                        capture_output=True, text=True, 
            #                        timeout=self.processing_timeout)
            
            # Simulate processing time (2-8 seconds)
            processing_time = random.uniform(2, 8)
            logger.info(f"[Worker-{worker_id}] Simulating processing for {processing_time:.1f} seconds...")
            
            # Check for stop event during processing simulation
            for i in range(int(processing_time * 10)):
                if self.stop_event.is_set():
                    logger.warning(f"[Worker-{worker_id}] Processing interrupted: {file_path.name}")
                    return False
                time.sleep(0.1)
            
            # Simulate random success/failure (85% success rate for multi-worker demo)
            # In real scenarios, this would be based on actual CLI tool exit code
            if self.force_success:
                will_succeed = True
                logger.info(f"[Worker-{worker_id}] Force success mode enabled - forcing SUCCESS")
            else:
                will_succeed = random.random() < 0.85
                logger.info(f"[Worker-{worker_id}] Processing simulation result: {'SUCCESS' if will_succeed else 'FAILURE'}")
            
            if will_succeed:
                # Attempt to copy file to output directory as indication of successful processing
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
                    
                    # Get file size for verification
                    input_size = file_path.stat().st_size
                    logger.info(f"[Worker-{worker_id}] Input file size: {input_size} bytes")
                    
                    # Copy the file with metadata preservation
                    logger.info(f"[Worker-{worker_id}] Copying file...")
                    shutil.copy2(file_path, output_file_path)
                    
                    # Verify the copy
                    if output_file_path.exists():
                        output_size = output_file_path.stat().st_size
                        logger.info(f"[Worker-{worker_id}] Output file size: {output_size} bytes")
                        
                        if input_size == output_size:
                            logger.info(f"[Worker-{worker_id}] [OK] Successfully processed: {file_path.name} "
                                       f"-> {output_file_path.name} (took {processing_time:.1f}s)")
                            return True
                        else:
                            logger.error(f"[Worker-{worker_id}] File copy verification failed: size mismatch")
                            return False
                    else:
                        logger.error(f"[Worker-{worker_id}] File copy failed: output file does not exist")
                        return False
                    
                except Exception as copy_error:
                    logger.error(f"[Worker-{worker_id}] Failed to copy processed file {file_path.name} "
                                f"to output directory: {copy_error}")
                    logger.error(f"[Worker-{worker_id}] Copy error details: {type(copy_error).__name__}: {str(copy_error)}")
                    return False
            else:
                logger.warning(f"[Worker-{worker_id}] [FAIL] Processing failed: {file_path.name} "
                              f"(simulated failure after {processing_time:.1f}s)")
                return False
                
        except Exception as e:
            worker_id = threading.current_thread().name
            logger.error(f"[Worker-{worker_id}] Error processing {file_path.name}: {e}")
            logger.error(f"[Worker-{worker_id}] Error details: {type(e).__name__}: {str(e)}")
            return False
            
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
            # Check if already processed
            if filename in self.processed_files:
                logger.info(f"Skipping {filename}: already processed")
                return False
                
            # Check if currently being processed
            if filename in self.processing_files:
                logger.info(f"Skipping {filename}: currently being processed by another worker")
                return False
                
            # Check retry count
            retry_count = self.failed_files.get(filename, 0)
            if retry_count >= self.max_retries:
                logger.info(f"Skipping {filename}: exceeded max retries ({retry_count}/{self.max_retries})")
                return False
                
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
        
        with self.state_lock:
            # Check if already processed
            if filename in self.processed_files:
                logger.info(f"Worker check: Skipping {filename}: already processed")
                return False
                
            # DON'T check if currently being processed - worker already has the lock
                
            # Check retry count
            retry_count = self.failed_files.get(filename, 0)
            if retry_count >= self.max_retries:
                logger.info(f"Worker check: Skipping {filename}: exceeded max retries ({retry_count}/{self.max_retries})")
                return False
                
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
                
            logger.info(f"WORKER {worker_id}: About to call simulate_cli_pdf_processing for {filename}")
            
            # Attempt processing
            success = self.simulate_cli_pdf_processing(file_path)
            
            logger.info(f"WORKER {worker_id}: simulate_cli_pdf_processing returned {success} for {filename}")
            
            # Update state based on result
            with self.state_lock:
                self.processing_files.discard(filename)
                
                if success:
                    # Mark as processed
                    self.processed_files.add(filename)
                    # Remove from failed files if it was there
                    self.failed_files.pop(filename, None)
                    self.processing_stats['total_processed'] += 1
                    self.processing_stats['current_session_processed'] += 1
                    self.processing_stats['concurrent_processed'] += 1
                    
                else:
                    # Increment retry count
                    retry_count = self.failed_files.get(filename, 0)
                    self.failed_files[filename] = retry_count + 1
                    self.processing_stats['total_failed'] += 1
                    self.processing_stats['current_session_failed'] += 1
                    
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
        
        # Step 1: Get PDF files
        logger.info("STEP 1: Discovering PDF files...")
        pdf_files = self.get_pdf_files()
        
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
                    self.stop_event.wait(60)
                    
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
                
        # Save final state
        self.save_state()
        logger.info("Multi-worker PDF processor shutdown complete")


def main():
    parser = argparse.ArgumentParser(description='Multi-Worker PDF Processing Cron Simulator')
    parser.add_argument('--directory', '-d', required=True,
                       help='Directory to monitor for PDF files')
    parser.add_argument('--output', '-o', default='output',
                       help='Directory to copy successfully processed files (default: output)')
    parser.add_argument('--min-age', '-a', type=int, default=30,
                       help='Minimum file age in seconds before processing (default: 30)')
    parser.add_argument('--interval', '-i', type=int, default=300,
                       help='Poll interval in seconds (default: 300 = 5 minutes)')
    parser.add_argument('--state-file', '-s', default='processed_files.json',
                       help='State file to track processed files')
    parser.add_argument('--max-retries', '-r', type=int, default=3,
                       help='Maximum retry attempts for failed files')
    parser.add_argument('--max-workers', '-w', type=int, default=4,
                       help='Maximum number of concurrent workers (default: 4)')
    parser.add_argument('--processing-timeout', '-t', type=int, default=300,
                       help='Timeout for individual file processing in seconds (default: 300)')
    parser.add_argument('--run-once', action='store_true',
                       help='Run once instead of continuous monitoring')
    parser.add_argument('--stats', action='store_true',
                       help='Show statistics and exit')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug logging for troubleshooting')
    parser.add_argument('--force-success', action='store_true',
                       help='Force all processing to succeed (for debugging)')
    parser.add_argument('--diagnostics', action='store_true',
                       help='Run diagnostics and exit')
    
    args = parser.parse_args()
    
    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("")
        logger.info("Debug logging enabled")
        logger.info("")
    
    # Log configuration for debugging
    logger.info("=== PDF Processor Configuration =============================================")
    logger.info(f"Input directory: {args.directory}")
    logger.info(f"Output directory: {args.output}")
    logger.info(f"Minimum file age: {args.min_age} seconds ({args.min_age/60:.1f} minutes)")
    logger.info(f"Poll interval: {args.interval} seconds ({args.interval/60:.1f} minutes)")
    logger.info(f"Max workers: {args.max_workers}")
    logger.info(f"Max retries: {args.max_retries}")
    logger.info(f"Processing timeout: {args.processing_timeout} seconds")
    logger.info(f"State file: {args.state_file} - Delete this file to reset state")
    logger.info(f"Run once: {args.run_once} - Continuous mode: {not args.run_once}")
    logger.info(f"Force success: {args.force_success} - all processing will succeed regardless of errors")
    logger.info("==============================================================================")
    logger.info("")
    
    # Validate arguments
    if args.max_workers < 1:
        logger.error("max-workers must be at least 1")
        sys.exit(1)
        
    if args.processing_timeout < 30:
        logger.error("processing-timeout must be at least 30 seconds")
        sys.exit(1)
    
    # Create processor
    processor = ThreadSafePDFProcessor(
        pdf_directory=args.directory,
        output_directory=args.output,
        min_age_seconds=args.min_age,
        poll_interval_seconds=args.interval,
        state_file=args.state_file,
        max_retries=args.max_retries,
        max_workers=args.max_workers,
        processing_timeout=args.processing_timeout,
        force_success=args.force_success
    )
    
    if args.diagnostics:
        processor.run_diagnostics()
        return
        
    if args.stats:
        processor.print_stats()
        return
        
    try:
        if args.run_once:
            processor.run_once()
        else:
            processor.run_continuous()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        processor.stop()


if __name__ == "__main__":
    main()
