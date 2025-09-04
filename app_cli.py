import argparse
import os
from CLI.Logger import *
from CLI.thread_safe_processor import ThreadSafePDFProcessor
import sys

def main():
    parser = argparse.ArgumentParser(description='Multi-Worker PDF Processing Cron Simulator')
    parser.add_argument('--directory', '-d', default='CLI/pdfs', help='Directory to monitor for PDF files')
    parser.add_argument('--output', '-o', default='CLI/output', help='Directory to copy successfully processed files')
    parser.add_argument('--min-age', '-a', type=int, default=30,
                       help='Minimum file age in seconds before processing (default: 30)')
    parser.add_argument('--interval', '-i', type=int, default=300,
                       help='Poll interval in seconds (default: 300 = 5 minutes)')
    parser.add_argument('--state-file', '-s', default='processed_files.json',
                       help='State file to track processed files')
    parser.add_argument('--max-retries', '-r', type=int, default=1,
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
    parser.add_argument('--sftp', nargs=5, metavar=('HOST', 'USER', 'PASS', 'REMOTE_IN', 'REMOTE_OUT'),
                        help='Enable SFTP mode. Provide: host user password remote_input_dir remote_output_dir')
    
    args = parser.parse_args()

    # Add the directory creation code here
    if args.directory == 'CLI/pdfs':
        os.makedirs(args.directory, exist_ok=True)
    if args.output == 'CLI/output':
        os.makedirs(args.output, exist_ok=True)
    
    checkIfDirectoriesExist(args)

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
    
    # Check if SFTP mode is enabled
    if args.sftp:
        if len(args.sftp) != 5:
            logger.error("SFTP mode requires exactly 5 arguments: host user password remote_input_dir remote_output_dir")
            sys.exit(1)
        
        sftp_args = args.sftp
        sftp_server = f"{sftp_args[0]}"
        sftp_username = sftp_args[1]
        sftp_password = sftp_args[2]
        sftp_remote_input = sftp_args[3]
        sftp_remote_output = sftp_args[4]
        
    else:
        sftp_server = None
        sftp_username = None
        sftp_password = None
        sftp_remote_input = None
        sftp_remote_output = None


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
        force_success=args.force_success,
        sftp_server=sftp_server,
        sftp_username=sftp_username,
        sftp_password=sftp_password,
        sftp_remote_input=sftp_remote_input,
        sftp_remote_output=sftp_remote_output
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


def checkIfDirectoriesExist(args):
    """
    Check if the required directories exist, create them if they don't.
    """
    # Ensure input directory exists
    if not os.path.isdir(args.directory) and not args.sftp:
        logger.error(f"Input directory '{args.directory}' does not exist.")
        sys.exit(1)

    # Check if input directory exists
    if not os.path.isdir(args.directory) and args.sftp:
        logger.error(f"Input directory '{args.directory}' does not exist.")
        os.makedirs(args.directory, exist_ok=True)
        logger.info(f"Created input directory '{args.directory}'")

    # Check if output directory exists
    if not os.path.isdir(args.output):
        logger.warning(f"Output directory '{args.output}' does not exist. Creating it.")
        os.makedirs(args.output, exist_ok=True)
if __name__ == "__main__":
    main()



