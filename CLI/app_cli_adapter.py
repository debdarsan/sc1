import sys
import pandas as pd
from CLI.Logger import logger
import warnings
from CLI.utils import *
import subprocess
import json
import uuid
import os
# Suppress Streamlit warnings when running in CLI mode
warnings.filterwarnings("ignore", category=UserWarning, module="streamlit")
warnings.filterwarnings("ignore", message=".*ScriptRunContext.*")

class AppToCLIAdapter:
    """
    A class for converting documents to PDF format.
    """
    
    def run_pdf_pipeline(self, input_file_path: str):
        """
        Run the PDF pipeline with specified methods.

        Args:
            input_file_path (str): Path to the input PDF file.
            methods (list): List of methods to use for processing.

        Returns:
            dict: Processed data from the pipeline.
        """
        try:
            python_executable = sys.executable
            # Generate a UUID for this run
            run_uuid = str(uuid.uuid4())
            # Run the PDFPipelineRunner script with input_file, uuid
            result = subprocess.run(
                [python_executable, "-m", "CLI.PDFPipelineRunner", "--input_file", input_file_path, "--uuid", run_uuid],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Look for the output files
            module_comm_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Module_communication')
            json_path = os.path.join(module_comm_dir, f"{run_uuid}.json")
            pdf_path = os.path.join(module_comm_dir, f"{run_uuid}.pdf")
            zip_path = os.path.join(module_comm_dir, f"{run_uuid}.zip")
            if not os.path.exists(json_path):
                logger.error(f"Expected output JSON file not found: {json_path}")
                raise FileNotFoundError(f"Expected output JSON file not found: {json_path}")
            if not os.path.exists(pdf_path):
                logger.error(f"Expected output PDF file not found: {pdf_path}")
                raise FileNotFoundError(f"Expected output PDF file not found: {pdf_path}")
            with open(json_path, 'r') as f:
                output_data = json.load(f)
            with open(pdf_path, 'rb') as f:
                pdf_bytes = f.read()
            with open(zip_path, 'rb') as f:
                zip_bytes = f.read()
            # Add pdf_data to output_data
            output_data['pdf_data'] = pdf_bytes
            output_data['zip_data'] = zip_bytes
            # Clean up files
            os.remove(json_path)
            os.remove(pdf_path)
            os.remove(zip_path)

            return output_data
        
        except Exception as e:
            logger.error(f"Exception occurred while running PDFPipelineRunner with methods: {str(e)}")
            raise

    def run_post_processing(self, data):
        """
        Post-processes data to generate:
        - name_to_category_data (used for CSV generation)
        - name_to_zip_data (individual zips with PDFs+CSVs)
        - csv_data (cumulative CSV)
        - master_zip_data (single archive containing all zips + cumulative CSV)

        Returns:
            dict: {
                "name_to_zip_data": dict of {name: zip_bytes},
                "csv_data": bytes,
                "master_zip_data": bytes
            }
        """
        name_to_category_data = {}
        name_to_zip_data = {}

        for name, data_item in data.items():
            name_to_category_data[name] = data_item['category_paragraphs']
            name_to_zip_data[name] = data_item['zip_data']
        
        # Generate cumulative CSV
        csv_data = generate_multiple_bookmark_csv_bytes(name_to_category_data)
        
        # Generate master zip (all zips + CSV)
        master_zip_data = generate_master_zip_from_zips_and_csv(name_to_zip_data, csv_data)

        return {
            "name_to_zip_data": name_to_zip_data,
            "csv_data": csv_data,
            "master_zip_data": master_zip_data,
        }
