import streamlit as st
from dotenv import load_dotenv # For loading environment variables
import sys
import os
import json
import uuid
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from session_states import *
from utils.init_app_utils import check_app_env
from contract_classifiers.mixins import *
from utils.pdf_manipulation_utils import *
from utils.pipeline_utils import *
from utils.file_utils import *
from ui.components import *
from ui.expanders import *
from ui.sidebar import show_sidebar
from ui.pdf_processing import *
import argparse


class PDF_pipeline_runner:
    """
    A class for running the PDF processing pipeline.
    """
    
    def get_bookmarked_PDF(self, input_file_path=None, selected_methods=['keyword', 'fuzzy']):
        # Page configuration
        initialize_session_states()
        load_dotenv()
        check_app_env()
        
        
        if 'selected_methods' not in ss:
            # Default to only actually available methods, but exclude LLM methods initially
            default_methods = ['keyword', 'fuzzy']  # Always include these
            for method in METHOD_NAMES.keys():
                if method in ['keyword', 'fuzzy']:
                    continue  # Already added
                elif method == 'llama':
                    continue  # Initially deselect LLaMA
                elif method == 'llm':
                    continue  # Initially deselect Large Language Model (OpenAI)
                elif method in ['legal_bert', 'embedding', 'ner', 'dep_parsing', 'ontology', 'rst'] and not ss.LLM_SUPPORT:
                    continue  # Skip ML methods if dependencies missing
                else:
                    default_methods.append(method)
            
            ss.selected_methods = default_methods
                    
        # Main content
        # Read the file from the input_file_path
        with open(input_file_path, 'rb') as file:
            file_content = file.read()
            uploaded_file = type('UploadedFile', (), {
                'read': lambda *args, **kwargs: file_content,
                'name': os.path.basename(input_file_path),
                'type': 'application/pdf'
            })()
        
        # Only show processing button if a file is uploaded
        if uploaded_file is not None:
            # Check if we have at least the PDF extractor
            try:
                from pdf_extractors.pdf_paragraph_extractor import PDFParagraphExtractor
            except ImportError:
                print("PDFParagraphExtractor not available. Please install the required dependencies.")
            # Read PDF content
            pdf_content = uploaded_file.read()
            
            # Store it for later use
            ss['original_pdf_bytes'] = pdf_content
            ss['original_filename'] = uploaded_file.name
            
            # Extract and classify with progress tracking
            extracted_data, classifications, category_paragraphs, full_classifications, pdf_bytes, csv_bytes, zip_data, highlight_count= run_enhanced_classification_with_status_updates(
                pdf_content=pdf_content,
                file_name=uploaded_file.name,
                top_n=None,
                llm_provider=None,
                ss=ss,
                extract_and_classify_with_progress=extract_and_classify_with_progress,
                EnhancedTelecomContractClassifier=EnhancedTelecomContractClassifier,
                organize_by_category=organize_by_category,
                create_bookmarked_pdf_with_highlights=create_bookmarked_pdf_with_highlights
            )
            
            # Count classification methods used and weighted threshold rejections
            method_stats = {'enhanced_keyword_priority': 0, 'enhanced_fuzzy_priority': 0, 'fallback_methods': 0, 'threshold_rejections': 0}
            for cls in classifications:
                method_used = cls['final_classification'].get('method_used', 'unknown')
                if method_used == 'below_weighted_threshold':
                    method_stats['threshold_rejections'] += 1
                    # Count as unclassified in regular stats
                    method_stats['fallback_methods'] += 1
                elif method_used in method_stats:
                    method_stats[method_used] += 1

            # Store in session state
            ss['processed_pdf'] = pdf_bytes
            ss['category_paragraphs'] = category_paragraphs
            ss['highlight_count'] = highlight_count
            ss['full_classifications'] = full_classifications
            ss['extracted_data'] = extracted_data
            ss['show_pdf'] = True
            ss['method_stats'] = method_stats
            original_filename = ss.get('original_filename', 'contract.pdf')
            base_name = get_download_basename(original_filename)
            download_filename = f"{base_name}_bkmrk.pdf"
            
            return {
                "pdf_data": pdf_bytes,
                "csv_data": csv_bytes,
                "zip_data": zip_data,
                "new_file_name": download_filename,
                "original_file_name": ss['original_filename'], 
                "category_paragraphs": category_paragraphs
            }
        


if __name__ == "__main__":

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Run the PDF processing pipeline.")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input PDF file to be processed."
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["keyword", "fuzzy"],
        help="List of methods to use for processing (default: ['keyword', 'fuzzy'])."
    )
    parser.add_argument(
        "--uuid",
        type=str,
        required=True,
        help="UUID for module communication file."
    )
    args = parser.parse_args()

    # Create an instance of the PDF_pipeline_runner
    runner = PDF_pipeline_runner()

    # Run the pipeline
    result = runner.get_bookmarked_PDF(input_file_path=args.input_file, selected_methods=args.methods)

    # Create Module_communication directory
    module_comm_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Module_communication')
    os.makedirs(module_comm_dir, exist_ok=True)
    
    # Save PDF data as .pdf file
    pdf_path = os.path.join(module_comm_dir, f"{args.uuid}.pdf")
    zip_path = os.path.join(module_comm_dir, f"{args.uuid}.zip")

    with open(pdf_path, 'wb') as f:
        f.write(result['pdf_data'])

    with open(zip_path, 'wb') as f:
        f.write(result['zip_data'])
    
    # Save other fields as .json file
    json_data = {
        'new_file_name': result['new_file_name'],
        'original_file_name': result['original_file_name'],
        'category_paragraphs': result['category_paragraphs']
    }

    json_path = os.path.join(module_comm_dir, f"{args.uuid}.json")
    with open(json_path, 'w') as f:
        json.dump(json_data, f)
