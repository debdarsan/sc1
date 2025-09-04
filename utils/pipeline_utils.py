from typing import Callable, Dict, List, Tuple
import os
import json
import tempfile
from pypdf import PdfReader
from utils.pdf_extraction_utils import *
from contract_classifiers.mixins import EnhancedTelecomContractClassifier

def extract_and_classify_with_progress(pdf_content: bytes, llm_provider: str = None, 
                                     selected_methods: List[str] = None,
                                     progress_callback: Callable[[str, int, int], None] = None) -> Tuple[Dict, List[Dict]]:
    """Extract paragraphs from PDF and classify them with progress tracking."""
    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_pdf:
        tmp_pdf.write(pdf_content)
        tmp_pdf_path = tmp_pdf.name
    
    try:
        # Quick check of PDF size
        pdf_reader = PdfReader(tmp_pdf_path)
        total_pages = len(pdf_reader.pages)
        
        # Show appropriate initial message
        if total_pages > 100:
            if progress_callback:
                progress_callback(f"Processing large PDF ({total_pages} pages). This may take a few moments...", 0, total_pages)
        
        # Extract paragraphs with progress - config is already passed in ProgressTrackingExtractor
        extractor = ProgressTrackingExtractor(tmp_pdf_path)
        extracted_data = extractor.extract_with_progress(progress_callback)
        
        # Save extracted data temporarily
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as tmp_json:
            json.dump(extracted_data, tmp_json)
            tmp_json_path = tmp_json.name
        
        # Classify paragraphs with enhanced classifier and progress tracking
        classifier = EnhancedTelecomContractClassifier(llm_provider=llm_provider, selected_methods=selected_methods)
        classifications = classifier.process_json_with_progress(tmp_json_path, progress_callback)
        
        # Clean up
        os.unlink(tmp_json_path)
        
        return extracted_data, classifications
    finally:
        os.unlink(tmp_pdf_path)

def extract_and_classify(pdf_content: bytes, llm_provider: str = None, selected_methods: List[str] = None) -> Tuple[Dict, List[Dict]]:
    """Extract paragraphs from PDF and classify them (backward compatibility)."""
    return extract_and_classify_with_progress(pdf_content, llm_provider, selected_methods)