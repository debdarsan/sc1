from typing import Callable, Dict
from pypdf import PdfReader
from pdf_extractors.pdf_paragraph_extractor import PDFParagraphExtractor
from session_states import ss

class ProgressTrackingExtractor:
    """Wrapper for PDFParagraphExtractor with progress tracking"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        
    def extract_with_progress(self, progress_callback: Callable[[str, int, int], None] = None):
        """Extract content with progress tracking"""
        # Get total page count first using pypdf
        try:
            pdf_reader = PdfReader(self.pdf_path)
            total_pages = len(pdf_reader.pages)
        except:
            total_pages = 1  # Fallback
        
        # Show initial message for large PDFs
        if total_pages > 50 and progress_callback:
            progress_callback(f"Analyzing {total_pages} page PDF. This may take a few moments...", 0, total_pages)
        
        # Create extractor with progress callback
        self.extractor = PDFParagraphExtractor(
            self.pdf_path, 
            config=ss.PDF_CONFIG,
            progress_callback=progress_callback
        )
        
        # Extract content with real progress updates
        extracted_data = self.extractor.extract_structured_content()
        
        return extracted_data

def get_full_paragraph_content(extracted_data: Dict, paragraph_id: str) -> str:
    """Get full content of a paragraph from extracted data."""
    # Search in opening paragraphs
    if 'opening_paragraphs' in extracted_data:
        for i, para in enumerate(extracted_data['opening_paragraphs']):
            if paragraph_id == f"opening_para_{i+1}":
                return para['content']
    
    # Search in sections
    if 'sections' in extracted_data:
        for section in extracted_data['sections']:
            section_num = section.get('number', '')
            
            if 'paragraphs' in section:
                for i, para in enumerate(section['paragraphs']):
                    if paragraph_id == f"section_{section_num}_para_{i+1}":
                        return para['content']
            
            if 'subsections' in section:
                for subsection in section['subsections']:
                    if 'paragraphs' in subsection:
                        for i, para in enumerate(subsection['paragraphs']):
                            if paragraph_id == f"subsection_{section_num}_{subsection['number']}_para_{i+1}":
                                return para['content']
    
    return "Content not found"



def get_full_paragraph_content_with_uuid(extracted_data: Dict, uuid: str) -> str:
    """Get full content of a paragraph from extracted data."""
    # Search in opening paragraphs
    if 'opening_paragraphs' in extracted_data:
        for i, para in enumerate(extracted_data['opening_paragraphs']):
            if uuid == para['UUID']:
                return para['content']
    
    # Search in sections
    if 'sections' in extracted_data:
        for section in extracted_data['sections']:
            section_num = section.get('number', '')
            
            if 'paragraphs' in section:
                for i, para in enumerate(section['paragraphs']):
                    if uuid == para['UUID']:
                        return para['content']
            
            if 'subsections' in section:
                for subsection in section['subsections']:
                    if 'paragraphs' in subsection:
                        for i, para in enumerate(subsection['paragraphs']):
                            if uuid == para['UUID']:
                                return para['content']
    
    return "Content not found"

def get_all_text_from_extracted_data(extracted_data: Dict) -> str:
    """Extract all text from the extracted data structure."""
    all_text = []
    
    # Headers
    if 'headers' in extracted_data:
        for header in extracted_data['headers']:
            all_text.append(header['content'])
            all_text.append("")  # Empty line after header
    
    # Opening paragraphs
    if 'opening_paragraphs' in extracted_data:
        for para in extracted_data['opening_paragraphs']:
            all_text.append(para['content'])
            all_text.append("")  # Empty line between paragraphs
    
    # Sections
    if 'sections' in extracted_data:
        for section in extracted_data['sections']:
            section_num = section.get('number', '')
            section_title = section.get('title', '')
            
            # Section header
            if section_num:
                all_text.append(f"\n{section_num}. {section_title}")
            else:
                all_text.append(f"\n{section_title}")
            all_text.append("")
            
            # Section paragraphs
            if 'paragraphs' in section:
                for para in section['paragraphs']:
                    all_text.append(para['content'])
                    all_text.append("")
            
            # Subsections
            if 'subsections' in section:
                for subsection in section['subsections']:
                    sub_num = subsection.get('number', '')
                    sub_title = subsection.get('title', '')
                    
                    # Subsection header
                    all_text.append(f"  ({sub_num}) {sub_title}")
                    all_text.append("")
                    
                    if 'paragraphs' in subsection:
                        for para in subsection['paragraphs']:
                            all_text.append(f"    {para['content']}")
                            all_text.append("")
    
    return "\n".join(all_text)