"""
Streamlit app for creating and viewing bookmarked PDFs with highlighting
Enhanced with detailed classification scores and control buttons
Modified to preserve original document structure while using category-based bookmarks
Now includes LLaMA local model support alongside OpenAI
Enhanced with real-time progress tracking during extraction and classification

MODIFIED: Implementing cascading classification technique with keyword priority
MODIFIED: Weighted average > 75% required for ALL classifications from fallback methods
MODIFIED: Add full text expander in detailed classification view
MODIFIED: Add keyword highlighting and classification filtering
MODIFIED: Using PyPDF instead of PyMuPDF (fitz) for PDF operations

Classification thresholds:
- Keyword matching: 95% confidence (direct match)
- Fuzzy matching: Up to 85% confidence (similarity-based)
- Fallback methods: Must achieve > 75% weighted average or marked as UNCLASSIFIED
"""

import streamlit as st
from dotenv import load_dotenv # For loading environment variables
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

# Initialize session states
initialize_session_states()

# Page configuration
st.set_page_config(
    page_title="Legal Contract Analyzer with Bookmarks",
    page_icon="📚",
    layout="wide"
)
    
# Load environment variables from .env file
load_dotenv()

check_app_env()

def main():
    st.title("📚 Enhanced Legal Contract Analyzer with 90% + 1% AND Keyword Scoring")
    
    # Show status banner at the top
    if not ss.LLM_SUPPORT:
        st.warning("⚠️ **Limited Mode** - Advanced ML classifiers unavailable. Enhanced keyword + Fuzzy classification active.")
        st.info("💡 **To enable full features:** Install missing dependencies and restart")
    else:
        st.success("✅ **Full Mode Active** - All classification methods available!")
    
    st.markdown("Upload a PDF contract to create an organized, bookmarked version with intelligent classification using enhanced 90% base + 1% per AND keyword scoring")
    
    # NEW: Add enhanced classification info
    show_enhanced_scoring_info()
    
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
    
    # Sidebar for processing options and method selection
    show_sidebar()
                
    # Main content
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a legal contract PDF to analyze with enhanced 90% + 1% AND keyword scoring"
    )
    
    # Only show processing button if a file is uploaded
    if uploaded_file is not None:
        # Process button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Process Contract", type="primary", use_container_width=True):
                # Check if we have at least the PDF extractor
                try:
                    from pdf_extractors.pdf_paragraph_extractor import PDFParagraphExtractor
                except ImportError:
                    st.error("🚫 **CRITICAL ERROR**: PDF extractor not available. Cannot process document.")
                    st.stop()
                
                # Get processing options from session state
                top_n = ss.top_n  # Default to None (ALL)
                llm_provider = ss.llm_provider  
                
                # Show processing mode
                if not ss.LLM_SUPPORT:
                    st.info("ℹ️ **Processing with enhanced keyword + fuzzy matching** (with 90% + 1% AND keyword scoring)")
                
                with st.spinner("Processing your contract with enhanced 90% + 1% AND keyword scoring..."):
                    # Read PDF content
                    pdf_content = uploaded_file.read()
                    
                    # Store it for later use
                    ss['original_pdf_bytes'] = pdf_content
                    ss['original_filename'] = uploaded_file.name
                    
                    # Extract and classify with progress tracking
                    extracted_data, classifications, category_paragraphs, full_classifications, pdf_bytes, csv_bytes, zip_data, highlight_count = run_enhanced_classification_with_status_updates(
                        pdf_content=pdf_content,
                        file_name=ss['original_filename'],
                        top_n=top_n,
                        llm_provider=llm_provider,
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
                    
                    csv_bytes = generate_bookmark_csv_bytes(category_paragraphs, ss['original_filename'])

                    zip_bytes = generate_zip_from_pdf_and_csv(
                        pdf_bytes=pdf_bytes,
                        csv_bytes=csv_bytes,
                        attachment_name=ss['original_filename']
                    )


                    # Store in session state
                    ss['processed_pdf'] = pdf_bytes
                    ss['csv_bytes'] = csv_bytes
                    ss["zip_buffer"] = zip_bytes
                    ss['category_paragraphs'] = category_paragraphs
                    ss['highlight_count'] = highlight_count
                    ss['full_classifications'] = full_classifications
                    ss['extracted_data'] = extracted_data
                    ss['show_pdf'] = True
                    ss['method_stats'] = method_stats
                    
                    # Success message with method statistics
                    classified_categories = len([cat for cat in category_paragraphs.keys() if cat != 'UNCLASSIFIED'])
                    highlighted_text = "ALL classified" if top_n is None else f"{highlight_count} top"
                    st.success(f"Successfully created PDF with {classified_categories} legal categories and {highlighted_text} paragraphs highlighted in buff color!")
                    
                    # Show enhanced method usage statistics
                    total_paras = len(classifications)
                    classified_paras = sum(method_stats.values())
                    unclassified_paras = total_paras - classified_paras
                    
                    st.info(f"""
                    **Enhanced Classification Results (90% + 1% AND Keyword Scoring):**
                    - 🎯+ Enhanced keyword matches: {method_stats['enhanced_keyword_priority']} paragraphs (90-99% confidence)
                    - 🔍+ Enhanced fuzzy matches: {method_stats['enhanced_fuzzy_priority']} paragraphs (85-94% confidence)  
                    - 🤖 Fallback methods: {method_stats['fallback_methods']} paragraphs
                    - ❓ Unclassified: {unclassified_paras} paragraphs (not bookmarked/highlighted)
                    """ + (f"\n    - ⚠️ Below 75% threshold: {method_stats['threshold_rejections']} paragraphs" if method_stats.get('threshold_rejections', 0) > 0 else ""))
                    
                    if unclassified_paras > 0:
                        st.warning(f"💡 Note: {unclassified_paras} unclassified paragraphs are still included in the PDF content but excluded from bookmarks and highlights for cleaner navigation.")
                    
                    # Display highest scoring paragraph immediately after processing
                    if 'full_classifications' in ss and 'classifier_instance' in ss and ss['classifier_instance'] and ss['full_classifications']:
                        display_highest_scoring_paragraph(
                            ss['full_classifications'], 
                            ss['classifier_instance']
                        )
    
    # Display results if available
    if 'processed_pdf' in ss and ss['processed_pdf'] is not None:

        show_result_pdf_controls()
        
        # Tabs for different views
        display_enhanced_classification_tabs()

if __name__ == "__main__":
    main()
                                    