import streamlit as st
from consts.ui import METHOD_NAMES

ss = st.session_state

def initialize_session_states():

    if "PDF_CONFIG" not in ss:
        ss.PDF_CONFIG = None

    if "LLAMA_CLASSIFIER_AVAILABLE" not in ss:
        ss.LLAMA_CLASSIFIER_AVAILABLE = False

    if "LLAMA_ERROR" not in ss:
        ss.LLAMA_ERROR = None

    if "LLM_SUPPORT" not in ss:
        ss.LLM_SUPPORT = False

    if "CLASSIFIER_ERROR" not in ss:
        ss.CLASSIFIER_ERROR = None

    if "TelecomContractClassifier" not in ss:
        ss.TelecomContractClassifier = None

    if 'show_pdf' not in ss:
        ss.show_pdf = True
    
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

    if 'llama_model' not in ss:
        ss.llama_model = None  

    if 'ollama_url' not in ss:
        ss.ollama_url = None

    if 'top_n' not in ss:
        ss.top_n = None
    
    if 'llm_provider' not in ss:
        ss.llm_provider = None
    
    if 'fuzzy_threshold' not in ss:
        ss.fuzzy_threshold = 0.9
    
    if 'uploaded_file' not in ss:
        ss.uploaded_file = None

    if 'original_pdf_bytes' not in ss:
        ss.original_pdf_bytes = None

    if 'processed_pdf' not in ss:
        ss.processed_pdf = None

    if 'category_paragraphs' not in ss:
        ss.category_paragraphs = None

    if 'highlight_count' not in ss:
        ss.highlight_count = None

    if 'full_classifications' not in ss:
        ss.full_classifications = None

    if 'extracted_data' not in ss:
        ss.extracted_data = None

    if 'show_pdf' not in ss:
        ss.show_pdf = None

    if 'method_stats' not in ss:
        ss.method_stats = None
