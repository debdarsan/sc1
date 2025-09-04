from consts.file import *
import streamlit as st
import json
from session_states import ss

def check_app_env():
    """
    Initializes the application by setting up necessary configurations and resources.
    This function should be called at the start of the application to ensure everything is ready.
    """

    ss.PDF_CONFIG = None
    try:
        with open(PDF_CONFIG_PATH, 'r') as f:
            ss.PDF_CONFIG = json.load(f)
        print(f"Loaded PDF config from {PDF_CONFIG_PATH}")
    except FileNotFoundError:
        print(f"No PDF config file found at {PDF_CONFIG_PATH}, using defaults")
    except Exception as e:
        print(f"Error loading PDF config: {e}")

    # Import the classifier and extractor modules
    from pdf_extractors.pdf_paragraph_extractor import PDFParagraphExtractor

    # Try to import LLaMA classifier for local model support
    try:
        from contract_classifiers.base import LlamaLocalClassifier
        ss.LLAMA_CLASSIFIER_AVAILABLE = True
        ss.LLAMA_ERROR = None
    except ImportError as e:
        ss.LLAMA_CLASSIFIER_AVAILABLE = False
        ss.LLAMA_ERROR = f"Import error: {str(e)}"
    except Exception as e:
        ss.LLAMA_CLASSIFIER_AVAILABLE = False
        ss.LLAMA_ERROR = f"Error: {str(e)}"

    # Import the enhanced classifier
    ss.LLM_SUPPORT = False
    ss.CLASSIFIER_ERROR = None
    ss.TelecomContractClassifier = None

    try:
        # Try to import the enhanced classifier with LLM support
        from contract_classifiers.mixins import TelecomContractClassifierWithLLM as TelecomContractClassifier
        ss.LLM_SUPPORT = True
        ss.CLASSIFIER_ERROR = None
        ss.TelecomContractClassifier = TelecomContractClassifier
    except ImportError as e:
        try:
            from contract_classifiers.base import TelecomContractClassifier
            ss.LLM_SUPPORT = False
            ss.CLASSIFIER_ERROR = f"Enhanced classifier not available: {str(e)}"
            ss.TelecomContractClassifier = TelecomContractClassifier
        except ImportError as e2:
            ss.LLM_SUPPORT = False
            ss.TelecomContractClassifier = None
            ss.CLASSIFIER_ERROR = f"Critical: No classifiers available. Errors: {str(e)} | {str(e2)}"
    except RuntimeError as e:
        ss.CLASSIFIER_ERROR = f"PyTorch/dependency error: {str(e)}"

        if any(keyword in str(e).lower() for keyword in ["torchvision::nms", "transformers", "pytorch", "torch"]):
            try:
                from contract_classifiers.base import TelecomContractClassifier
                ss.LLM_SUPPORT = False
                ss.TelecomContractClassifier = TelecomContractClassifier
            except ImportError:
                ss.LLM_SUPPORT = False
                ss.TelecomContractClassifier = None
        else:
            raise e
    except Exception as e:
        ss.CLASSIFIER_ERROR = f"Unexpected error: {str(e)}"
        try:
            from contract_classifiers.base import TelecomContractClassifier
            ss.LLM_SUPPORT = False
            ss.TelecomContractClassifier = TelecomContractClassifier
        except ImportError:
            ss.LLM_SUPPORT = False
            ss.TelecomContractClassifier = None

    # Show critical errors if classifiers cannot be imported
    if ss.TelecomContractClassifier is None:
        st.error("🚫 **CRITICAL ERROR**: No classification engines available.")
        st.error(f"**Error Details**: {ss.CLASSIFIER_ERROR}")
        st.stop()

    # Display startup warnings if needed
    if ss.CLASSIFIER_ERROR and ss.TelecomContractClassifier is not None:
        st.warning(f"⚠️ Classifier limitations: {ss.CLASSIFIER_ERROR}")
    if ss.LLAMA_ERROR:
        st.info(f"ℹ️ LLaMA unavailable: {ss.LLAMA_ERROR}")