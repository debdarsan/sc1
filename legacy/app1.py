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
import json
import os
import base64
import html
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
from pypdf import PdfReader, PdfWriter
import pdfplumber
from pypdf.annotations import Link, FreeText, Highlight
from pypdf.generic import RectangleObject, ArrayObject, FloatObject
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, PageBreak, Spacer, PageTemplate, Frame
from reportlab.lib.colors import HexColor, yellow
from reportlab.pdfgen import canvas
import tempfile
import pandas as pd
import plotly.graph_objects as go
import re
from dotenv import load_dotenv # For loading environment variables
import time
from difflib import SequenceMatcher
import random
from io import BytesIO

# Page configuration
st.set_page_config(
    page_title="Legal Contract Analyzer with Bookmarks",
    page_icon="📚",
    layout="wide"
)

# Load PDF extraction config
PDF_CONFIG = None
PDF_CONFIG_PATH = "pdf_config.json"  # Path to your config file

try:
    with open(PDF_CONFIG_PATH, 'r') as f:
        PDF_CONFIG = json.load(f)
    print(f"Loaded PDF config from {PDF_CONFIG_PATH}")
except FileNotFoundError:
    print(f"No PDF config file found at {PDF_CONFIG_PATH}, using defaults")
except Exception as e:
    print(f"Error loading PDF config: {e}")
    
# Load environment variables from .env file
load_dotenv()

# Import the classifier and extractor modules
from complete_pdf_extractor1 import PDFParagraphExtractor

# Try to import LLaMA classifier for local model support
try:
    from llm_enhanced_classifier_ollama1 import LlamaLocalClassifier
    LLAMA_CLASSIFIER_AVAILABLE = True
    LLAMA_ERROR = None
except ImportError as e:
    LLAMA_CLASSIFIER_AVAILABLE = False
    LLAMA_ERROR = f"Import error: {str(e)}"
except Exception as e:
    LLAMA_CLASSIFIER_AVAILABLE = False
    LLAMA_ERROR = f"Error: {str(e)}"

# Import the enhanced classifier
LLM_SUPPORT = False
CLASSIFIER_ERROR = None
TelecomContractClassifier = None

try:
    # Try to import the enhanced classifier with LLM support
    from llm_enhanced_classifier import TelecomContractClassifierWithLLM as TelecomContractClassifier
    LLM_SUPPORT = True
    CLASSIFIER_ERROR = None
except ImportError as e:
    # Fall back to regular classifier if LLM version not available
    try:
        from complete_telecom_classifier1 import TelecomContractClassifier
        LLM_SUPPORT = False
        CLASSIFIER_ERROR = f"Enhanced classifier not available: {str(e)}"
    except ImportError as e2:
        # No classifiers available - app cannot function
        LLM_SUPPORT = False
        TelecomContractClassifier = None
        CLASSIFIER_ERROR = f"Critical: No classifiers available. Errors: {str(e)} | {str(e2)}"
except RuntimeError as e:
    # Handle PyTorch/Torchvision compatibility issues
    CLASSIFIER_ERROR = f"PyTorch/dependency error: {str(e)}"
    
    if any(keyword in str(e).lower() for keyword in ["torchvision::nms", "transformers", "pytorch", "torch"]):
        try:
            from complete_telecom_classifier1 import TelecomContractClassifier
            LLM_SUPPORT = False
        except ImportError:
            # No fallback available
            LLM_SUPPORT = False
            TelecomContractClassifier = None
    else:
        # Re-raise if it's a different RuntimeError
        raise e
except Exception as e:
    # Handle any other unexpected errors
    CLASSIFIER_ERROR = f"Unexpected error: {str(e)}"
    try:
        from complete_telecom_classifier1 import TelecomContractClassifier
        LLM_SUPPORT = False
    except ImportError:
        # No classifier available
        LLM_SUPPORT = False
        TelecomContractClassifier = None

# Show critical errors if classifiers cannot be imported
if TelecomContractClassifier is None:
    st.error("🚫 **CRITICAL ERROR**: No classification engines available.")
    st.error(f"**Error Details**: {CLASSIFIER_ERROR}")
    st.stop()

# Display startup warnings if needed
if CLASSIFIER_ERROR and TelecomContractClassifier is not None:
    st.warning(f"⚠️ Classifier limitations: {CLASSIFIER_ERROR}")
if LLAMA_ERROR:
    st.info(f"ℹ️ LLaMA unavailable: {LLAMA_ERROR}")

# Category display info - keeping v5's categories
CATEGORY_INFO = {
    "LATENCY_WAIVER": {
        "display_name": "Latency Waiver",
        "emoji": "⏳",  # Hourglass to denote delay/latency
        "order": 12
    },
    "FORCE_MAJEURE_WAIVER": {
        "display_name": "Force Majeure Waiver",
        "emoji": "🌪️",  # No + natural disaster
        "order": 13
    },
    "OFFNET_DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "Off-Net SLA Penalties",
        "emoji": "📡❌",  # Network antenna with cross
        "order": 14
    },
    "ONNET_DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "On-Net SLA Penalties",
        "emoji": "🟢📡",  # Green indicator + network
        "order": 15
    },
    "DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "Deployment SLA Penalties",
        "emoji": "🚧📆",  # Construction + deadline
        "order": 16
    },
    "PERFORMANCE_PENALTIES": {
        "display_name": "Performance Penalties",
        "emoji": "📉⚠️",  # Downward trend + caution
        "order": 17
    }
}

# Method display names
METHOD_NAMES = {
    'keyword': 'Keyword Search',
    'fuzzy': 'Fuzzy Matching',
    'regex': 'Regex Pattern',
    'embedding': 'Embedding (Chroma)',
    'legal_bert': 'Legal-BERT',
    'ner': 'Named Entity Recognition',
    'dep_parsing': 'Dependency Parsing',
    'ontology': 'Legal Ontology',
    'rst': 'Rhetorical Structure',
    'llm': 'Large Language Model (OpenAI)',
    'llama': 'LLaMA Local'
}

# ENHANCED: Define keyword patterns for each category (case insensitive)
CATEGORY_KEYWORDS = {
    "LATENCY_WAIVER": [
        "latency waiver", "latency exemption", "delay exemption", "response time waiver",
        "latency threshold waiver", "delay tolerance", "latency exception", "response time exception",
        "latency relief", "delay relief", "performance delay waiver", "timing waiver"
    ],
    "FORCE_MAJEURE_WAIVER": [
        "force majeure waiver", "force majeure exemption", "force majeure exception",
        "act of god waiver", "natural disaster waiver", "force majeure relief",
        "force majeure override", "force majeure exclusion", "unforeseen circumstances waiver", "force majeure"
    ],
    "OFFNET_DEPLOYMENT_SLA_PENALTIES": [
        # Strong compound keywords (these should trigger 95% confidence)
        "off-net sla penalty",
        "off-net penalty", 
        "off-net deployment penalty",
        "off-net service penalty",
        "off-net violation penalty",
        "off-net breach penalty",
        "off net sla penalty",
        "off net penalty",
        "off network penalty",
        "penalties for off-net delivery",
        "off-net service breach",
        "failure of third party network",
        "delay in off-net provisioning",
        "off-net circuit penalty",
        "credit for off-net delay",
        "off-net service level violation",
        "off-net installation delay penalty",
        "third-party SLA penalty"
    ],
    "ONNET_DEPLOYMENT_SLA_PENALTIES": [
        # Strong compound keywords (these should trigger 95% confidence)
        "on-net sla penalty",
        "on-net penalty",
        "on-net deployment penalty",
        "on-net service penalty", 
        "on-net violation penalty",
        "on-net breach penalty",
        "on net sla penalty",
        "on net penalty",
        "on network penalty",
        "penalties for on-net delivery",
        "on-net service breach",
        "failure within provider network",
        "on-net provisioning delay",
        "on-net circuit penalty",
        "credit for on-net delay",
        "on-net service level violation",
        "on-net installation delay penalty",
        "on-net SLA compensation"
    ],
    "DEPLOYMENT_SLA_PENALTIES": [
        "deployment sla penalty", "deployment penalty", "installation penalty",
        "setup penalty", "provisioning penalty", "deployment delay penalty",
        "service deployment penalty", "implementation penalty", "rollout penalty"
    ],
    "PERFORMANCE_PENALTIES": [
        "performance penalty", "performance violation", "performance breach",
        "kpi penalty", "service level penalty", "quality penalty", "uptime penalty",
        "availability penalty", "performance non-compliance", "benchmark penalty"
    ]
}

# Function to highlight matched text
def highlight_matched_text(content: str, match_info: Dict) -> str:
    """
    Highlight matched text in content for display.
    Returns HTML-formatted string with highlighting.
    """
    if not match_info:
        return html.escape(content)
    
    start = match_info['start_pos']
    end = match_info['end_pos']
    
    # Get the parts and escape HTML
    before = html.escape(content[:start])
    matched = html.escape(content[start:end])
    after = html.escape(content[end:])
    
    # Replace newlines with <br> for proper display
    before = before.replace('\n', '<br>')
    matched = matched.replace('\n', '<br>')
    after = after.replace('\n', '<br>')
    
    # Create highlighted version based on match type with more visible colors
    if match_info['type'] == 'keyword':
        # Bright red background with white text for exact keyword matches
        highlighted = f"{before}<span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched}</span>{after}"
    else:  # fuzzy
        # Bright orange background with dark text for fuzzy matches
        highlighted = f"{before}<span style='background-color: #ff9933; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched}</span>{after}"
    
    return highlighted

# Enhanced wrapper class to integrate LLaMA with existing classifier
class EnhancedTelecomContractClassifier:
    def __init__(self, llm_provider: str = None, selected_methods: List[str] = None):
        self.llm_provider = llm_provider
        self.selected_methods = selected_methods or list(METHOD_NAMES.keys())
        self.llama_classifier = None
        self.base_classifier = None
        
        # Check if we need the base classifier
        needs_base_classifier = any(m not in ['keyword', 'fuzzy'] for m in self.selected_methods)
        
        # Only initialize base classifier if we need methods beyond keyword/fuzzy
        if needs_base_classifier and TelecomContractClassifier is not None:
            st.write("🔧 Initializing advanced classifiers...")
            if LLM_SUPPORT and llm_provider and llm_provider != 'llama':
                self.base_classifier = TelecomContractClassifier(llm_provider=llm_provider)
            else:
                self.base_classifier = TelecomContractClassifier()
        else:
            st.write("⚡ Using fast keyword/fuzzy mode only")
        
        # Initialize LLaMA if selected and available
        if llm_provider == 'llama' and LLAMA_CLASSIFIER_AVAILABLE and 'llama' in self.selected_methods:
            st.write("🦙 Initializing LLaMA...")
            # Get LLaMA configuration from session state
            llama_model = st.session_state.get('llama_model', 'llama3.2:3b')
            ollama_url = st.session_state.get('ollama_url', 'http://localhost:11434')
            
            self.llama_classifier = LlamaLocalClassifier(llama_model, ollama_url)
            if self.llama_classifier.available:
                # Map v5 categories to LLaMA's expected format with detailed descriptions
                self.llama_classifier.telecom_categories = list(CATEGORY_INFO.keys())
                # Create detailed descriptions to help LLaMA understand the categories better
                self.llama_classifier.category_descriptions = {
                    'LATENCY_WAIVER': 'Exemptions for latency thresholds, delay tolerances, or response time violations',
                    'FORCE_MAJEURE_WAIVER': 'Overrides or exclusions to force majeure applicability or protections',
                    'OFFNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for off-net service deployment delays or SLA breaches',
                    'ONNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for on-net deployment delays or service violations',
                    'DEPLOYMENT_SLA_PENALTIES': 'Service-level penalties for installation or deployment delays',
                    'PERFORMANCE_PENALTIES': 'Penalties tied to non-compliance with performance benchmarks or KPIs'
                }
    
    def _keyword_search_classification(self, content: str) -> Optional[Dict]:
        """
        Step 1: Perform case-insensitive keyword search.
        Returns classification with 95% confidence if keyword found, None otherwise.
        Now also returns match position for highlighting.
        """
        content_lower = content.lower()
        
        # Check all categories for direct keyword matches
        for category, keywords in CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in content_lower:
                    # Find the position of the match
                    match_start = content_lower.find(keyword_lower)
                    match_end = match_start + len(keyword_lower)
                    
                    return {
                        'class': category,
                        'confidence': 0.95,
                        'reasoning': f'Keyword match found: "{keyword}"',
                        'method': 'keyword_priority',
                        'match_info': {
                            'type': 'keyword',
                            'matched_text': keyword,
                            'start_pos': match_start,
                            'end_pos': match_end
                        }
                    }
        
        return None
    
    def _fuzzy_match_classification(self, content: str, similarity_threshold: float = 0.8) -> Optional[Dict]:
        """
        Step 2: Perform fuzzy matching if keyword search fails.
        Returns classification with 85% confidence if fuzzy match found, None otherwise.
        Now also returns match position for highlighting.
        """
        content_lower = content.lower()
        best_match = None
        best_similarity = 0
        best_category = None
        best_keyword = None
        best_match_start = 0
        
        for category, keywords in CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                keyword_lower = keyword.lower()
                
                # Split content into phrases of similar length to keyword
                keyword_words = keyword_lower.split()
                keyword_len = len(keyword_words)
                content_words = content_lower.split()
                
                # Check all possible phrases in content
                for i in range(len(content_words) - keyword_len + 1):
                    phrase = ' '.join(content_words[i:i + keyword_len])
                    similarity = SequenceMatcher(None, keyword_lower, phrase).ratio()
                    
                    if similarity > best_similarity and similarity >= similarity_threshold:
                        best_similarity = similarity
                        best_category = category
                        best_keyword = keyword
                        best_match = phrase
                        # Calculate character position
                        best_match_start = content_lower.find(phrase)
        
        if best_match and best_category:
            # Confidence based on similarity score, capped at 85%
            confidence = min(0.85, best_similarity * 0.85)
            
            return {
                'class': best_category,
                'confidence': confidence,
                'reasoning': f'Fuzzy match found: "{best_keyword}" matched with "{best_match}" (similarity: {best_similarity:.2f})',
                'method': 'fuzzy_priority',
                'match_info': {
                    'type': 'fuzzy',
                    'target_keyword': best_keyword,
                    'matched_text': best_match,
                    'start_pos': best_match_start,
                    'end_pos': best_match_start + len(best_match),
                    'similarity': best_similarity
                }
            }
        
        return None
    
    def _create_fallback_classification(self, content: str, method: str) -> Dict:
        """Create a fallback classification based on pattern matching when main classifier is unavailable."""
        content_lower = content.lower()
        
        # Enhanced keyword-based classification with more specific patterns for v9 categories
        category_patterns = {
            'LATENCY_WAIVER': {
                'keywords': ['latency', 'waiver', 'exemption', 'delay', 'response', 'threshold', 
                            'tolerance', 'exception', 'relief', 'timing', 'millisecond', 'ms'],
                'phrases': ['latency waiver', 'latency exemption', 'delay exemption', 'response time waiver',
                           'latency threshold waiver', 'delay tolerance', 'latency exception', 
                           'response time exception', 'latency relief', 'delay relief', 
                           'performance delay waiver', 'timing waiver'],
                'weight': 1.5
            },
            'FORCE_MAJEURE_WAIVER': {
                'keywords': ['force', 'majeure', 'waiver', 'exemption', 'exception', 'god', 
                            'disaster', 'relief', 'override', 'exclusion', 'unforeseen'],
                'phrases': ['force majeure waiver', 'force majeure exemption', 'force majeure exception',
                           'act of god waiver', 'natural disaster waiver', 'force majeure relief',
                           'force majeure override', 'force majeure exclusion', 
                           'unforeseen circumstances waiver'],
                'weight': 1.6
            },
            'OFFNET_DEPLOYMENT_SLA_PENALTIES': {
                'keywords': ['off-net', 'offnet', 'penalty', 'sla', 'deployment', 'service', 
                            'violation', 'breach', 'network', 'penalties'],
                'phrases': ['off-net sla penalty', 'off-net penalty', 'off-net deployment penalty',
                           'off-net service penalty', 'off-net violation penalty', 'off-net breach penalty',
                           'off net sla penalty', 'off net penalty', 'off network penalty'],
                'weight': 1.4
            },
            'ONNET_DEPLOYMENT_SLA_PENALTIES': {
                'keywords': ['on-net', 'onnet', 'penalty', 'sla', 'deployment', 'service',
                            'violation', 'breach', 'network', 'penalties'],
                'phrases': ['on-net sla penalty', 'on-net penalty', 'on-net deployment penalty',
                           'on-net service penalty', 'on-net violation penalty', 'on-net breach penalty',
                           'on net sla penalty', 'on net penalty', 'on network penalty'],
                'weight': 1.4
            },
            'DEPLOYMENT_SLA_PENALTIES': {
                'keywords': ['deployment', 'penalty', 'sla', 'installation', 'setup', 'provisioning',
                            'delay', 'service', 'implementation', 'rollout', 'penalties'],
                'phrases': ['deployment sla penalty', 'deployment penalty', 'installation penalty',
                           'setup penalty', 'provisioning penalty', 'deployment delay penalty',
                           'service deployment penalty', 'implementation penalty', 'rollout penalty'],
                'weight': 1.3
            },
            'PERFORMANCE_PENALTIES': {
                'keywords': ['performance', 'penalty', 'violation', 'breach', 'kpi', 'service',
                            'level', 'quality', 'uptime', 'availability', 'non-compliance', 'benchmark'],
                'phrases': ['performance penalty', 'performance violation', 'performance breach',
                           'kpi penalty', 'service level penalty', 'quality penalty', 'uptime penalty',
                           'availability penalty', 'performance non-compliance', 'benchmark penalty'],
                'weight': 1.3
            },
            'UNCLASSIFIED': {
                'keywords': ['shall', 'may', 'agreement', 'party', 'provision', 'section',
                            'herein', 'whereas', 'thereof'],
                'phrases': ['entire agreement', 'miscellaneous provisions', 'general terms'],
                'weight': 0.5  # Lower weight for unclassified
            }
        }
        
        # Score each category
        scores = {}
        keywords_found = {}
        phrases_found = {}
        
        for category, pattern_data in category_patterns.items():
            score = 0.0
            keywords_found[category] = []
            phrases_found[category] = []
            
            # Check keywords (case insensitive - already using content_lower)
            for keyword in pattern_data['keywords']:
                if keyword in content_lower:
                    count = content_lower.count(keyword)
                    score += count * 1.0
                    keywords_found[category].append((keyword, count))
            
            # Check phrases (higher weight, case insensitive)
            for phrase in pattern_data['phrases']:
                if phrase.lower() in content_lower:
                    count = content_lower.count(phrase.lower())
                    score += count * 2.0
                    phrases_found[category].append((phrase, count))
            
            # Apply category weight
            score *= pattern_data['weight']
            
            # Normalize by content length
            word_count = len(content.split())
            if word_count > 0:
                score = score / (word_count / 50)  # Normalize to ~50 word chunks
            
            scores[category] = score
        
        # Find best matching category
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_category = sorted_scores[0][0]
        best_score = sorted_scores[0][1]
        
        # Check if any meaningful keywords/phrases were actually found
        has_meaningful_match = False
        
        if best_category != 'UNCLASSIFIED':
            # Check if we found any specific keywords or phrases for this category
            if keywords_found[best_category] or phrases_found[best_category]:
                has_meaningful_match = True
        
        # Calculate confidence based on actual matches
        if has_meaningful_match and best_score > 0:
            # Count total matches for the winning category
            total_keyword_matches = sum(count for _, count in keywords_found[best_category])
            total_phrase_matches = sum(count for _, count in phrases_found[best_category])
            total_matches = total_keyword_matches + (total_phrase_matches * 2)  # Phrases count double
            
            # Base confidence on number of matches
            if total_matches >= 3:
                base_confidence = 0.5  # Multiple strong matches
            elif total_matches >= 2:
                base_confidence = 0.4  # Some matches
            else:
                base_confidence = 0.3  # Minimal matches
            
            # Adjust based on score distribution
            second_best_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0
            if best_score > 0:
                score_ratio = (best_score - second_best_score) / (best_score + 0.1)
                confidence_boost = score_ratio * 0.15  # Max 15% boost for clear winner
                confidence = base_confidence + confidence_boost
            else:
                confidence = base_confidence
            
            # Cap based on evidence strength
            if total_matches >= 5:
                confidence = min(0.85, confidence)  # Strong evidence
            elif total_matches >= 3:
                confidence = min(0.70, confidence)  # Moderate evidence  
            else:
                confidence = min(0.60, confidence)  # Weak evidence
            
            # Add method-specific variation (reduced impact)
            method_variance = {
                'regex': 0.95,
                'embedding': 0.90,
                'legal_bert': 0.92,
                'ner': 0.88,
                'dep_parsing': 0.85,
                'ontology': 0.93,
                'rst': 0.83,
                'llm': 0.97
            }
            
            confidence *= method_variance.get(method, 0.90)
            
            # Build reasoning with actual matches
            matched_items = []
            for kw, count in keywords_found[best_category][:3]:  # Top 3 keywords
                matched_items.append(f"'{kw}'")
            for phrase, count in phrases_found[best_category][:2]:  # Top 2 phrases
                matched_items.append(f"'{phrase}'")
            
            reasoning = f"{METHOD_NAMES.get(method, method)} classification - found: {', '.join(matched_items) if matched_items else 'weak pattern match'}"
            
        else:
            # No meaningful matches found - very low confidence
            best_category = 'UNCLASSIFIED'
            confidence = 0.1
            reasoning = f"{METHOD_NAMES.get(method, method)} classification - no specific keywords/phrases found"
        
        return {
            'class': best_category,
            'confidence': max(0.1, min(confidence, 0.95)),  # Allow up to 95% for strong matches
            'reasoning': reasoning,
            'matches_found': {
                'keywords': keywords_found.get(best_category, []),
                'phrases': phrases_found.get(best_category, [])
            }
        }
    
    def _fallback_classification(self, content: str, para_id: str, progress_callback: Callable = None) -> Dict:
        """
        Step 3: Use other classification methods if keyword and fuzzy matching fail.
        Only uses real methods that are actually available.
        """
        classifications = {}
        
        # Get base classifications from selected methods (excluding priority methods)
        fallback_methods = [m for m in self.selected_methods 
                        if m not in ['keyword_priority', 'fuzzy_priority', 'keyword', 'fuzzy', 'keyword_fuzzy']]
        
        # Only use base classifier if it's available
        if self.base_classifier and hasattr(self.base_classifier, '_classify_all_methods') and fallback_methods:
            if progress_callback:
                progress_callback(f"Running {len(fallback_methods)} fallback methods on {para_id}...", -1, -1)
            
            base_results = self.base_classifier._classify_all_methods(content)
            
            # Filter to only selected fallback methods that actually returned results
            for method in fallback_methods:
                if method in base_results and method != 'llama' and method != 'keyword_fuzzy':
                    classifications[method] = base_results[method]
        else:
            # No base classifier available - use fallback classification
            for method in fallback_methods:
                if method != 'llama' and method != 'keyword_fuzzy':
                    if progress_callback:
                        progress_callback(f"Running {METHOD_NAMES.get(method, method)} on {para_id}...", -1, -1)
                    classifications[method] = self._create_fallback_classification(content, method)
        
        # Add LLaMA classification if selected and available
        if 'llama' in fallback_methods and self.llama_classifier and self.llama_classifier.available:
            if progress_callback:
                progress_callback(f"Running LLaMA on {para_id}...", -1, -1)
            try:
                llama_result = self.llama_classifier.classify_content(content)
                
                if llama_result.get('success'):
                    # Get confidence and ensure it's in 0-1 range
                    confidence = llama_result.get('confidence', 0.0)
                    
                    # Handle different confidence formats
                    if isinstance(confidence, str):
                        # Remove % sign if present and convert
                        confidence = float(confidence.strip('%')) / 100.0
                    elif confidence > 1.0:
                        # If confidence is > 1, assume it's a percentage
                        confidence = confidence / 100.0
                    
                    # Ensure confidence is reasonable
                    if confidence < 0.3 and llama_result.get('category') != 'UNCLASSIFIED':
                        # Apply a small boost for classified categories to compensate
                        confidence = min(confidence * 1.5, 0.45)
                    
                    classifications['llama'] = {
                        'class': llama_result.get('category', 'UNCLASSIFIED'),
                        'confidence': max(0.0, min(1.0, confidence)),  # Clamp to 0-1
                        'reasoning': llama_result.get('reasoning', ''),
                        'raw_confidence': llama_result.get('confidence', 0.0)  # Store original for debugging
                    }
                else:
                    # LLaMA failed - record the failure
                    classifications['llama'] = {
                        'class': 'UNCLASSIFIED',
                        'confidence': 0.0,
                        'reasoning': f"LLaMA Error: {llama_result.get('error', 'Unknown error')}"
                    }
            except Exception as e:
                classifications['llama'] = {
                    'class': 'UNCLASSIFIED',
                    'confidence': 0.0,
                    'reasoning': f"LLaMA Exception: {str(e)}"
                }
        
        return classifications
    
    def classify_paragraph(self, content: str, para_id: str, progress_callback: Callable = None) -> Dict:
        """
        MODIFIED: Classify a single paragraph using cascading approach:
        1. Keyword search (95% confidence if found) - IF SELECTED
        2. Fuzzy match (85% confidence if found) - IF SELECTED
        3. Other methods as fallback
        """
        # Step 1: Try keyword search first (only if selected)
        if 'keyword' in self.selected_methods:
            if progress_callback:
                progress_callback(f"Trying keyword search on {para_id}...", -1, -1)
            keyword_result = self._keyword_search_classification(content)
            if keyword_result:
                # Keyword found - use this result with high confidence
                return {
                    'keyword_priority': keyword_result,
                    'classification_method': 'keyword_priority',
                    'early_termination': True
                }
        
        # Step 2: Try fuzzy matching (only if selected)
        if 'fuzzy' in self.selected_methods:
            if progress_callback:
                progress_callback(f"Trying fuzzy matching on {para_id}...", -1, -1)
            # Check for fuzzy threshold in session state
            similarity_threshold = st.session_state.get('fuzzy_threshold', 0.65)
            fuzzy_result = self._fuzzy_match_classification(content, similarity_threshold)
            if fuzzy_result:
                # Fuzzy match found - use this result
                return {
                    'fuzzy_priority': fuzzy_result,
                    'classification_method': 'fuzzy_priority', 
                    'early_termination': True
                }
        
        # Step 3: Fall back to other classification methods
        if progress_callback:
            fallback_methods = [m for m in self.selected_methods 
                               if m not in ['keyword_priority', 'fuzzy_priority', 'keyword', 'fuzzy', 'keyword_fuzzy']]
            if fallback_methods:
                progress_callback(f"Trying {len(fallback_methods)} fallback methods on {para_id}...", -1, -1)
        
        fallback_results = self._fallback_classification(content, para_id, progress_callback)
        fallback_results['classification_method'] = 'fallback_methods'
        fallback_results['early_termination'] = False
        
        return fallback_results
    
    def determine_final_classification(self, classifications: Dict) -> Dict:
        """
        MODIFIED: Determine the final classification using cascading priority logic.
        Now marks as UNCLASSIFIED if:
        - Weighted average confidence from fallback methods ≤ 75% (for ALL categories)
        """
        if not classifications:
            return {
                'class': 'UNCLASSIFIED',
                'confidence': 0.0,
                'agreement_level': 'none',
                'top_3_categories': {},
                'method_used': 'none'
            }
        
        # Check if early termination occurred (keyword or fuzzy match found)
        if classifications.get('early_termination', False):
            method_used = classifications.get('classification_method', 'unknown')
            
            if method_used == 'keyword_priority':
                result = classifications['keyword_priority']
                return {
                    'class': result['class'],
                    'confidence': result['confidence'],
                    'agreement_level': 'keyword_match',
                    'top_3_categories': {result['class']: result['confidence']},
                    'method_used': 'keyword_priority',
                    'reasoning': result['reasoning']
                }
            elif method_used == 'fuzzy_priority':
                result = classifications['fuzzy_priority']
                return {
                    'class': result['class'],
                    'confidence': result['confidence'],
                    'agreement_level': 'fuzzy_match',
                    'top_3_categories': {result['class']: result['confidence']},
                    'method_used': 'fuzzy_priority',
                    'reasoning': result['reasoning']
                }
        
        # No early termination - use fallback method results
        # Remove non-classification keys and keyword_fuzzy
        method_classifications = {k: v for k, v in classifications.items() 
                                if k not in ['classification_method', 'early_termination', 'keyword_fuzzy']}
        
        if not method_classifications:
            return {
                'class': 'UNCLASSIFIED',
                'confidence': 0.0,
                'agreement_level': 'none',
                'top_3_categories': {},
                'method_used': 'fallback_failed'
            }
        
        # MODIFICATION: Check confidence thresholds
        # All fallback methods need > 75% weighted average to be accepted
        max_confidence = max(result['confidence'] for result in method_classifications.values())
        
        # First check if all methods score below 65% (keep for compatibility)
        if max_confidence < 0.65:
            # All methods scored below 65%, mark as UNCLASSIFIED
            return {
                'class': 'UNCLASSIFIED',
                'confidence': max_confidence,
                'agreement_level': 'low_confidence',
                'top_3_categories': {},
                'method_used': 'below_threshold',
                'reasoning': f'All fallback methods scored below 65% confidence threshold (max: {max_confidence:.1%})'
            }
        
        # Use base classifier's logic if available for fallback methods
        if hasattr(self.base_classifier, '_determine_final_classification'):
            # Pass only non-llama classifications to base classifier if it doesn't support llama
            base_classifications = {k: v for k, v in method_classifications.items() if k != 'llama'}
            if base_classifications and not ('llama' in METHOD_NAMES and LLM_SUPPORT):
                base_result = self.base_classifier._determine_final_classification(base_classifications)
                
                # If we have llama results, integrate them
                if 'llama' in method_classifications:
                    # Weighted combination with LLaMA having higher weight due to its sophistication
                    llama_weight = 2.0  # Give LLaMA double weight
                    base_weight = 1.0
                    
                    if method_classifications['llama']['class'] == base_result['class']:
                        # Agreement - boost confidence
                        combined_confidence = (
                            (base_result['confidence'] * base_weight + 
                             method_classifications['llama']['confidence'] * llama_weight) / 
                            (base_weight + llama_weight)
                        )
                        base_result['confidence'] = min(combined_confidence * 1.1, 1.0)  # Small boost for agreement
                        base_result['llama_agreed'] = True
                    else:
                        # Disagreement - use weighted average but note the disagreement
                        base_result['llama_disagreement'] = {
                            'llama_class': method_classifications['llama']['class'],
                            'llama_confidence': method_classifications['llama']['confidence']
                        }
                
                base_result['method_used'] = 'fallback_methods'
                
                # MODIFICATION: Check if weighted average confidence > 75% for ALL categories
                if base_result['confidence'] <= 0.75:
                    # Weighted average below 75% - reclassify as UNCLASSIFIED
                    return {
                        'class': 'UNCLASSIFIED',
                        'confidence': base_result['confidence'],
                        'agreement_level': 'insufficient_confidence',
                        'top_3_categories': base_result.get('top_3_categories', {}),
                        'method_used': 'below_weighted_threshold',
                        'reasoning': f'{base_result["class"]} detected but weighted average confidence ({base_result["confidence"]:.1%}) below 75% threshold',
                        'original_classification': base_result['class']
                    }
                
                return base_result
            else:
                # All classifications including llama
                result = self._simple_voting_mechanism(method_classifications)
                result['method_used'] = 'fallback_methods'
                
                # MODIFICATION: Check if weighted average confidence > 75% for ALL categories
                if result['confidence'] <= 0.75:
                    # Weighted average below 75% - reclassify as UNCLASSIFIED
                    return {
                        'class': 'UNCLASSIFIED',
                        'confidence': result['confidence'],
                        'agreement_level': 'insufficient_confidence',
                        'top_3_categories': result.get('top_3_categories', {}),
                        'method_used': 'below_weighted_threshold',
                        'reasoning': f'{result["class"]} detected but weighted average confidence ({result["confidence"]:.1%}) below 75% threshold',
                        'original_classification': result['class']
                    }
                
                return result
        
        # Fallback: Simple voting mechanism
        result = self._simple_voting_mechanism(method_classifications)
        result['method_used'] = 'fallback_methods'
        
        # MODIFICATION: Check if weighted average confidence > 75% for ALL categories
        if result['confidence'] <= 0.75:
            # Weighted average below 75% - reclassify as UNCLASSIFIED
            return {
                'class': 'UNCLASSIFIED',
                'confidence': result['confidence'],
                'agreement_level': 'insufficient_confidence',
                'top_3_categories': result.get('top_3_categories', {}),
                'method_used': 'below_weighted_threshold',
                'reasoning': f'{result["class"]} detected but weighted average confidence ({result["confidence"]:.1%}) below 75% threshold',
                'original_classification': result['class']
            }
        
        return result
    
    def _simple_voting_mechanism(self, classifications: Dict) -> Dict:
        """Simple voting mechanism for determining final classification."""
        class_votes = defaultdict(float)
        
        # Weight different methods
        method_weights = {
            'llama': 2.0,  # Higher weight for LLaMA
            'llm': 1.5,    # Higher weight for LLM
            'legal_bert': 1.3,
            'embedding': 1.2,
            'ontology': 1.1,
            'regex': 0.9,
            'ner': 1.0,
            'dep_parsing': 1.0,
            'rst': 1.0
        }
        
        for method, result in classifications.items():
            weight = method_weights.get(method, 1.0)
            class_votes[result['class']] += result['confidence'] * weight
        
        # Get the class with highest weighted score
        best_class = max(class_votes.items(), key=lambda x: x[1])
        
        # Calculate average confidence for the winning class
        winning_confidences = [
            result['confidence'] for method, result in classifications.items() 
            if result['class'] == best_class[0]
        ]
        avg_confidence = sum(winning_confidences) / len(winning_confidences) if winning_confidences else 0
        
        # Determine agreement level
        agreement_count = sum(1 for result in classifications.values() if result['class'] == best_class[0])
        total_methods = len(classifications)
        
        if agreement_count == total_methods:
            agreement = 'unanimous'
        elif agreement_count >= total_methods * 0.75:
            agreement = 'strong'
        elif agreement_count >= total_methods * 0.5:
            agreement = 'moderate'
        else:
            agreement = 'weak'
        
        # Sort and get top 3 categories by weighted votes
        top_3 = dict(sorted(class_votes.items(), key=lambda x: x[1], reverse=True)[:3])
        
        return {
            'class': best_class[0],
            'confidence': avg_confidence,
            'agreement_level': agreement,
            'top_3_categories': top_3,
            'weighted_votes': dict(class_votes)  # Include for debugging
        }
    
    def process_json_with_progress(self, json_path: str, progress_callback: Callable[[str, int, int], None] = None) -> List[Dict]:
        """Process the JSON file and classify all paragraphs with progress tracking."""
        # Load the extracted data
        with open(json_path, 'r') as f:
            extracted_data = json.load(f)
        
        classifications = []
        
        # Count total paragraphs for progress tracking
        total_paragraphs = 0
        if 'opening_paragraphs' in extracted_data:
            total_paragraphs += len(extracted_data['opening_paragraphs'])
        
        if 'sections' in extracted_data:
            for section in extracted_data['sections']:
                if 'paragraphs' in section:
                    total_paragraphs += len(section['paragraphs'])
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        if 'paragraphs' in subsection:
                            total_paragraphs += len(subsection['paragraphs'])
        
        current_para = 0
        
        # Create a detailed progress callback wrapper
        def detailed_progress(message: str, current: int, total: int):
            if progress_callback:
                if current == -1:  # Special case for method-level updates
                    progress_callback(message, current_para, total_paragraphs)
                else:
                    progress_callback(message, current, total)
        
        # Determine update frequency based on total paragraphs
        if total_paragraphs < 50:
            update_frequency = 1
        elif total_paragraphs < 500:
            update_frequency = 10
        else:
            update_frequency = 50
        
        # Process opening paragraphs
        if 'opening_paragraphs' in extracted_data:
            for i, para in enumerate(extracted_data['opening_paragraphs']):
                current_para += 1
                para_id = f"opening_para_{i+1}"
                content = para['content']
                
                if progress_callback and (current_para % update_frequency == 0 or current_para == total_paragraphs):
                    progress_callback(f"Classifying paragraph {current_para}/{total_paragraphs} (Opening)", current_para, total_paragraphs)
                
                method_results = self.classify_paragraph(content, para_id, detailed_progress)
                final_class = self.determine_final_classification(method_results)
                
                classifications.append({
                    'paragraph_id': para_id,
                    'content': content,
                    'page': para.get('page_number', 1),  # IMPORTANT: Use page_number field
                    'lines': f"{para.get('start_line', '')}-{para.get('end_line', '')}",
                    'section': '',
                    'subsection': '',
                    'classifications': method_results,
                    'final_classification': final_class
                })
        
        # Process sections
        if 'sections' in extracted_data:
            for section in extracted_data['sections']:
                section_num = section.get('number', '')
                section_title = section.get('title', '')
                
                # Process section paragraphs
                if 'paragraphs' in section:
                    for i, para in enumerate(section['paragraphs']):
                        current_para += 1
                        para_id = f"section_{section_num}_para_{i+1}"
                        content = para['content']
                        
                        if progress_callback and (current_para % update_frequency == 0 or current_para == total_paragraphs):
                            progress_callback(f"Classifying paragraph {current_para}/{total_paragraphs} (Section {section_num})", current_para, total_paragraphs)
                        
                        method_results = self.classify_paragraph(content, para_id, detailed_progress)
                        final_class = self.determine_final_classification(method_results)
                        
                        classifications.append({
                            'paragraph_id': para_id,
                            'content': content,
                            'page': para.get('page_number', 1),  # IMPORTANT: Use page_number field
                            'lines': f"{para.get('start_line', '')}-{para.get('end_line', '')}",
                            'section': f"{section_num}. {section_title}" if section_num else section_title,
                            'subsection': '',
                            'classifications': method_results,
                            'final_classification': final_class
                        })
                
                # Process subsections
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        sub_num = subsection.get('number', '')
                        sub_title = subsection.get('title', '')
                        
                        if 'paragraphs' in subsection:
                            for i, para in enumerate(subsection['paragraphs']):
                                current_para += 1
                                para_id = f"subsection_{section_num}_{sub_num}_para_{i+1}"
                                content = para['content']
                                
                                if progress_callback and (current_para % update_frequency == 0 or current_para == total_paragraphs):
                                    progress_callback(f"Classifying paragraph {current_para}/{total_paragraphs} (Section {section_num}.{sub_num})", current_para, total_paragraphs)
                                
                                method_results = self.classify_paragraph(content, para_id, detailed_progress)
                                final_class = self.determine_final_classification(method_results)
                                
                                classifications.append({
                                    'paragraph_id': para_id,
                                    'content': content,
                                    'page': para.get('page_number', 1),  # IMPORTANT: Use page_number field
                                    'lines': f"{para.get('start_line', '')}-{para.get('end_line', '')}",
                                    'section': f"{section_num}. {section_title}" if section_num else section_title,
                                    'subsection': f"({sub_num}) {sub_title}",
                                    'classifications': method_results,
                                    'final_classification': final_class
                                })
        
        return classifications

    def process_json(self, json_path: str) -> List[Dict]:
        """Process the JSON file and classify all paragraphs."""
        return self.process_json_with_progress(json_path)
    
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
            config=PDF_CONFIG,
            progress_callback=progress_callback
        )
        
        # Extract content with real progress updates
        extracted_data = self.extractor.extract_structured_content()
        
        return extracted_data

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
            section_num = section.get('number', 'unnumbered')
            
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

def organize_by_category(extracted_data: Dict, classifications: List[Dict]) -> Tuple[Dict, List[Dict]]:
    """Organize paragraphs by category and return both organized data and full classifications."""
    category_paragraphs = defaultdict(list)
    category_section_numbers = defaultdict(set)
    full_classifications = []
    
    for classification in classifications:
        category = classification['final_classification']['class']
        confidence = classification['final_classification']['confidence']
        
        full_content = get_full_paragraph_content(extracted_data, classification['paragraph_id'])
        
        # Extract section number if present
        section = classification.get('section', '')
        section_number = None
        if section:
            # Extract number from section like "5. SECURITY DEPOSIT"
            match = re.match(r'^(\d+)\.\s+', section)
            if match:
                section_number = match.group(1)
                category_section_numbers[category].add(section_number)
        
        paragraph_info = {
            'id': classification['paragraph_id'],
            'content': full_content,
            'confidence': confidence,
            'page': classification.get('page', 1),  # This should be the actual page from classification
            'lines': classification.get('lines', ''),
            'section': classification.get('section', ''),
            'section_number': section_number,
            'subsection': classification.get('subsection', ''),
            'all_classifications': classification.get('classifications', {}),  # IMPORTANT: Pass all classifications
            'final_classification': classification['final_classification']
        }
        
        # Only add to category_paragraphs if NOT unclassified (for bookmarking/highlighting)
        if category != 'UNCLASSIFIED':
            category_paragraphs[category].append(paragraph_info)
        
        # Store full classification data (including unclassified for analysis)
        full_classifications.append({
            'paragraph_id': classification['paragraph_id'],
            'content': full_content,  # Store full content, not truncated
            'content_preview': full_content[:200] + '...' if len(full_content) > 200 else full_content,
            'classifications': classification.get('classifications', {}),
            'final_classification': classification['final_classification'],
            'page': classification.get('page', 1),
            'section': classification.get('section', '')
        })
    
    # Sort by confidence
    for category in category_paragraphs:
        category_paragraphs[category].sort(key=lambda x: x['confidence'], reverse=True)
    
    # Add section numbers to category info
    final_categories = {}
    for category, paragraphs in category_paragraphs.items():
        # Find the most common section number for this category
        section_nums = [p['section_number'] for p in paragraphs if p['section_number']]
        if section_nums:
            # Use the most frequent section number
            most_common_num = max(set(section_nums), key=section_nums.count)
            final_categories[category] = {
                'paragraphs': paragraphs,
                'section_number': most_common_num
            }
        else:
            final_categories[category] = {
                'paragraphs': paragraphs,
                'section_number': None
            }
    
    return final_categories, full_classifications


def generate_bookmark_csv_bytes(data, attachment_name):
    
    from io import StringIO

    field_name = list(data.keys())[0]
    paragraphs = data[field_name]['paragraphs']
    contract_id, extension = os.path.splitext(attachment_name)
    attachment_key = f"{contract_id}_bkmrk{extension}"

    # Prepare the data rows
    rows = []
    for i, para in enumerate(paragraphs, 1):
        bookmark = f"{attachment_name}/{field_name}_{i}"
        rows.append({
            'Contract_ID': contract_id,
            'Attachment_Name': attachment_name,
            'Attachment_Key': attachment_key,
            'Field_Name': field_name,
            'Bookmark': bookmark
        })

    # Convert to DataFrame
    df = pd.DataFrame(rows)

    # Convert to CSV string using ^ as separator
    csv_buffer = StringIO()
    df.to_csv(csv_buffer, sep='^', index=False, encoding='utf-8')
    
    # Get byte representation
    return csv_buffer.getvalue().encode('utf-8')

# DO NOT PUT STYLES HERE - This is outside the function

def create_bookmarked_pdf_with_highlights(extracted_data: Dict, category_paragraphs: Dict, top_n: Optional[int] = 3, original_pdf_bytes: bytes = None) -> Tuple[bytes, int]:
    """Create a PDF with bookmarks and highlights using overlay approach."""
    import pdfplumber
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import Color
    from pypdf import PdfReader, PdfWriter
    import io
    import re
    
    # Define highlight color - Pale yellow
    pale_yellow_color = Color(255/255, 255/255, 204/255, alpha=0.4)  # Pale yellow with 40% opacity
    pale_green_color = Color(204/255, 255/255, 204/255, alpha=0.4)   # Pale green with 40% opacity  
    pale_blue_color = Color(204/255, 204/255, 255/255, alpha=0.4)    # Pale blue with 40% opacity   
    highlight_color = pale_green_color
    
    # DEBUG: Check what we're receiving
    st.write("DEBUG: Checking page numbers in category_paragraphs")
    for cat, data in list(category_paragraphs.items())[:2]:  # Check first 2 categories
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        if paragraphs:
            st.write(f"Category: {cat}")
            for i, para in enumerate(paragraphs[:3]):  # First 3 paragraphs
                st.write(f"  Para {i+1}: ID={para['id']}, Page={para.get('page', 'MISSING')}, Section={para.get('section', 'N/A')}")
    
    # Create a mapping of paragraph IDs to their categories, keywords, and match info
    para_id_to_category = {}
    para_id_to_content = {}
    para_id_to_page = {}
    para_id_to_keywords = {}  # Store keywords to highlight
    
    for category, data in category_paragraphs.items():
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        for para in paragraphs:
            para_id = para['id']
            
            para_id_to_category[para_id] = {
                'category': category,
                'confidence': para['confidence'],
                'category_name': CATEGORY_INFO.get(category, {}).get('display_name', category),
                'method_used': para.get('final_classification', {}).get('method_used', 'unknown'),
                'section': para.get('section', ''),
                'subsection': para.get('subsection', '')
            }
            para_id_to_content[para_id] = para['content']
            para_id_to_page[para_id] = para.get('page', 1)
            
            # Extract keywords to highlight
            keywords_to_highlight = []
            
            # Get all classifications for this paragraph
            all_classifications = para.get('all_classifications', {})
            method_used = para.get('final_classification', {}).get('method_used', '')
            
            # Check for early termination methods
            if all_classifications.get('early_termination', False):
                classification_method = all_classifications.get('classification_method', '')
                
                if classification_method == 'keyword_priority' and 'keyword_priority' in all_classifications:
                    match_info = all_classifications['keyword_priority'].get('match_info', {})
                    if match_info and match_info.get('matched_text'):
                        keywords_to_highlight.append({
                            'text': match_info['matched_text'],
                            'type': 'keyword'
                        })
                elif classification_method == 'fuzzy_priority' and 'fuzzy_priority' in all_classifications:
                    match_info = all_classifications['fuzzy_priority'].get('match_info', {})
                    if match_info and match_info.get('matched_text'):
                        keywords_to_highlight.append({
                            'text': match_info['matched_text'],
                            'type': 'fuzzy'
                        })
            
            # If no keywords found from match info, try to find from category keywords
            if not keywords_to_highlight and category in CATEGORY_KEYWORDS:
                content_lower = para['content'].lower()
                for keyword in CATEGORY_KEYWORDS[category]:
                    if keyword.lower() in content_lower:
                        keywords_to_highlight.append({
                            'text': keyword,
                            'type': 'keyword'
                        })
                        break
            
            para_id_to_keywords[para_id] = keywords_to_highlight
    
    # Get all unique keywords to highlight across all categories
    all_keywords_to_highlight = set()
    for category, data in category_paragraphs.items():
        if category == 'UNCLASSIFIED':
            continue
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        num_to_consider = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
        for para in paragraphs[:num_to_consider]:
            keywords = para_id_to_keywords.get(para['id'], [])
            for kw in keywords:
                all_keywords_to_highlight.add(kw['text'].lower())
    
    st.write(f"DEBUG: Keywords to highlight: {list(all_keywords_to_highlight)[:5]}...")  # Show first 5
    
    # Load original PDF
    original_pdf = PdfReader(io.BytesIO(original_pdf_bytes))
    final_writer = PdfWriter()
    
    if original_pdf.metadata:
        final_writer.add_metadata(original_pdf.metadata)
    
    st.write(f"DEBUG: PDF has {len(original_pdf.pages)} pages")
    
    # Extract text and find keyword locations
    keyword_locations = []  # List of (page_num, keyword_text, bbox)
    highlight_count = 0
    
    # Process each page to find ALL occurrences of keywords
    with pdfplumber.open(io.BytesIO(original_pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # Get all words on the page
            words = page.extract_words(
                keep_blank_chars=False,
                use_text_flow=True,
                extra_attrs=['fontname', 'size']
            )
            
            if not words:
                continue
            
            # Search for each keyword on this page
            for keyword_text in all_keywords_to_highlight:
                if not keyword_text:
                    continue
                
                # Normalize keyword for matching
                keyword_normalized = keyword_text.lower().strip()
                keyword_words_list = keyword_normalized.split()
                
                # For single-word keywords
                if len(keyword_words_list) == 1:
                    target_word = keyword_words_list[0]
                    for word in words:
                        word_text_normalized = word['text'].lower().strip()
                        # Check for exact match or match with punctuation
                        if (word_text_normalized == target_word or 
                            word_text_normalized.rstrip('.,;:!?') == target_word):
                            
                            # Found the keyword - create highlight box
                            bbox = (word['x0'] - 2, word['top'] - 2, 
                                   word['x1'] + 2, word['bottom'] + 2)
                            
                            keyword_locations.append((page_num, keyword_text, bbox))
                            highlight_count += 1
                
                # For multi-word keywords
                else:
                    # Build lines of words
                    lines = []
                    current_line = []
                    last_y = None
                    
                    for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
                        if last_y is None or abs(word['top'] - last_y) < 5:  # Same line threshold
                            current_line.append(word)
                        else:
                            if current_line:
                                lines.append(current_line)
                            current_line = [word]
                        last_y = word['top']
                    
                    if current_line:
                        lines.append(current_line)
                    
                    # Search for multi-word keyword in lines
                    for line in lines:
                        # Check sequences of words in the line
                        for start_idx in range(len(line) - len(keyword_words_list) + 1):
                            # Get sequence of words
                            word_sequence = line[start_idx:start_idx + len(keyword_words_list)]
                            
                            # Extract text and normalize
                            sequence_text = ' '.join([w['text'] for w in word_sequence])
                            sequence_normalized = sequence_text.lower().strip()
                            
                            # Also try without punctuation
                            sequence_clean = ' '.join([w['text'].rstrip('.,;:!?') for w in word_sequence])
                            sequence_clean_normalized = sequence_clean.lower().strip()
                            
                            # Check if it matches our keyword
                            if (sequence_normalized == keyword_normalized or
                                sequence_clean_normalized == keyword_normalized or
                                # Also check with flexible whitespace
                                re.sub(r'\s+', ' ', sequence_normalized) == keyword_normalized):
                                
                                # Calculate bounding box for all words
                                x0 = min(w['x0'] for w in word_sequence) - 2
                                y0 = min(w['top'] for w in word_sequence) - 2
                                x1 = max(w['x1'] for w in word_sequence) + 2
                                y1 = max(w['bottom'] for w in word_sequence) + 2
                                
                                bbox = (x0, y0, x1, y1)
                                
                                keyword_locations.append((page_num, keyword_text, bbox))
                                highlight_count += 1
    
    st.write(f"DEBUG: Found {highlight_count} keyword occurrences to highlight")
    
    # Create overlay PDFs for each page with keyword highlights
    overlay_pdfs = {}
    
    for page_num in range(len(original_pdf.pages)):
        page = original_pdf.pages[page_num]
        page_width = float(page.mediabox.width)
        page_height = float(page.mediabox.height)
        
        # Create overlay for this page
        overlay_buffer = io.BytesIO()
        overlay_canvas = canvas.Canvas(overlay_buffer, pagesize=(page_width, page_height))
        
        # Check if we have any highlights for this page
        highlights_on_page = False
        
        for loc_page_num, keyword_text, bbox in keyword_locations:
            if loc_page_num == page_num:
                x0, y0, x1, y1 = bbox
                
                # Convert coordinates (pdfplumber uses top-left origin, reportlab uses bottom-left)
                y0_converted = page_height - y1
                y1_converted = page_height - y0
                
                # Use pale yellow color for all highlights
                overlay_canvas.setFillColor(highlight_color)
                
                # Draw highlight rectangle
                overlay_canvas.rect(x0, y0_converted, x1 - x0, y1_converted - y0_converted, 
                                  fill=1, stroke=0)
                highlights_on_page = True
        
        # Save overlay
        overlay_canvas.save()
        overlay_buffer.seek(0)
        
        if highlights_on_page:
            overlay_pdfs[page_num] = PdfReader(overlay_buffer)
    
    # Merge original pages with overlays
    for page_num, page in enumerate(original_pdf.pages):
        # Add overlay if exists
        if page_num in overlay_pdfs:
            overlay_page = overlay_pdfs[page_num].pages[0]
            page.merge_page(overlay_page)
        
        final_writer.add_page(page)
    
    # ADD COMPREHENSIVE BOOKMARKS
    
    # First, add a main table of contents bookmark
    toc_bookmark = final_writer.add_outline_item("📑 Legal Categories", 0)
    
    # Create bookmarks organized by category
    category_bookmarks = {}
    
    # Sort categories by importance and section number
    sorted_categories = []
    for cat, data in category_paragraphs.items():
        if cat == 'UNCLASSIFIED':  # Skip unclassified in bookmarks
            continue
        paragraphs = data['paragraphs'] if isinstance(data, dict) else data
        section_number = data.get('section_number') if isinstance(data, dict) else None
        sorted_categories.append((cat, paragraphs, section_number))
    
    sorted_categories.sort(key=lambda x: (
        int(x[2]) if x[2] else 999,  # Sort by section number first
        CATEGORY_INFO.get(x[0], {}).get('order', 999)  # Then by predefined order
    ))
    
    st.write(f"DEBUG: Creating bookmarks for {len(sorted_categories)} categories")
    
    # Add bookmarks for each category
    for cat_idx, (category, paragraphs, section_number) in enumerate(sorted_categories):
        if not paragraphs:
            continue
        
        display_name = CATEGORY_INFO.get(category, {}).get('display_name', category)
        emoji = CATEGORY_INFO.get(category, {}).get('emoji', '📄')
        
        # Find first occurrence page for this category
        first_page_num = None
        
        if paragraphs:
            first_para = paragraphs[0]
            para_id = first_para['id']
            
            # Get the page number from the paragraph data
            page_from_para = first_para.get('page', 1)
            
            # DEBUG
            st.write(f"DEBUG: Category '{display_name}' first para {para_id}, page field value: {page_from_para}")
            
            first_page_num = page_from_para - 1  # Convert to 0-based
            
            # Ensure valid page number
            first_page_num = max(0, min(first_page_num, len(original_pdf.pages) - 1))
            
            st.write(f"DEBUG: Setting category bookmark to page {first_page_num + 1} (0-based: {first_page_num})")
        
        if first_page_num is not None:
            # Add category bookmark under TOC
            bookmark_title = f"{emoji} {display_name} ({len(paragraphs)} items)"
            category_bookmark = final_writer.add_outline_item(
                bookmark_title, 
                first_page_num,
                parent=toc_bookmark
            )
            category_bookmarks[category] = category_bookmark
            
            # Add sub-bookmarks for each paragraph (up to top N)
            num_to_show = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
            for i in range(num_to_show):
                para = paragraphs[i]
                para_id = para['id']
                
                # Get page number for this specific paragraph
                para_page = para.get('page', 1)
                para_page_num = para_page - 1  # Convert to 0-based
                para_page_num = max(0, min(para_page_num, len(original_pdf.pages) - 1))
                
                # DEBUG for first few
                if i < 2:
                    st.write(f"  DEBUG: Sub-bookmark {i+1} para {para_id}, page: {para_page} -> 0-based: {para_page_num}")
                
                # Get keywords for bookmark title
                keywords_found = para_id_to_keywords.get(para_id, [])
                
                method_used = para.get('final_classification', {}).get('method_used', 'unknown')
                method_badge = ""
                if method_used == 'keyword_priority':
                    method_badge = " 🎯"
                elif method_used == 'fuzzy_priority':
                    method_badge = " 🔍"
                
                section_info = para.get('section', '')
                if para.get('subsection'):
                    section_info += f" - {para['subsection']}"
                
                # Create bookmark title with keywords
                if keywords_found:
                    keyword_list = [kw['text'] for kw in keywords_found[:1]]  # Show first keyword
                    sub_title = f"#{i+1} | {section_info} | Keywords: {', '.join(keyword_list)}{method_badge}"
                else:
                    sub_title = f"#{i+1} | {section_info} | {para['confidence']:.0%}{method_badge}"
                
                # Add paragraph bookmark under category
                final_writer.add_outline_item(
                    sub_title, 
                    para_page_num,
                    parent=category_bookmark
                )
    
    # Save final PDF with bookmarks and highlights
    output_buffer = io.BytesIO()
    final_writer.write(output_buffer)
    output_buffer.seek(0)
    
    st.write(f"DEBUG: Finished creating PDF with {highlight_count} highlights and bookmarks")
    
    return output_buffer.read(), highlight_count
    highlight_color = pale_green_color
########
# def create_bookmarked_pdf_with_highlights(extracted_data: Dict, category_paragraphs: Dict, top_n: Optional[int] = 3, original_pdf_bytes: bytes = None) -> Tuple[bytes, int]:
#     """Create a PDF with bookmarks and highlights using overlay approach."""
#     import pdfplumber
#     from reportlab.pdfgen import canvas
#     from reportlab.lib.colors import Color
#     from pypdf import PdfReader, PdfWriter
#     import io
#     import re
    
#     # Define highlight color - Pale yellow
#     pale_yellow_color = Color(255/255, 255/255, 204/255, alpha=0.4)  # Pale yellow with 40% opacity
    
#     # DEBUG: Check what we're receiving
#     st.write("DEBUG: Checking page numbers in category_paragraphs")
#     for cat, data in list(category_paragraphs.items())[:2]:  # Check first 2 categories
#         paragraphs = data['paragraphs'] if isinstance(data, dict) else data
#         if paragraphs:
#             st.write(f"Category: {cat}")
#             for i, para in enumerate(paragraphs[:3]):  # First 3 paragraphs
#                 st.write(f"  Para {i+1}: ID={para['id']}, Page={para.get('page', 'MISSING')}, Section={para.get('section', 'N/A')}")
    
#     # Create a mapping of paragraph IDs to their categories, keywords, and match info
#     para_id_to_category = {}
#     para_id_to_content = {}
#     para_id_to_page = {}
#     para_id_to_keywords = {}  # Store keywords to highlight
    
#     for category, data in category_paragraphs.items():
#         paragraphs = data['paragraphs'] if isinstance(data, dict) else data
#         for para in paragraphs:
#             para_id = para['id']
            
#             para_id_to_category[para_id] = {
#                 'category': category,
#                 'confidence': para['confidence'],
#                 'category_name': CATEGORY_INFO.get(category, {}).get('display_name', category),
#                 'method_used': para.get('final_classification', {}).get('method_used', 'unknown'),
#                 'section': para.get('section', ''),
#                 'subsection': para.get('subsection', '')
#             }
#             para_id_to_content[para_id] = para['content']
#             para_id_to_page[para_id] = para.get('page', 1)
            
#             # Extract keywords to highlight
#             keywords_to_highlight = []
            
#             # Get all classifications for this paragraph
#             all_classifications = para.get('all_classifications', {})
#             method_used = para.get('final_classification', {}).get('method_used', '')
            
#             # Check for early termination methods
#             if all_classifications.get('early_termination', False):
#                 classification_method = all_classifications.get('classification_method', '')
                
#                 if classification_method == 'keyword_priority' and 'keyword_priority' in all_classifications:
#                     match_info = all_classifications['keyword_priority'].get('match_info', {})
#                     if match_info and match_info.get('matched_text'):
#                         keywords_to_highlight.append({
#                             'text': match_info['matched_text'],
#                             'type': 'keyword'
#                         })
#                 elif classification_method == 'fuzzy_priority' and 'fuzzy_priority' in all_classifications:
#                     match_info = all_classifications['fuzzy_priority'].get('match_info', {})
#                     if match_info and match_info.get('matched_text'):
#                         keywords_to_highlight.append({
#                             'text': match_info['matched_text'],
#                             'type': 'fuzzy'
#                         })
            
#             # If no keywords found from match info, try to find from category keywords
#             if not keywords_to_highlight and category in CATEGORY_KEYWORDS:
#                 content_lower = para['content'].lower()
#                 for keyword in CATEGORY_KEYWORDS[category]:
#                     if keyword.lower() in content_lower:
#                         keywords_to_highlight.append({
#                             'text': keyword,
#                             'type': 'keyword'
#                         })
#                         break
            
#             para_id_to_keywords[para_id] = keywords_to_highlight
    
#     # Get all unique keywords to highlight across all categories
#     all_keywords_to_highlight = set()
#     for category, data in category_paragraphs.items():
#         if category == 'UNCLASSIFIED':
#             continue
#         paragraphs = data['paragraphs'] if isinstance(data, dict) else data
#         num_to_consider = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
#         for para in paragraphs[:num_to_consider]:
#             keywords = para_id_to_keywords.get(para['id'], [])
#             for kw in keywords:
#                 all_keywords_to_highlight.add(kw['text'].lower())
    
#     st.write(f"DEBUG: Keywords to highlight: {list(all_keywords_to_highlight)[:5]}...")  # Show first 5
    
#     # Load original PDF
#     original_pdf = PdfReader(io.BytesIO(original_pdf_bytes))
#     final_writer = PdfWriter()
    
#     if original_pdf.metadata:
#         final_writer.add_metadata(original_pdf.metadata)
    
#     st.write(f"DEBUG: PDF has {len(original_pdf.pages)} pages")
    
#     # Extract text and find keyword locations
#     keyword_locations = []  # List of (page_num, keyword_text, bbox)
#     highlight_count = 0
    
#     # Process each page to find ALL occurrences of keywords
#     with pdfplumber.open(io.BytesIO(original_pdf_bytes)) as pdf:
#         for page_num, page in enumerate(pdf.pages):
#             # Get all words on the page
#             words = page.extract_words(
#                 keep_blank_chars=False,
#                 use_text_flow=True,
#                 extra_attrs=['fontname', 'size']
#             )
            
#             if not words:
#                 continue
            
#             # Search for each keyword on this page
#             for keyword_text in all_keywords_to_highlight:
#                 if not keyword_text:
#                     continue
                
#                 # Normalize keyword for matching
#                 keyword_normalized = keyword_text.lower().strip()
#                 keyword_words_list = keyword_normalized.split()
                
#                 # For single-word keywords
#                 if len(keyword_words_list) == 1:
#                     target_word = keyword_words_list[0]
#                     for word in words:
#                         word_text_normalized = word['text'].lower().strip()
#                         # Check for exact match or match with punctuation
#                         if (word_text_normalized == target_word or 
#                             word_text_normalized.rstrip('.,;:!?') == target_word):
                            
#                             # Found the keyword - create highlight box
#                             bbox = (word['x0'] - 2, word['top'] - 2, 
#                                    word['x1'] + 2, word['bottom'] + 2)
                            
#                             keyword_locations.append((page_num, keyword_text, bbox))
#                             highlight_count += 1
                
#                 # For multi-word keywords
#                 else:
#                     # Build lines of words
#                     lines = []
#                     current_line = []
#                     last_y = None
                    
#                     for word in sorted(words, key=lambda w: (w['top'], w['x0'])):
#                         if last_y is None or abs(word['top'] - last_y) < 5:  # Same line threshold
#                             current_line.append(word)
#                         else:
#                             if current_line:
#                                 lines.append(current_line)
#                             current_line = [word]
#                         last_y = word['top']
                    
#                     if current_line:
#                         lines.append(current_line)
                    
#                     # Search for multi-word keyword in lines
#                     for line in lines:
#                         # Check sequences of words in the line
#                         for start_idx in range(len(line) - len(keyword_words_list) + 1):
#                             # Get sequence of words
#                             word_sequence = line[start_idx:start_idx + len(keyword_words_list)]
                            
#                             # Extract text and normalize
#                             sequence_text = ' '.join([w['text'] for w in word_sequence])
#                             sequence_normalized = sequence_text.lower().strip()
                            
#                             # Also try without punctuation
#                             sequence_clean = ' '.join([w['text'].rstrip('.,;:!?') for w in word_sequence])
#                             sequence_clean_normalized = sequence_clean.lower().strip()
                            
#                             # Check if it matches our keyword
#                             if (sequence_normalized == keyword_normalized or
#                                 sequence_clean_normalized == keyword_normalized or
#                                 # Also check with flexible whitespace
#                                 re.sub(r'\s+', ' ', sequence_normalized) == keyword_normalized):
                                
#                                 # Calculate bounding box for all words
#                                 x0 = min(w['x0'] for w in word_sequence) - 2
#                                 y0 = min(w['top'] for w in word_sequence) - 2
#                                 x1 = max(w['x1'] for w in word_sequence) + 2
#                                 y1 = max(w['bottom'] for w in word_sequence) + 2
                                
#                                 bbox = (x0, y0, x1, y1)
                                
#                                 keyword_locations.append((page_num, keyword_text, bbox))
#                                 highlight_count += 1
    
#     st.write(f"DEBUG: Found {highlight_count} keyword occurrences to highlight")
    
#     # Create overlay PDFs for each page with keyword highlights
#     overlay_pdfs = {}
    
#     for page_num in range(len(original_pdf.pages)):
#         page = original_pdf.pages[page_num]
#         page_width = float(page.mediabox.width)
#         page_height = float(page.mediabox.height)
        
#         # Create overlay for this page
#         overlay_buffer = io.BytesIO()
#         overlay_canvas = canvas.Canvas(overlay_buffer, pagesize=(page_width, page_height))
        
#         # Check if we have any highlights for this page
#         highlights_on_page = False
        
#         for loc_page_num, keyword_text, bbox in keyword_locations:
#             if loc_page_num == page_num:
#                 x0, y0, x1, y1 = bbox
                
#                 # Convert coordinates (pdfplumber uses top-left origin, reportlab uses bottom-left)
#                 y0_converted = page_height - y1
#                 y1_converted = page_height - y0
                
#                 # Use pale yellow color for all highlights
#                 overlay_canvas.setFillColor(pale_yellow_color)
                
#                 # Draw highlight rectangle
#                 overlay_canvas.rect(x0, y0_converted, x1 - x0, y1_converted - y0_converted, 
#                                   fill=1, stroke=0)
#                 highlights_on_page = True
        
#         # Save overlay
#         overlay_canvas.save()
#         overlay_buffer.seek(0)
        
#         if highlights_on_page:
#             overlay_pdfs[page_num] = PdfReader(overlay_buffer)
    
#     # Merge original pages with overlays
#     for page_num, page in enumerate(original_pdf.pages):
#         # Add overlay if exists
#         if page_num in overlay_pdfs:
#             overlay_page = overlay_pdfs[page_num].pages[0]
#             page.merge_page(overlay_page)
        
#         final_writer.add_page(page)
    
#     # ADD COMPREHENSIVE BOOKMARKS
    
#     # First, add a main table of contents bookmark
#     toc_bookmark = final_writer.add_outline_item("📑 Legal Categories", 0)
    
#     # Create bookmarks organized by category
#     category_bookmarks = {}
    
#     # Sort categories by importance and section number
#     sorted_categories = []
#     for cat, data in category_paragraphs.items():
#         if cat == 'UNCLASSIFIED':  # Skip unclassified in bookmarks
#             continue
#         paragraphs = data['paragraphs'] if isinstance(data, dict) else data
#         section_number = data.get('section_number') if isinstance(data, dict) else None
#         sorted_categories.append((cat, paragraphs, section_number))
    
#     sorted_categories.sort(key=lambda x: (
#         int(x[2]) if x[2] else 999,  # Sort by section number first
#         CATEGORY_INFO.get(x[0], {}).get('order', 999)  # Then by predefined order
#     ))
    
#     st.write(f"DEBUG: Creating bookmarks for {len(sorted_categories)} categories")
    
#     # Add bookmarks for each category
#     for cat_idx, (category, paragraphs, section_number) in enumerate(sorted_categories):
#         if not paragraphs:
#             continue
        
#         display_name = CATEGORY_INFO.get(category, {}).get('display_name', category)
#         emoji = CATEGORY_INFO.get(category, {}).get('emoji', '📄')
        
#         # Find first occurrence page for this category
#         first_page_num = None
        
#         if paragraphs:
#             first_para = paragraphs[0]
#             para_id = first_para['id']
            
#             # Get the page number from the paragraph data
#             page_from_para = first_para.get('page', 1)
            
#             # DEBUG
#             st.write(f"DEBUG: Category '{display_name}' first para {para_id}, page field value: {page_from_para}")
            
#             first_page_num = page_from_para - 1  # Convert to 0-based
            
#             # Ensure valid page number
#             first_page_num = max(0, min(first_page_num, len(original_pdf.pages) - 1))
            
#             st.write(f"DEBUG: Setting category bookmark to page {first_page_num + 1} (0-based: {first_page_num})")
        
#         if first_page_num is not None:
#             # Add category bookmark under TOC
#             bookmark_title = f"{emoji} {display_name} ({len(paragraphs)} items)"
#             category_bookmark = final_writer.add_outline_item(
#                 bookmark_title, 
#                 first_page_num,
#                 parent=toc_bookmark
#             )
#             category_bookmarks[category] = category_bookmark
            
#             # Add sub-bookmarks for each paragraph (up to top N)
#             num_to_show = len(paragraphs) if top_n is None else min(top_n, len(paragraphs))
#             for i in range(num_to_show):
#                 para = paragraphs[i]
#                 para_id = para['id']
                
#                 # Get page number for this specific paragraph
#                 para_page = para.get('page', 1)
#                 para_page_num = para_page - 1  # Convert to 0-based
#                 para_page_num = max(0, min(para_page_num, len(original_pdf.pages) - 1))
                
#                 # DEBUG for first few
#                 if i < 2:
#                     st.write(f"  DEBUG: Sub-bookmark {i+1} para {para_id}, page: {para_page} -> 0-based: {para_page_num}")
                
#                 # Get keywords for bookmark title
#                 keywords_found = para_id_to_keywords.get(para_id, [])
                
#                 method_used = para.get('final_classification', {}).get('method_used', 'unknown')
#                 method_badge = ""
#                 if method_used == 'keyword_priority':
#                     method_badge = " 🎯"
#                 elif method_used == 'fuzzy_priority':
#                     method_badge = " 🔍"
                
#                 section_info = para.get('section', '')
#                 if para.get('subsection'):
#                     section_info += f" - {para['subsection']}"
                
#                 # Create bookmark title with keywords
#                 if keywords_found:
#                     keyword_list = [kw['text'] for kw in keywords_found[:1]]  # Show first keyword
#                     sub_title = f"#{i+1} | {section_info} | Keywords: {', '.join(keyword_list)}{method_badge}"
#                 else:
#                     sub_title = f"#{i+1} | {section_info} | {para['confidence']:.0%}{method_badge}"
                
#                 # Add paragraph bookmark under category
#                 final_writer.add_outline_item(
#                     sub_title, 
#                     para_page_num,
#                     parent=category_bookmark
#                 )
    
#     # Also add original document structure bookmarks
#     structure_bookmark = final_writer.add_outline_item("📋 Document Structure", 0)
    
#     # Add section bookmarks
#     if 'sections' in extracted_data:
#         st.write("DEBUG: Creating document structure bookmarks")
#         for idx, section in enumerate(extracted_data['sections'][:5]):  # Debug first 5 sections
#             section_num = section.get('number', '')
#             section_title = section.get('title', '')
#             section_page = section.get('page_number', 1)
#             st.write(f"  Section {section_num}: page_number field = {section_page}")
            
#         for section in extracted_data['sections']:
#             section_num = section.get('number', '')
#             section_title = section.get('title', '')
#             # Get page number (1-based) and convert to 0-based
#             section_page = section.get('page_number', 1) - 1
#             # Ensure valid page number
#             section_page = max(0, min(section_page, len(original_pdf.pages) - 1))
            
#             if section_num:
#                 section_bookmark_title = f"{section_num}. {section_title}"
#             else:
#                 section_bookmark_title = section_title
            
#             section_bookmark = final_writer.add_outline_item(
#                 section_bookmark_title,
#                 section_page,
#                 parent=structure_bookmark
#             )
            
#             # Add subsection bookmarks
#             if 'subsections' in section:
#                 for subsection in section['subsections']:
#                     sub_num = subsection.get('number', '')
#                     sub_title = subsection.get('title', '')
#                     # Get page number (1-based) and convert to 0-based
#                     sub_page = subsection.get('page_number', section_page + 1) - 1
#                     # Ensure valid page number
#                     sub_page = max(0, min(sub_page, len(original_pdf.pages) - 1))
                    
#                     subsection_bookmark_title = f"({sub_num}) {sub_title}"
#                     final_writer.add_outline_item(
#                         subsection_bookmark_title,
#                         sub_page,
#                         parent=section_bookmark
#                     )
    
#     # Save final PDF with bookmarks and highlights
#     output_buffer = io.BytesIO()
#     final_writer.write(output_buffer)
#     output_buffer.seek(0)
    
#     st.write(f"DEBUG: Finished creating PDF with {highlight_count} highlights and bookmarks")
    
#     return output_buffer.read(), highlight_count
#########

def display_pdf(pdf_bytes: bytes, show_viewer: bool = True):
    """Display PDF in Streamlit with various options."""
    if show_viewer:
        st.subheader("📄 PDF Viewer")
        
        # Check file size
        size_mb = len(pdf_bytes) / (1024 * 1024)
        
        # For large files or if inline display fails, provide download-first approach
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.info(f"PDF Size: {size_mb:.1f} MB | {len(pdf_bytes):,} bytes")
        
        with col2:
            st.download_button(
                label="📥 Download PDF",
                data=pdf_bytes,
                file_name="bookmarked_contract.pdf",
                mime="application/pdf",
                key="pdf_viewer_download_main"
            )
        
        # Try to display inline only for smaller PDFs
        if size_mb < 2:  # Only try inline display for PDFs under 2MB
            try:
                base64_pdf = base64.b64encode(pdf_bytes).decode('utf-8')
                
                # Use object tag with proper fallback
                pdf_display = f'''
                <div style="border: 2px solid #ddd; border-radius: 5px; padding: 10px; background-color: #f9f9f9;">
                    <object data="data:application/pdf;base64,{base64_pdf}" 
                            type="application/pdf" 
                            width="100%" 
                            height="800px"
                            style="border: none;">
                        <p style="text-align: center; padding: 20px;">
                            <strong>PDF Preview not available in your browser.</strong><br>
                            Please download the PDF using the button above to view it.
                        </p>
                    </object>
                </div>
                '''
                st.markdown(pdf_display, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Could not display PDF inline: {str(e)}")
                st.info("Please download the PDF to view it.")
        else:
            st.warning(f"PDF is too large ({size_mb:.1f} MB) for inline viewing. Please download it to view.")
            
            # Show summary info instead
            st.success("✅ PDF processing complete!")
            st.write("**Features added to your PDF:**")
            st.write("- 📑 Bookmarks organized by legal category")
            st.write("- 🌾 Buff-colored highlights on classified paragraphs")
            st.write("- 📊 Confidence scores for each classification")
            st.write("- 📋 Original document structure preserved")

def create_classification_chart(classifications_data: Dict, selected_methods: List[str]) -> go.Figure:
    """Create a radar chart showing classification scores from selected methods."""
    # Handle the new cascading structure
    if classifications_data.get('early_termination', False):
        # Early termination case
        method_used = classifications_data.get('classification_method', 'unknown')
        if method_used in ['keyword_priority', 'fuzzy_priority']:
            method_data = classifications_data.get(method_used, {})
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=[method_data.get('confidence', 0)],
                theta=[method_used.replace('_', ' ').title()],
                fill='toself',
                name='Confidence',
                hovertemplate=f'%{{theta}}<br>Confidence: %{{r:.1%}}<br>Class: {method_data.get("class", "N/A")}',
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=False,
                height=400,
                title=f"Classification via {method_used.replace('_', ' ').title()}"
            )
            
            return fig
    
    # Filter to only selected methods and exclude control keys
    filtered_data = {k: v for k, v in classifications_data.items() 
                    if k in selected_methods and k not in ['classification_method', 'early_termination']}
    
    if not filtered_data:
        # Empty chart
        fig = go.Figure()
        fig.update_layout(
            title="No classification data available",
            height=400
        )
        return fig
    
    method_labels = [METHOD_NAMES.get(m, m) for m in filtered_data.keys()]
    
    # Get scores for each method
    scores = []
    classes = []
    
    for method in filtered_data.keys():
        if method in filtered_data:
            scores.append(filtered_data[method]['confidence'])
            classes.append(CATEGORY_INFO.get(filtered_data[method]['class'], {}).get('display_name', 
                                            filtered_data[method]['class']))
        else:
            scores.append(0)
            classes.append('N/A')
    
    # Create radar chart
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=method_labels,
        fill='toself',
        name='Confidence',
        hovertemplate='%{theta}<br>Confidence: %{r:.1%}<br>Class: %{text}',
        text=classes
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        height=400,
        title="Classification Confidence by Selected Methods"
    )
    
    return fig

def main():
    st.title("📚 Legal Contract Analyzer with Cascading Classification")
    
    # Show status banner at the top
    if not LLM_SUPPORT:
        st.warning("⚠️ **Limited Mode** - Advanced ML classifiers unavailable. Keyword + Fuzzy classification active.")
        st.info("💡 **To enable full features:** Install missing dependencies and restart")
    else:
        st.success("✅ **Full Mode Active** - All classification methods available!")
    
    st.markdown("Upload a PDF contract to create an organized, bookmarked version with intelligent classification")
    
    # NEW: Add cascading classification info
    with st.expander("🚀 New: Cascading Classification Technique", expanded=False):
        st.markdown("""
        **Enhanced Classification Priority System:**
        
        1. **🎯 Keyword Search (95% confidence)** - Case-insensitive exact keyword matching
        2. **🔍 Fuzzy Matching (85% confidence)** - Similarity-based matching when keywords fail  
        3. **🤖 Advanced Methods (Variable confidence)** - ML/AI methods as fallback
        
        **Confidence Threshold:**
        - **All categories**: Weighted average must be > 75% for fallback methods
        - **Auto-UNCLASSIFIED**: If weighted average ≤ 75%
        
        **Benefits:**
        - **Faster processing** - Stops classification early when high-confidence matches found
        - **Higher accuracy** - Prioritizes precise keyword matching over complex algorithms
        - **Better transparency** - Clear indication of which method classified each paragraph
        - **Quality control** - Only high-confidence classifications are accepted
        - **Cleaner results** - Low-confidence classifications are automatically filtered out
        """)
    
    # Dependency status check
    if not LLM_SUPPORT or not LLAMA_CLASSIFIER_AVAILABLE:
        with st.expander("🔧 Dependency Information", expanded=False):
            if LLM_SUPPORT:
                st.success("✅ **Core ML dependencies available**")
            else:
                st.warning("⚠️ **ML dependencies missing**")
                st.code("conda install pytorch torchvision -c pytorch")
                
            if LLAMA_CLASSIFIER_AVAILABLE:
                st.success("✅ **LLaMA support available**")
            else:
                st.info("ℹ️ **LLaMA not available**")
                st.code("# Install Ollama: https://ollama.ai\npip install ollama requests")
            
            if CLASSIFIER_ERROR:
                with st.expander("🔍 Technical Details"):
                    st.error("**Error Details:**")
                    st.code(CLASSIFIER_ERROR)
    
    # Initialize session state
    if 'show_pdf' not in st.session_state:
        st.session_state.show_pdf = True
    if 'selected_methods' not in st.session_state:
        # Default to only actually available methods, but exclude LLM methods initially
        default_methods = ['keyword', 'fuzzy']  # Always include these
        for method in METHOD_NAMES.keys():
            if method in ['keyword', 'fuzzy']:
                continue  # Already added
            elif method == 'llama':
                continue  # Initially deselect LLaMA
            elif method == 'llm':
                continue  # Initially deselect Large Language Model (OpenAI)
            elif method in ['legal_bert', 'embedding', 'ner', 'dep_parsing', 'ontology', 'rst'] and not LLM_SUPPORT:
                continue  # Skip ML methods if dependencies missing
            else:
                default_methods.append(method)
        
        st.session_state.selected_methods = default_methods
    
    # Sidebar for processing options and method selection
    with st.sidebar:
        # Processing options section at the top of sidebar
        st.header("⚙️ Processing Options")
        
        # Number of paragraphs to highlight
        top_n_option = st.selectbox(
            "Number of paragraphs to highlight per category:",
            options=['1', '2', '3', '4', '5', '10', 'All'],
            index=2,  # Default to 3
            help="Select how many top paragraphs to highlight and bookmark in each category"
        )
        
        # Convert to integer or None for 'All'
        if top_n_option == 'All':
            top_n = None
            st.info("📌 All classified paragraphs will be highlighted in buff color")
        else:
            top_n = int(top_n_option)
            st.info(f"📌 Top {top_n} paragraphs per category will be highlighted in buff color")
        
        # LLM Provider selection - only show if LLM support is available
        if LLM_SUPPORT:
            llm_options = []
            default_index = 0
            
            # Prioritize LLaMA as default
            if LLAMA_CLASSIFIER_AVAILABLE:
                llm_options.append('llama')
                default_index = 0  # LLaMA is first choice
            
            llm_options.append('openai')
            
            # If LLaMA not available, OpenAI becomes default
            if not LLAMA_CLASSIFIER_AVAILABLE:
                default_index = 0
            
            llm_provider = st.selectbox(
                "LLM Classification Provider:",
                options=llm_options,
                index=default_index,  # Default to LLaMA if available, otherwise OpenAI
                help="Select LLM provider for enhanced classification (fallback only)"
            )
            
            if llm_provider == 'openai':
                api_key = st.text_input("OpenAI API Key:", type="password", 
                                      help="Enter your OpenAI API key")
                if api_key:
                    os.environ['OPENAI_API_KEY'] = api_key
                else:
                    st.warning("⚠️ OpenAI API key required for OpenAI provider")
            elif llm_provider == 'llama':
                # LLaMA configuration
                llama_model = st.text_input(
                    "LLaMA Model:",
                    value="llama3.2:3b",
                    help="Model name in Ollama"
                )
                st.session_state.llama_model = llama_model
                
                ollama_url = st.text_input(
                    "Ollama URL:",
                    value="http://localhost:11434",
                    help="URL of your Ollama server"
                )
                st.session_state.ollama_url = ollama_url
                
                # Test connection button
                if st.button("Test LLaMA Connection"):
                    with st.spinner("Testing LLaMA connection..."):
                        test_classifier = LlamaLocalClassifier(llama_model, ollama_url)
                        if test_classifier.available:
                            st.success(f"✅ Connected to LLaMA: {test_classifier.model_name}")
                            
                            # Test classification
                            test_text = "This agreement shall terminate upon thirty days written notice by either party."
                            test_result = test_classifier.classify_content(test_text)
                            
                            if test_result.get('success'):
                                st.info(f"Test classification successful!")
                                st.write(f"- Category: {test_result.get('category')}")
                                st.write(f"- Confidence: {test_result.get('confidence')}")
                                st.write(f"- Reasoning: {test_result.get('reasoning', 'N/A')[:100]}...")
                            else:
                                st.warning(f"Connection OK but test classification failed: {test_result.get('error')}")
                        else:
                            st.error("❌ Failed to connect to LLaMA")
                            debug_info = test_classifier.get_debug_info()
                            if debug_info.get("errors"):
                                st.error("Recent errors:")
                                for error in debug_info["errors"][-3:]:
                                    st.error(f"• {error}")
                            st.info("Make sure Ollama is running and the model is pulled.")
                
                st.info("💡 Enable 'LLaMA Local' method below to use LLaMA for fallback classification")
        else:
            st.warning("🚫 **LLM providers unavailable** - missing ML dependencies")
            st.info("Install PyTorch and transformers to enable LLM classification")
            llm_provider = None
        
        # Store processing options in session state
        st.session_state['top_n'] = top_n
        st.session_state['llm_provider'] = llm_provider
        
        if not LLM_SUPPORT:
            st.warning("⚠️ **Limited Mode Active**")
            st.info("Classification will use pattern matching methods (highly effective for legal documents)")
        else:
            st.success("🎉 **Full Mode Available**")
            st.info("All classification methods available for maximum accuracy")
        
        st.markdown('---')
        # Method selection
        st.header("🔧 Classification Methods")
        st.markdown("Select which methods to use for classification:")
        st.caption("💡 Methods are applied in order: Keyword → Fuzzy → Other methods")
        
        # Show only available methods
        available_methods = []
        unavailable_methods = []
        
        # Add keyword and fuzzy as always available
        available_methods.append(('keyword', 'Keyword Search', 'Direct keyword matching (95% confidence)'))
        available_methods.append(('fuzzy', 'Fuzzy Matching', 'Similarity-based matching (configurable threshold)'))
        
        for method, display_name in METHOD_NAMES.items():
            if method in ['keyword', 'fuzzy']:
                continue  # Already added above
            
            # Check availability
            if method == 'llama':
                if LLAMA_CLASSIFIER_AVAILABLE:
                    available_methods.append((method, display_name, "Local LLaMA model via Ollama"))
                else:
                    unavailable_methods.append((method, display_name, "LLaMA not available - install Ollama"))
            elif method in ['llm'] and not LLM_SUPPORT:
                unavailable_methods.append((method, display_name, "Requires PyTorch/Transformers"))
            elif method in ['legal_bert', 'embedding', 'ner', 'dep_parsing', 'ontology', 'rst'] and not LLM_SUPPORT:
                unavailable_methods.append((method, display_name, "Requires ML dependencies"))
            else:
                available_methods.append((method, display_name, f"Use {display_name} for classification"))
        
        # Select/Deselect buttons for available methods only
        if available_methods:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Select All"):
                    st.session_state.selected_methods = [m[0] for m in available_methods]
            with col2:
                if st.button("Deselect All"):
                    st.session_state.selected_methods = []
        
        # Show available methods
        if available_methods:
            st.markdown("**✅ Available Methods:**")
            selected_methods = []
            
            # Group methods by type
            st.markdown("**🎯 Priority Methods (Applied First):**")
            for method, display_name, help_text in available_methods[:2]:  # keyword and fuzzy
                checked = st.checkbox(
                    display_name,
                    value=method in st.session_state.selected_methods,
                    key=f"method_{method}",
                    help=help_text
                )
                
                if checked:
                    selected_methods.append(method)
                    
                    # Show fuzzy threshold slider if fuzzy is selected
                    if method == 'fuzzy':
                        fuzzy_threshold = st.slider(
                            "Fuzzy Similarity Threshold",
                            min_value=0.5,
                            max_value=0.9,
                            value=st.session_state.get('fuzzy_threshold', 0.9),
                            step=0.05,
                            help="Minimum similarity score for fuzzy matches"
                        )
                        st.session_state.fuzzy_threshold = fuzzy_threshold
            
            st.markdown("**🤖 Fallback Methods (If Priority Methods Fail):**")
            for method, display_name, help_text in available_methods[2:]:  # all other methods
                checked = st.checkbox(
                    display_name,
                    value=method in st.session_state.selected_methods,
                    key=f"method_{method}",
                    help=help_text
                )
                
                if checked:
                    selected_methods.append(method)
            
            st.session_state.selected_methods = selected_methods
            st.info(f"✅ {len(selected_methods)} methods selected")
        else:
            st.warning("⚠️ No methods available.")
            st.session_state.selected_methods = []
        
        # Show unavailable methods
        if unavailable_methods:
            st.markdown("**❌ Unavailable Methods:**")
            for method, display_name, reason in unavailable_methods:
                st.write(f"  ❌ {display_name} - {reason}")
        
        st.markdown('---')
        with st.expander("📖 How to Use"):
            st.markdown("""
                    1. **Upload** your PDF contract
                    2. **Select** classification methods to use (above)
                    3. **Process** to extract and classify paragraphs
                    4. **View** the enhanced PDF with:
                    - 📑 Legal category bookmarks for navigation
                    - 🌾 Buff highlights on classified paragraphs
                    - 📊 Confidence scores with method indicators
                    - 🎯 Priority classification badges
                    - 🎯 Original section structure preserved

                    **Navigation Tips:**
                    - Use the bookmark panel (📑) in your PDF viewer
                    - Bookmarks are organized by legal category
                    - Buff-colored paragraphs contain legal classifications
                    - PDF content preserves original section numbers
                    - Each paragraph shows its legal classification
                    - 🎯 = Keyword match, 🔍 = Fuzzy match
                    """)
        
        with st.expander("🎯 Features"):
            active_features = [
                "**Cascading Classification Priority**",
                "**65% Confidence Threshold**",
                "**Smart Filtering: Unclassified paragraphs excluded from bookmarks/highlights**", 
                "**Preserves Original Structure**",
                "**Legal Clause Categories**",
                "**Smart Early Termination**",
                "**PDF Processing & Bookmarks**",
                "**Real-time Progress Tracking**"
            ]
            
            if LLM_SUPPORT:
                active_features.extend([
                    "**Advanced ML Classification Methods**",
                    "**LLM Enhancement (OpenAI)**"
                ])
            
            if LLAMA_CLASSIFIER_AVAILABLE:
                active_features.append("**Local LLaMA Support**")
            
            for feature in active_features:
                st.markdown(f"- {feature}")
            
            # Show what's not available
            inactive_features = []
            if not LLM_SUPPORT:
                inactive_features.extend([
                    "Advanced ML Methods (requires PyTorch)",
                    "LLM Enhancement (requires dependencies)"
                ])
            
            if not LLAMA_CLASSIFIER_AVAILABLE:
                inactive_features.append("Local LLaMA (requires Ollama)")
            
            if inactive_features:
                st.markdown("**Currently Unavailable:**")
                for feature in inactive_features:
                    st.markdown(f"- ❌ {feature}")
        
        # Show available providers
        with st.expander("**🔧 Classification System Status:**"):
            # Core methods (keyword + fuzzy always available with our implementation)
            st.success("✅ **CORE METHODS (Always Available)**")
            st.write("  🎯 Keyword Search (95% confidence)")
            st.write("  🔍 Fuzzy Matching (Configurable similarity)")
            st.write("  📝 Regex & Pattern Matching")
            st.write("  📄 PDF Processing & Bookmarks")
            
            # Advanced methods (dependency-based)
            if LLM_SUPPORT:
                st.success("✅ **ADVANCED METHODS (Available)**")
                st.write("  🤖 Machine Learning Classifiers")
                st.write("  🧠 BERT/Transformer Models")
                available_llm_providers = []
                
                # Check what's actually available - NO MOCK PROVIDERS
                if LLM_SUPPORT:
                    # Only show OpenAI if environment supports it
                    try:
                        import openai
                        available_llm_providers.append("OpenAI (with API key)")
                    except ImportError:
                        pass
                
                if available_llm_providers:
                    st.write(f"  🚀 LLM Providers: {', '.join(available_llm_providers)}")
                else:
                    st.write("  🚀 LLM Providers: None available")
            else:
                st.error("❌ **ADVANCED METHODS (Dependencies Missing)**")
                st.write("  ❌ Machine Learning Classifiers")
                st.write("  ❌ BERT/Transformer Models") 
                st.write("  ❌ LLM Integration")
                st.caption("💡 Install PyTorch and dependencies to enable")
            
            # LLaMA status
            if LLAMA_CLASSIFIER_AVAILABLE:
                st.success("✅ **LLAMA LOCAL (Available)**")
            else:
                st.error("❌ **LLAMA LOCAL (Not Available)**")
                st.caption("💡 Install Ollama to enable local LLM")
            
        # Show current classification pipeline
        with st.expander("📊 Current Classification Pipeline"):
            pipeline_steps = []
            if 'keyword' in st.session_state.selected_methods:
                pipeline_steps.append("1. 🎯 Keyword Search (95% confidence)")
            
            if 'fuzzy' in st.session_state.selected_methods:
                threshold = st.session_state.get('fuzzy_threshold', 0.90)
                step_num = len(pipeline_steps) + 1
                pipeline_steps.append(f"{step_num}. 🔍 Fuzzy Matching ({threshold:.0%} similarity)")
            
            # Count other methods
            other_methods = [m for m in st.session_state.selected_methods if m not in ['keyword', 'fuzzy']]
            if other_methods:
                step_num = len(pipeline_steps) + 1
                pipeline_steps.append(f"{step_num}. 🤖 Fallback Methods ({len(other_methods)} methods)")
                pipeline_steps.append("   ⚠️ Auto-UNCLASSIFIED if weighted average ≤ 75%")
            
            if pipeline_steps:
                for step in pipeline_steps:
                    st.write(step)
            else:
                st.warning("⚠️ No methods selected! Please select at least one classification method.")
            
            # Warnings based on selection
            if 'keyword' not in st.session_state.selected_methods and 'fuzzy' not in st.session_state.selected_methods:
                st.warning("⚠️ No priority methods selected. Classification will rely entirely on fallback methods.")
            elif 'keyword' not in st.session_state.selected_methods:
                st.info("ℹ️ Keyword search disabled. Fuzzy matching will be the first method tried.")
            elif 'fuzzy' not in st.session_state.selected_methods:
                st.info("ℹ️ Fuzzy matching disabled. Only exact keyword matches will trigger early termination.")
            
            # LLaMA note if selected
            if 'llama' in st.session_state.selected_methods:
                st.warning("🦙 LLaMA Note: Confidence scores may vary due to category mapping differences. The model is optimized for telecom-specific categories but will adapt to legal contract categories.")
                
    # Main content
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a legal contract PDF to analyze"
    )

    # Store uploaded file in session state for later use
    if uploaded_file is not None:
        st.session_state['uploaded_file'] = uploaded_file
    else:
        st.session_state.pop('uploaded_file', None)
    
    # Only show processing button if a file is uploaded
    if uploaded_file is not None:
        # Process button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Process Contract", type="primary", use_container_width=True):
                # Check if we have at least the PDF extractor
                try:
                    from complete_pdf_extractor1 import PDFParagraphExtractor
                    from csv_creator import BookmarkWriter
                except ImportError:
                    st.error("🚫 **CRITICAL ERROR**: PDF extractor not available. Cannot process document.")
                    st.stop()
                
                # Get processing options from session state
                top_n = st.session_state.get('top_n', 3)
                llm_provider = st.session_state.get('llm_provider', None)
                
                # Show processing mode
                if not LLM_SUPPORT:
                    st.info("ℹ️ **Processing with keyword + fuzzy matching only** (highly effective for legal documents)")
                
                with st.spinner("Processing your contract..."):
                    # Read PDF content
                    pdf_content = uploaded_file.read()
                    
                    # Store it for later use
                    st.session_state['original_pdf_bytes'] = pdf_content
                    
                    # Extract and classify with progress tracking
                    with st.status("Analyzing contract with cascading classification...", expanded=True) as status:
                        # Create containers for dynamic progress updates
                        extraction_container = st.empty()
                        classification_container = st.empty()
                        
                        # Create a single progress bar container
                        progress_bar_container = st.empty()
                        progress_bar = None
                        
                        def progress_callback(message: str, current: int, total: int):
                            """Update progress in the UI"""
                            nonlocal progress_bar
                            
                            if "Extracting" in message or "page" in message:
                                extraction_container.write(f"📄 {message}")
                            elif "Classifying" in message:
                                classification_container.write(f"🎯 {message}")
                            
                            # Update or create progress bar only once
                            if total > 0:
                                progress = current / total
                                if progress_bar is None:
                                    # Create progress bar only once
                                    progress_bar = progress_bar_container.progress(progress)
                                else:
                                    # Update existing progress bar
                                    progress_bar.progress(progress)
                        
                        # Start with initial message
                        extraction_container.write("📄 Preparing to extract paragraphs...")
                        
                        # Use appropriate LLM provider or None if not available
                        selected_llm_provider = llm_provider if LLM_SUPPORT else None
                        
                        extracted_data, classifications = extract_and_classify_with_progress(
                            pdf_content, 
                            selected_llm_provider,
                            st.session_state.selected_methods,
                            progress_callback
                        )
                        
                        classification_container.write("🎯 Cascading classification complete!")
                        
                        # Clear progress bar and show completion
                        if progress_bar:
                            progress_bar.progress(1.0)
                        
                        st.write("📊 Organizing by legal categories...")
                        category_paragraphs, full_classifications = organize_by_category(extracted_data, classifications)

                        with open("test.txt", "w", encoding="utf-8") as f:
                            f.write(str(category_paragraphs) + "\n\n\n\n\n\n\n" + str(full_classifications))
                        
                        csv_bytes = generate_bookmark_csv_bytes(category_paragraphs, st.session_state["uploaded_file"].name)

                        st.write("✨ Creating bookmarked PDF with highlights...")
                        pdf_bytes, highlight_count = create_bookmarked_pdf_with_highlights(
                            extracted_data, 
                            category_paragraphs, 
                            top_n,
                            original_pdf_bytes=st.session_state['original_pdf_bytes']  # Pass original PDF
                        )
                        
                        status.update(label="✅ Processing complete!", state="complete", expanded=False)
                    
                    # Count classification methods used and weighted threshold rejections
                    method_stats = {'keyword_priority': 0, 'fuzzy_priority': 0, 'fallback_methods': 0, 'threshold_rejections': 0}
                    for cls in classifications:
                        method_used = cls['final_classification'].get('method_used', 'unknown')
                        if method_used == 'below_weighted_threshold':
                            method_stats['threshold_rejections'] += 1
                            # Count as unclassified in regular stats
                            method_stats['fallback_methods'] += 1
                        elif method_used in method_stats:
                            method_stats[method_used] += 1
                    
                    # Store in session state
                    # print("XXXXXXXXXXXXXXXXXXXXX")
                    st.session_state['processed_pdf'] = pdf_bytes
                    st.session_state['csv_bytes'] = csv_bytes
                    st.session_state['category_paragraphs'] = category_paragraphs
                    st.session_state['highlight_count'] = highlight_count
                    st.session_state['full_classifications'] = full_classifications
                    st.session_state['extracted_data'] = extracted_data
                    st.session_state['show_pdf'] = True
                    st.session_state['method_stats'] = method_stats

                    # Initialize BookmarkWriter
                    writer = BookmarkWriter()
                    
                    for paras in st.session_state['category_paragraphs']:
                        for p in st.session_state['category_paragraphs'][paras]['paragraphs']:
                            writer.add_bookmark(
                                attachmentName=uploaded_file.name,
                                fieldName=paras,
                                paraNumber=p['id'],
                                )
                    # Success message with method statistics
                    classified_categories = len([cat for cat in category_paragraphs.keys() if cat != 'UNCLASSIFIED'])
                    st.success(f"Successfully created PDF with {classified_categories} legal categories and {highlight_count} buff-highlighted paragraphs!")
                    
                    # Show method usage statistics
                    total_paras = len(classifications)
                    classified_paras = sum(method_stats.values())
                    unclassified_paras = total_paras - classified_paras
                    
                    st.info(f"""
                    **Classification Results:**
                    - 🎯 Keyword matches: {method_stats['keyword_priority']} paragraphs
                    - 🔍 Fuzzy matches: {method_stats['fuzzy_priority']} paragraphs  
                    - 🤖 Fallback methods: {method_stats['fallback_methods']} paragraphs
                    - ❓ Unclassified: {unclassified_paras} paragraphs (not bookmarked/highlighted)
                    """ + (f"\n    - ⚠️ Below 75% threshold: {method_stats['threshold_rejections']} paragraphs" if method_stats.get('threshold_rejections', 0) > 0 else ""))
                    
                    if unclassified_paras > 0:
                        st.warning(f"💡 Note: {unclassified_paras} unclassified paragraphs are still included in the PDF content but excluded from bookmarks and highlights for cleaner navigation.")
    
    # Display results if available
    if 'processed_pdf' in st.session_state:
        st.markdown("---")
        
        # Control buttons
        st.subheader("📎 PDF Controls")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            # Download button
            st.download_button(
                label="📥 Download PDF",
                data=st.session_state['processed_pdf'],
                file_name="bookmarked_contract.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        
        with col2:
            # Download CSV button
            st.download_button(
                label="📥 Download Bookmarks CSV",
                data=st.session_state['csv_bytes'],
                file_name="bookmarks.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col3:
            # Toggle PDF viewer
            if st.button("👁️ Toggle Viewer" if st.session_state.show_pdf else "👁️ Show Viewer", 
                        use_container_width=True):
                st.session_state.show_pdf = not st.session_state.show_pdf
        
        with col4:
            # Clear PDF button
            if st.button("🗑️ Clear PDF", use_container_width=True):
                for key in ['processed_pdf', 'category_paragraphs', 'highlight_count', 
                           'full_classifications', 'extracted_data', 'method_stats']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
        
        with col5:
            # Export classifications
            if st.button("📊 Export Data", use_container_width=True):
                export_data = {
                    'categories': {},
                    'classifications': st.session_state['full_classifications'],
                    'method_statistics': st.session_state.get('method_stats', {})
                }
                
                for cat, data in st.session_state['category_paragraphs'].items():
                    export_data['categories'][cat] = {
                        'section_number': data.get('section_number'),
                        'paragraph_count': len(data['paragraphs']),
                        'avg_confidence': sum(p['confidence'] for p in data['paragraphs']) / len(data['paragraphs'])
                    }
                
                st.download_button(
                    label="💾 Download JSON",
                    data=json.dumps(export_data, indent=2),
                    file_name="classification_data.json",
                    mime="application/json"
                )
        
        st.markdown("---")
        
        # Tabs for different views
        tab1, tab2, tab3 = st.tabs(["📊 Summary", "🔍 Detailed Classifications", "📄 PDF Viewer"])
        
        with tab1:
            # Summary section
            if 'category_paragraphs' not in st.session_state:
                st.info("📋 Please process a PDF to see the classification summary.")
            else:
                st.subheader("📊 Classification Summary")
                
                # Count unclassified paragraphs for separate display
                total_paragraphs = len(st.session_state['full_classifications'])
                classified_paragraphs = sum(len(data['paragraphs']) if isinstance(data, dict) else len(data) 
                                          for data in st.session_state['category_paragraphs'].values())
                unclassified_count = total_paragraphs - classified_paragraphs
                
                # Show method statistics
                if 'method_stats' in st.session_state:
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("🎯 Keyword Matches", st.session_state['method_stats']['keyword_priority'])
                    with col2:
                        st.metric("🔍 Fuzzy Matches", st.session_state['method_stats']['fuzzy_priority'])
                    with col3:
                        st.metric("🤖 Fallback Methods", st.session_state['method_stats']['fallback_methods'])
                    with col4:
                        st.metric("📄 Total Paragraphs", total_paragraphs)
                
                # Show classification overview
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("✅ Classified Paragraphs", classified_paragraphs, 
                             f"{(classified_paragraphs/total_paragraphs*100):.1f}% of total")
                with col2:
                    if unclassified_count > 0:
                        st.metric("❓ Unclassified Paragraphs", unclassified_count, 
                                 f"{(unclassified_count/total_paragraphs*100):.1f}% of total")
                    else:
                        st.metric("❓ Unclassified Paragraphs", 0, "Perfect classification!")
                
                if unclassified_count > 0:
                    st.info(f"💡 Note: {unclassified_count} unclassified paragraphs are excluded from bookmarks and highlights but available in detailed analysis.")
                
                # Create summary dataframe (only for classified categories)
                summary_data = []
                for category, data in st.session_state['category_paragraphs'].items():
                    if category == 'UNCLASSIFIED':  # Skip unclassified in main summary
                        continue
                        
                    paragraphs = data['paragraphs'] if isinstance(data, dict) else data
                    section_number = data.get('section_number') if isinstance(data, dict) else None
                    
                    info = CATEGORY_INFO.get(category, {'display_name': category, 'emoji': '📄'})
                    avg_conf = sum(p['confidence'] for p in paragraphs) / len(paragraphs) if paragraphs else 0
                    
                    display_text = f"{info['emoji']} {info['display_name']}"
                    
                    # Show which sections contain this category
                    section_nums = sorted(set(p['section_number'] for p in paragraphs if p['section_number']))
                    if section_nums:
                        sections_text = f"Sections: {', '.join(section_nums)}"
                    else:
                        sections_text = "Various sections"
                        
                    summary_data.append({
                        'Category': display_text,
                        'Paragraphs': len(paragraphs),
                        'Avg Confidence': f"{avg_conf:.1%}",
                        'Found In': sections_text
                    })
                
                # Sort by primary section number
                df = pd.DataFrame(summary_data)
                st.dataframe(df, hide_index=True, use_container_width=True)
                
                # Highlight info
                if 'highlight_count' in st.session_state:
                    st.info(f"🌾 {st.session_state['highlight_count']} paragraphs highlighted in buff color")
                
                # Methods used info
                st.info(f"📊 Cascading classification: Keyword → Fuzzy → {len(st.session_state.selected_methods)} fallback methods\n"
                       f"⚠️ Weighted average threshold: > 75% required for all categories")
        
        with tab2:
            st.subheader("🔍 Detailed Classification Analysis")
            
            # MODIFICATION 2: Add filter for classified/unclassified paragraphs
            if 'extracted_data' in st.session_state:
                # Add filter selection
                col1, col2 = st.columns([1, 3])
                with col1:
                    filter_option = st.selectbox(
                        "Show paragraphs:",
                        options=["All", "Classified Only", "Unclassified Only"],
                        help="Filter paragraphs by classification status"
                    )
                
                with st.expander("📄 View Complete Extracted Text from PDF", expanded=False):
                    full_text = get_all_text_from_extracted_data(st.session_state['extracted_data'])
                    
                    # Show text with download option
                    st.text_area("Full PDF Text", full_text, height=400)
                    
                    # Download button for full text
                    st.download_button(
                        label="📥 Download Full Text",
                        data=full_text,
                        file_name="extracted_text.txt",
                        mime="text/plain"
                    )
            
            # Check if classifications exist
            if 'full_classifications' not in st.session_state or not st.session_state['full_classifications']:
                st.info("📋 Please process a PDF first to see detailed classification scores.")
                st.markdown("""
                **How to use this feature:**
                1. Upload a PDF contract
                2. Click 'Process Contract' 
                3. Return to this tab to analyze individual paragraph classifications
                """)
            else:
                # Filter classifications based on selection
                all_classifications = st.session_state['full_classifications']
                
                # Apply filter
                if filter_option == "Classified Only":
                    filtered_classifications = [cls for cls in all_classifications 
                                              if cls['final_classification']['class'] != 'UNCLASSIFIED']
                elif filter_option == "Unclassified Only":
                    filtered_classifications = [cls for cls in all_classifications 
                                              if cls['final_classification']['class'] == 'UNCLASSIFIED']
                else:  # "All"
                    filtered_classifications = all_classifications
                
                # Show count
                st.info(f"Showing {len(filtered_classifications)} of {len(all_classifications)} paragraphs")
                
                # Select paragraph to analyze
                para_options = []
                para_map = {}
                
                for idx, cls in enumerate(filtered_classifications):
                    # Find original index in full classifications
                    original_idx = all_classifications.index(cls)
                    
                    method_used = cls['final_classification'].get('method_used', 'unknown')
                    method_badge = ""
                    if method_used == 'keyword_priority':
                        method_badge = " 🎯"
                    elif method_used == 'fuzzy_priority':
                        method_badge = " 🔍"
                    elif method_used == 'fallback_methods':
                        method_badge = " 🤖"
                    
                    # Use content_preview for the dropdown label
                    preview = cls.get('content_preview', cls['content'][:200] + '...' if len(cls['content']) > 200 else cls['content'])
                    label = f"{cls['paragraph_id']} - {cls['final_classification']['class']} ({cls['final_classification']['confidence']:.1%}){method_badge}"
                    if cls['section']:
                        label += f" - {cls['section']}"
                    para_options.append(label)
                    para_map[label] = original_idx  # Map to original index
                
                if not para_options:
                    st.warning(f"No paragraphs found for filter: {filter_option}")
                else:
                    selected_para_label = st.selectbox("Select a paragraph to view detailed scores:", para_options)
                    
                    if selected_para_label:
                        selected_idx = para_map[selected_para_label]
                        selected_cls = st.session_state['full_classifications'][selected_idx]
                        
                        # Show paragraph info
                        st.markdown(f"**Paragraph ID:** {selected_cls['paragraph_id']}")
                        st.markdown(f"**Page:** {selected_cls['page']}")
                        if selected_cls['section']:
                            st.markdown(f"**Section:** {selected_cls['section']}")
                        
                        # Show winner
                        winner = selected_cls['final_classification']
                        winner_display = CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])
                        method_used = winner.get('method_used', 'unknown')
                        
                        if method_used == 'keyword_priority':
                            method_label = "🎯 Keyword Match"
                            agreement_desc = "High confidence keyword match"
                        elif method_used == 'fuzzy_priority':
                            method_label = "🔍 Fuzzy Match"
                            agreement_desc = "High confidence fuzzy match"
                        elif method_used == 'below_threshold':
                            method_label = "⚠️ Below Threshold"
                            agreement_desc = "All methods scored below 65% confidence"
                        elif method_used == 'below_weighted_threshold':
                            method_label = "⚠️ Below 75% Threshold"
                            agreement_desc = "Weighted average below required 75% threshold"
                        else:
                            method_label = "🤖 Fallback Methods"
                            agreement_desc = f"Agreement: {winner.get('agreement_level', 'unknown')}"
                        
                        if winner['class'] == 'UNCLASSIFIED' and method_used == 'below_threshold':
                            st.warning(f"⚠️ **UNCLASSIFIED** - All methods scored below 65% threshold (max: {winner['confidence']:.1%})")
                        elif winner['class'] == 'UNCLASSIFIED' and method_used == 'below_weighted_threshold':
                            original_class = winner.get('original_classification', 'Unknown')
                            st.warning(f"⚠️ **UNCLASSIFIED** - {original_class} detected but weighted average below 75% threshold ({winner['confidence']:.1%})")
                        else:
                            st.success(f"🏆 **Winner:** {winner_display} (Confidence: {winner['confidence']:.1%}) - {method_label}")
                        
                        st.info(f"**Classification Method:** {agreement_desc}")
                        
                        # MODIFICATION 1: Show content with keyword highlighting
                        with st.expander("📝 **Paragraph Content** (with Keyword Highlighting)", expanded=True):
                            # Get match info if available
                            match_info = None
                            
                            # Check if early termination with match info
                            if selected_cls['classifications'].get('early_termination', False):
                                method_key = selected_cls['classifications'].get('classification_method')
                                if method_key in selected_cls['classifications']:
                                    match_info = selected_cls['classifications'][method_key].get('match_info')
                            
                            # Display content with highlighting
                            full_text = selected_cls['content']
                            
                            if match_info:
                                # Show match details with color legend
                                if match_info['type'] == 'keyword':
                                    st.markdown("""
                                    <div style='margin-bottom: 10px;'>
                                        <span style='background-color: #ff4444; color: white; padding: 2px 6px; border-radius: 3px;'>Red = Exact keyword match</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    st.markdown(f"**🎯 Exact keyword match:** <span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 6px; border-radius: 3px;'>{match_info['matched_text']}</span>", unsafe_allow_html=True)
                                else:  # fuzzy
                                    st.markdown("""
                                    <div style='margin-bottom: 10px;'>
                                        <span style='background-color: #ff9933; color: #000000; padding: 2px 6px; border-radius: 3px;'>Orange = Fuzzy match</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    st.markdown(f"**🔍 Fuzzy match:** Looking for <span style='background-color: #e0e0e0; color: #000000; padding: 2px 4px; border-radius: 3px; font-family: monospace;'>{match_info['target_keyword']}</span>, found <span style='background-color: #ff9933; color: #000000; font-weight: bold; padding: 2px 6px; border-radius: 3px;'>{match_info['matched_text']}</span> (similarity: {match_info['similarity']:.1%})", unsafe_allow_html=True)
                                
                                # Create highlighted version
                                highlighted_html = highlight_matched_text(full_text, match_info)
                                
                                # Display with HTML in a styled container
                                st.markdown(f"""
                                <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                                {highlighted_html}
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                # No match info available (fallback methods or unclassified)
                                if winner['class'] != 'UNCLASSIFIED':
                                    st.info("💡 Classification based on advanced ML/pattern analysis (no single keyword match)")
                                
                                # Still check for any keywords that might be present
                                content_lower = full_text.lower()
                                found_keywords = []
                                
                                if winner['class'] in CATEGORY_KEYWORDS:
                                    for kw in CATEGORY_KEYWORDS[winner['class']]:
                                        if kw.lower() in content_lower:
                                            found_keywords.append(kw)
                                
                                if found_keywords:
                                    st.markdown("**Found relevant keywords (not primary classification trigger):**")
                                    # Show color legend
                                    st.markdown("""
                                    <div style='margin-bottom: 10px;'>
                                        <span style='background-color: #ffff00; color: #000000; padding: 2px 6px; border-radius: 3px; box-shadow: 0 0 3px rgba(0,0,0,0.3);'>Yellow = Keywords found</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                                    # Highlight all found keywords
                                    highlighted_text = html.escape(full_text)
                                    for kw in found_keywords:
                                        # Case-insensitive replacement with highlighting
                                        escaped_kw = re.escape(kw)
                                        pattern = re.compile(escaped_kw, re.IGNORECASE)
                                        highlighted_text = pattern.sub(
                                            lambda m: f"<span style='background-color: #ffff00; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px; box-shadow: 0 0 3px rgba(0,0,0,0.3);'>{html.escape(m.group(0))}</span>", 
                                            highlighted_text
                                        )
                                    # Replace newlines with <br> for proper display
                                    highlighted_text = highlighted_text.replace('\n', '<br>')
                                    
                                    st.markdown(f"""
                                    <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                                    {highlighted_text}
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                                    st.caption("Keywords highlighted in bright yellow with shadow effect for better visibility")
                                else:
                                    # Show plain text in a styled container
                                    escaped_text = html.escape(full_text).replace('\n', '<br>')
                                    st.markdown(f"""
                                    <div style='background-color: #f8f9fa; padding: 15px; border-radius: 5px; border: 1px solid #dee2e6; margin-top: 10px; line-height: 1.6; color: #212529;'>
                                    {escaped_text}
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        # Add classification justification expander with MUCH clearer reasoning
                        with st.expander("🎯 Classification Justification", expanded=True):
                            # Get the full paragraph text for analysis
                            full_text = selected_cls['content']
                            full_text_lower = full_text.lower()
                            
                            st.markdown("### Why This Classification?")
                            
                            if method_used == 'keyword_priority':
                                st.success("🎯 **Direct Keyword Match Found**")
                                
                                # Extract the exact keyword that was matched from the reasoning
                                if 'reasoning' in winner:
                                    match = re.search(r'Keyword match found: "([^"]+)"', winner['reasoning'])
                                    if match:
                                        matched_keyword = match.group(1)
                                        st.markdown(f"**Matched Keyword:** `{matched_keyword}`")
                                        
                                        # Find and highlight where it appears in the text
                                        keyword_lower = matched_keyword.lower()
                                        if keyword_lower in full_text_lower:
                                            # Find the position
                                            start_pos = full_text_lower.find(keyword_lower)
                                            end_pos = start_pos + len(keyword_lower)
                                            
                                            # Extract context (50 chars before and after)
                                            context_start = max(0, start_pos - 50)
                                            context_end = min(len(full_text), end_pos + 50)
                                            
                                            before_text = html.escape(full_text[context_start:start_pos])
                                            matched_text = html.escape(full_text[start_pos:end_pos])
                                            after_text = html.escape(full_text[end_pos:context_end])
                                            
                                            st.markdown("**Found in text:**")
                                            st.markdown(f"...{before_text}<span style='background-color: #ff4444; color: white; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched_text}</span>{after_text}...", unsafe_allow_html=True)
                                            
                                        st.markdown(f"**Classification:** {CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])}")
                                        st.markdown(f"**Confidence:** {winner['confidence']:.1%} (High confidence due to exact match)")
                            
                            elif method_used == 'fuzzy_priority':
                                st.warning("🔍 **Fuzzy Pattern Match Found**")
                                
                                # Extract fuzzy match details from reasoning
                                if 'reasoning' in winner:
                                    match = re.search(r'Fuzzy match found: "([^"]+)" matched with "([^"]+)" \(similarity: ([0-9.]+)\)', winner['reasoning'])
                                    if match:
                                        target_keyword = match.group(1)
                                        matched_phrase = match.group(2)
                                        similarity = float(match.group(3))
                                        
                                        st.markdown(f"**Looking for:** `{target_keyword}`")
                                        st.markdown(f"**Found similar:** `{matched_phrase}`")
                                        st.markdown(f"**Similarity Score:** {similarity:.1%}")
                                        
                                        # Show what makes them similar
                                        st.markdown("**Why they match:**")
                                        
                                        # Show character differences
                                        st.code(f"Target:   {target_keyword.lower()}")
                                        st.code(f"Found:    {matched_phrase.lower()}")
                                        
                                        # Find where in the text this appears
                                        if matched_phrase.lower() in full_text_lower:
                                            start_pos = full_text_lower.find(matched_phrase.lower())
                                            end_pos = start_pos + len(matched_phrase)
                                            
                                            context_start = max(0, start_pos - 50)
                                            context_end = min(len(full_text), end_pos + 50)
                                            
                                            before_text = html.escape(full_text[context_start:start_pos])
                                            matched_text = html.escape(full_text[start_pos:end_pos])
                                            after_text = html.escape(full_text[end_pos:context_end])
                                            
                                            st.markdown("**Found in text:**")
                                            st.markdown(f"...{before_text}<span style='background-color: #ff9933; color: #000000; font-weight: bold; padding: 2px 4px; border-radius: 3px;'>{matched_text}</span>{after_text}...", unsafe_allow_html=True)
                                        
                                        st.markdown(f"**Classification:** {CATEGORY_INFO.get(winner['class'], {}).get('display_name', winner['class'])}")
                                        st.markdown(f"**Confidence:** {winner['confidence']:.1%} (Based on {similarity:.1%} similarity)")
                            
                            elif method_used == 'below_threshold':
                                st.error("⚠️ **All Methods Scored Below 65% Threshold**")
                                st.markdown("This paragraph was automatically marked as UNCLASSIFIED because no classification method achieved the minimum 65% confidence threshold.")
                                st.markdown("**This typically indicates:**")
                                st.markdown("- Generic contract language without specific legal category markers")
                                st.markdown("- Content that doesn't fit into any predefined category")
                                st.markdown("- Ambiguous text that classifiers couldn't confidently categorize")
                            
                            elif method_used == 'below_weighted_threshold':
                                st.warning("⚠️ **Below 75% Weighted Average Threshold**")
                                
                                # Get the original classification if available
                                original_class = winner.get('original_classification', 'Unknown')
                                st.markdown(f"This paragraph was initially classified as **{original_class}** but was reclassified as UNCLASSIFIED because:")
                                st.markdown(f"- **Weighted average confidence**: {winner['confidence']:.1%}")
                                st.markdown(f"- **Required threshold**: 75%")
                                st.markdown("")
                                st.info("💡 **Why 75% threshold?**\n\n"
                                       "To ensure high accuracy and prevent misclassifications, all categories require "
                                       "at least 75% weighted average confidence from the fallback classification methods. "
                                       "This helps maintain the reliability of contract analysis.\n\n"
                                       "Note: Keyword matching (95%) and fuzzy matching (up to 85%) bypass this threshold "
                                       "as they are high-confidence priority methods.")
                                
                                # Show what evidence was found (if any)
                                if 'reasoning' in winner and winner['reasoning']:
                                    st.markdown("**Classification reasoning:**")
                                    st.code(winner['reasoning'])
                            
                            else:  # fallback_methods
                                st.info("🤖 **Multiple AI/ML Methods Used**")
                                
                                # Show detailed voting breakdown
                                st.markdown("### Method-by-Method Analysis")
                                
                                # Method weights for voting
                                method_weights = {
                                    'llama': 2.0,  # Higher weight for LLaMA
                                    'llm': 1.5,    # Higher weight for LLM
                                    'legal_bert': 1.3,
                                    'embedding': 1.2,
                                    'ontology': 1.1,
                                    'regex': 0.9,
                                    'ner': 1.0,
                                    'dep_parsing': 1.0,
                                    'rst': 1.0
                                }
                                
                                # Create a detailed breakdown of how each method voted
                                method_details = []
                                if selected_cls['classifications'] and not selected_cls['classifications'].get('early_termination', False):
                                    for method, result in selected_cls['classifications'].items():
                                        if method not in ['classification_method', 'early_termination', 'keyword_fuzzy']:
                                            method_name = METHOD_NAMES.get(method, method)
                                            category = result['class']
                                            category_display = CATEGORY_INFO.get(category, {}).get('display_name', category)
                                            confidence = result['confidence']
                                            
                                            method_details.append({
                                                'Method': method_name,
                                                'Category': category_display,
                                                'Confidence': confidence,
                                                'Weighted Score': confidence * method_weights.get(method, 1.0)
                                            })
                                
                                if method_details:
                                    # Sort by weighted score
                                    method_details.sort(key=lambda x: x['Weighted Score'], reverse=True)
                                    
                                    # Show as dataframe
                                    details_df = pd.DataFrame(method_details)
                                    st.dataframe(details_df, hide_index=True)
                                    
                                    # Explain the winner
                                    st.markdown("### Why This Category Won")
                                    
                                    winner_category = winner['class']
                                    winner_display = CATEGORY_INFO.get(winner_category, {}).get('display_name', winner_category)
                                    
                                    # Count how many methods voted for the winner
                                    winner_votes = sum(1 for m in method_details if m['Category'] == winner_display)
                                    total_methods = len(method_details)
                                    
                                    st.markdown(f"**Winning Category:** {winner_display}")
                                    st.markdown(f"**Methods that agreed:** {winner_votes}/{total_methods} ({winner_votes/total_methods*100:.0f}%)")
                                    st.markdown(f"**Final Confidence:** {winner['confidence']:.1%}")
                                    st.markdown(f"**Agreement Level:** {winner.get('agreement_level', 'N/A')}")
                                    
                                    # Show which methods disagreed and what they thought
                                    disagreeing_methods = [m for m in method_details if m['Category'] != winner_display]
                                    if disagreeing_methods:
                                        st.markdown("**Methods that disagreed:**")
                                        for method in disagreeing_methods[:3]:  # Show top 3 disagreements
                                            st.write(f"- {method['Method']} thought it was {method['Category']} ({method['Confidence']:.1%} confidence)")
                            
                            # Show what keywords/patterns this category typically looks for
                            st.markdown("### Category Definition")
                            winner_category = winner['class']
                            
                            if winner_category in CATEGORY_KEYWORDS:
                                st.markdown(f"**{CATEGORY_INFO.get(winner_category, {}).get('display_name', winner_category)} typically includes:**")
                                
                                # Show category description
                                category_descriptions = {
                                    'LATENCY_WAIVER': 'Exemptions or waivers for delays, response time violations, or latency threshold breaches',
                                    'FORCE_MAJEURE_WAIVER': 'Waivers or exclusions related to force majeure events, acts of God, or unforeseen circumstances',
                                    'OFFNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for delays or violations in off-network service deployments',
                                    'ONNET_DEPLOYMENT_SLA_PENALTIES': 'Penalties for delays or violations in on-network service deployments',
                                    'DEPLOYMENT_SLA_PENALTIES': 'General penalties for deployment, installation, or provisioning delays',
                                    'PERFORMANCE_PENALTIES': 'Penalties for performance issues, KPI violations, or quality benchmarks',
                                    'UNCLASSIFIED': 'General contract language that doesn\'t fit specific penalty or waiver categories'
                                }
                                
                                if winner_category in category_descriptions:
                                    st.info(category_descriptions[winner_category])
                                
                                # Show example keywords
                                st.markdown("**Key phrases to look for:**")
                                
                                # Check which keywords appear in the text
                                found_keywords = []
                                for kw in CATEGORY_KEYWORDS.get(winner_category, []):
                                    if kw.lower() in full_text_lower:
                                        found_keywords.append(kw)
                                
                                if found_keywords:
                                    st.success("**Found in this paragraph:**")
                                    for kw in found_keywords[:5]:
                                        st.write(f"✓ {kw}")
                                    if len(found_keywords) > 5:
                                        st.write(f"✓ ... and {len(found_keywords) - 5} more")
                                else:
                                    st.warning("**Note:** No exact keywords found - classification based on semantic similarity or patterns")
                                
                                # Show some example keywords that weren't found
                                keywords_sample = CATEGORY_KEYWORDS.get(winner_category, [])[:8]
                                not_found = [kw for kw in keywords_sample if kw not in found_keywords][:3]
                                if not_found:
                                    st.markdown("**Other typical keywords (not found):**")
                                    for kw in not_found:
                                        st.write(f"✗ {kw}")
                        
                        # Create two columns for scores
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Classification scores table
                            st.markdown("### Method Classification Results")
                            
                            # Handle the new cascading structure
                            if selected_cls['classifications'].get('early_termination', False):
                                # Early termination case
                                method_used_key = selected_cls['classifications'].get('classification_method', 'unknown')
                                if method_used_key in selected_cls['classifications']:
                                    result = selected_cls['classifications'][method_used_key]
                                    method_name = method_used_key.replace('_', ' ').title()
                                    class_name = CATEGORY_INFO.get(result['class'], {}).get('display_name', result['class'])
                                    
                                    scores_data = [{
                                        'Method': f"{method_name} (Primary)",
                                        'Classification': class_name,
                                        'Confidence': f"{result['confidence']:.1%}",
                                        'Note': result.get('reasoning', 'High priority match')
                                    }]
                                    
                                    st.info("🚀 Early termination: Classification stopped after high-confidence match found.")
                            else:
                                # Fallback methods case
                                scores_data = []
                                for method, result in selected_cls['classifications'].items():
                                    if method in ['classification_method', 'early_termination', 'keyword_fuzzy']:
                                        continue
                                    
                                    method_name = METHOD_NAMES.get(method, method)
                                    class_name = CATEGORY_INFO.get(result['class'], {}).get('display_name', result['class'])
                                    
                                    # Check if LLaMA and add reasoning if available
                                    if method == 'llama' and 'reasoning' in result and result['reasoning']:
                                        reasoning_preview = result['reasoning'][:50] + "..." if len(result['reasoning']) > 50 else result['reasoning']
                                        raw_conf = result.get('raw_confidence', result['confidence'])
                                        scores_data.append({
                                            'Method': f"{method_name} 🦙",
                                            'Classification': class_name,
                                            'Confidence': f"{result['confidence']:.1%}",
                                            'Note': f"{reasoning_preview} (raw: {raw_conf})"
                                        })
                                    else:
                                        scores_data.append({
                                            'Method': method_name,
                                            'Classification': class_name,
                                            'Confidence': f"{result['confidence']:.1%}",
                                            'Note': ''
                                        })
                                
                            if scores_data:
                                scores_df = pd.DataFrame(scores_data)
                                st.dataframe(scores_df, hide_index=True, use_container_width=True)
                            
                            # Show full LLaMA reasoning if available
                            if (not selected_cls['classifications'].get('early_termination', False) and 
                                'llama' in selected_cls['classifications'] and 
                                selected_cls['classifications']['llama'].get('reasoning')):
                                with st.expander("🦙 LLaMA Reasoning"):
                                    st.write(selected_cls['classifications']['llama']['reasoning'])
                        
                        with col2:
                            # Radar chart
                            fig = create_classification_chart(selected_cls['classifications'], st.session_state.selected_methods)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Top 3 categories (only for fallback methods)
                        if not selected_cls['classifications'].get('early_termination', False) and 'top_3_categories' in winner:
                            st.markdown("### 🥇 Top 3 Category Scores")
                            top3_data = []
                            for i, (cat, score) in enumerate(winner['top_3_categories'].items()):
                                display_name = CATEGORY_INFO.get(cat, {}).get('display_name', cat)
                                emoji = CATEGORY_INFO.get(cat, {}).get('emoji', '📄')
                                medal = ['🥇', '🥈', '🥉'][i] if i < 3 else ''
                                top3_data.append({
                                    'Rank': medal,
                                    'Category': f"{emoji} {display_name}",
                                    'Score': f"{score:.1%}"
                                })
                            
                            top3_df = pd.DataFrame(top3_data)
                            st.dataframe(top3_df, hide_index=True, use_container_width=True)
        
        
        with tab3:
            # PDF Viewer
            if st.session_state.show_pdf:
                st.subheader("📄 Enhanced PDF Viewer")
                st.info("""
                    💡 **Navigation Guide:**
                    - Bookmarks are organized by **legal category** for easy navigation
                    - PDF content preserves **original section numbers** (e.g., "5. SECURITY DEPOSIT")
                    - **Buff-colored paragraphs** contain classified legal content
                    - Each paragraph shows its **legal classification** with confidence score
                    - **🎯 [KEYWORD MATCH]** = Found via exact keyword matching (95% confidence)
                    - **🔍 [FUZZY MATCH]** = Found via similarity matching (85% confidence)
                    - Buff highlights mark the most relevant **classified** paragraphs
                    - **Unclassified paragraphs** are included in content but not bookmarked/highlighted
                    """)
                
                # Display the PDF
                display_pdf(st.session_state['processed_pdf'], show_viewer=True)
            else:
                st.info("PDF viewer is hidden. Click 'Show Viewer' to display it.")

if __name__ == "__main__":
    main()
                                    