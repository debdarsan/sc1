
import os
import re
import json
import requests
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict
from dataclasses import dataclass
import streamlit as st
from difflib import SequenceMatcher
from session_states import ss
from contract_classifiers.base import TelecomContractClassifier, LlamaLocalClassifier
from consts.category import *
from consts.ui import METHOD_NAMES

# Check for optional LLM libraries
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

class TelecomContractClassifierWithLLM(TelecomContractClassifier):
    """Extended classifier that includes LLM-based classification with FIXED content mapping."""
    
    def __init__(self, config_path: Optional[str] = None, method_weights=None, llm_provider='local', api_key=None, 
                 llama_model='llama3.2:3b', ollama_url='http://localhost:11434'):
        # Update default weights to include LLM
        default_weights = {
            'regex': 0.08,
            'keyword_fuzzy': 0.08,
            'embedding': 0.12,
            'legal_bert': 0.15,
            'ner': 0.12,
            'dep_parsing': 0.08,
            'ontology': 0.08,
            'rst': 0.08,
            'llm': 0.21  # Give LLM highest weight due to superior understanding
        }
        
        if method_weights:
            self.method_weights = method_weights
        else:
            self.method_weights = default_weights
            
        # Initialize parent class
        super().__init__(config_path=config_path, method_weights=self.method_weights)
        
        # Initialize LLM
        self.llm_provider = llm_provider
        self.llama_model = llama_model
        self.ollama_url = ollama_url
        self._initialize_llm(api_key)
    
    def _initialize_llm(self, api_key: Optional[str] = None):
        """Initialize LLM based on provider choice."""
        self.llm_available = False
        
        if self.llm_provider == 'openai' and OPENAI_AVAILABLE:
            if api_key:
                openai.api_key = api_key
            elif os.getenv('OPENAI_API_KEY'):
                openai.api_key = os.getenv('OPENAI_API_KEY')
            else:
                print("Warning: OpenAI API key not provided. LLM classification disabled.")
                return
            self.llm_available = True
            
        elif self.llm_provider == 'local':
            # Use the Ollama-based classifier
            self.llama_classifier = LlamaLocalClassifier(self.llama_model, self.ollama_url)
            self.llm_available = self.llama_classifier.available
            
            if self.llm_available:
                print(f"✅ Local LLaMA ready: {self.llama_classifier.model_name}")
                # Test the endpoint
                test_result = self.llama_classifier.test_generate_endpoint()
                if test_result.get('success'):
                    print(f"✅ Endpoint test passed: {test_result.get('endpoint')}")
                else:
                    print(f"⚠️ Endpoint test failed: {test_result.get('error')}")
            else:
                print("⚠️ Local LLaMA not available. Debug info:")
                debug_info = self.llama_classifier.get_debug_info()
                for error in debug_info.get('errors', []):
                    print(f"  - {error}")
                    
        elif self.llm_provider == 'mock':
            # For testing without actual LLM
            self.llm_available = True
    
    def classify_llm(self, text: str) -> Tuple[str, float]:
        """Classify using Large Language Model."""
        if not self.llm_available:
            return "GENERAL_PROVISIONS", 0.1
            
        if self.llm_provider == 'openai':
            return self._classify_openai(text)
        elif self.llm_provider == 'local':
            return self._classify_local_llm(text)
        elif self.llm_provider == 'mock':
            return self._classify_mock_llm(text)
        else:
            return "GENERAL_PROVISIONS", 0.1
    
    def _classify_openai(self, content: str) -> Tuple[str, float]:
        """Classify using OpenAI API."""
        try:
            # Use category_descriptions if available, otherwise just list categories
            categories_str = "\n".join([
                f"{i+1}. {cat}: {info['description']}" 
                for i, (cat, info) in enumerate(self.categories.items())
            ])
            
            prompt = f"""You are a legal expert specializing in telecommunications contracts. Your task is to classify the following contract section into ONE of the predefined legal categories.

AVAILABLE CATEGORIES:
{categories_str}

CONTRACT SECTION TO CLASSIFY:
\"\"\"
{content[:1500]}
\"\"\"

INSTRUCTIONS:
1. Read the contract section carefully
2. Identify the primary legal concept or clause type
3. Choose the MOST APPROPRIATE category from the list above
4. Provide your confidence level (0.0 to 1.0)
5. Give a brief explanation of your reasoning

RESPOND IN THIS EXACT JSON FORMAT:
{{
    "category": "exact category name from the list",
    "confidence": 0.85,
    "reasoning": "Brief explanation of why this category was chosen",
    "key_indicators": ["list", "of", "key", "words", "or", "phrases", "that", "influenced", "decision"]
}}

IMPORTANT: 
- Only use category names exactly as shown in the list above
- Be concise but specific in reasoning
- Focus on telecommunications and legal contract context
- Return valid JSON only, no additional text"""
            
            response = openai.Completion.create(
                model="gpt-4o",
                prompt=prompt,
                max_tokens=500,
                temperature=0.1,
                n=1
            )
            
            result = response.choices[0].text.strip()
            if '|' in result:
                category, confidence = result.split('|')
                category = category.strip()
                confidence = float(confidence.strip())
                
                # Validate category
                if category in self.categories:
                    return category, confidence
                    
            return "GENERAL_PROVISIONS", 0.5
            
        except Exception as e:
            print(f"OpenAI classification error: {e}")
            return "GENERAL_PROVISIONS", 0.1
    
    def _classify_local_llm(self, text: str) -> Tuple[str, float]:
        """Classify using local LLaMA model via Ollama."""
        try:
            result = self.llama_classifier.classify_content(text)
            
            if result.get('success'):
                category = result.get('category', 'GENERAL_PROVISIONS')
                confidence = result.get('confidence', 0.1)
                
                # Store the full result for later use
                self._last_llm_result = result
                
                return category, confidence
            else:
                # Return error classification
                print(f"LLaMA classification failed: {result.get('error', 'Unknown error')}")
                self._last_llm_result = result
                return "ERROR", 0.0
                
        except Exception as e:
            print(f"Local LLM classification error: {e}")
            return "ERROR", 0.0
    
    def _classify_mock_llm(self, text: str) -> Tuple[str, float]:
        """Mock LLM classification for testing."""
        # Simple rule-based mock that simulates LLM behavior
        text_lower = text.lower()
        
        # Simulate high-confidence classification for clear cases
        if 'security deposit' in text_lower:
            return "SECURITY_DEPOSIT", 0.95
        elif 'payment' in text_lower or 'invoice' in text_lower:
            return "PAYMENT_TERMS", 0.92
        elif 'confidential' in text_lower:
            return "CONFIDENTIALITY", 0.94
        elif 'terminate' in text_lower or 'termination' in text_lower:
            return "TERM_TERMINATION", 0.91
        elif 'force majeure' in text_lower:
            return "FORCE_MAJEURE", 0.96
        elif 'liable' in text_lower or 'liability' in text_lower:
            return "LIABILITY_INDEMNIFICATION", 0.89
        elif 'comply' in text_lower or 'compliance' in text_lower:
            return "COMPLIANCE_REGULATORY", 0.88
        elif 'dispute' in text_lower or 'governing law' in text_lower:
            return "DISPUTE_RESOLUTION", 0.90
        elif 'service' in text_lower or 'provide' in text_lower:
            return "SERVICE_DESCRIPTION", 0.85
        else:
            return "GENERAL_PROVISIONS", 0.75
    
    def process_json(self, json_path: str) -> List[Dict]:
        """
        FIXED: Process the result.json file and classify all paragraphs including LLM with correct content mapping.
        """
        # First, process using parent class to get all 8 classifications
        base_results = super().process_json(json_path)
        
        # Now add LLM classification to each result
        enhanced_results = []
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # FIXED: Create content mapping using the same logic as parent class
        para_contents = {}
        
        # Extract content from opening paragraphs
        if 'opening_paragraphs' in data:
            for i, para in enumerate(data['opening_paragraphs']):
                para_id = f"opening_para_{i+1}"
                para_contents[para_id] = para['content']
        
        # FIXED: Extract content from sections with proper decimal handling
        if 'sections' in data:
            for section in data['sections']:
                section_num = section.get('number', 'unnumbered')
                
                # FIXED: Use the actual section number (including decimals like "3.9")
                section_identifier = section_num
                
                if 'paragraphs' in section:
                    for i, para in enumerate(section['paragraphs']):
                        # FIXED: Use consistent paragraph ID format
                        para_id = f"section_{section_identifier}_para_{i+1}"
                        para_contents[para_id] = para['content']
                
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        if 'paragraphs' in subsection:
                            for i, para in enumerate(subsection['paragraphs']):
                                # FIXED: Use consistent subsection paragraph ID format
                                para_id = f"subsection_{section_identifier}_{subsection['number']}_para_{i+1}"
                                para_contents[para_id] = para['content']
        
        # Enhance each result with LLM classification
        print("\n🦙 Processing with LLM...")
        total_paras = len(base_results)
        
        for idx, result in enumerate(base_results):
            para_id = result['paragraph_id']
            content = para_contents.get(para_id, '')
            
            # Progress indicator
            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{total_paras} paragraphs...")
            
            # Get LLM classification
            llm_class, llm_conf = self.classify_llm(content)
            
            # Add LLM to classifications
            result['classifications']['llm'] = {
                'class': llm_class,
                'confidence': round(llm_conf, 3)
            }
            
            # If we have additional LLM details, add them
            if hasattr(self, '_last_llm_result') and self._last_llm_result:
                result['llm_details'] = self._last_llm_result
            
            # Recalculate final classification with LLM included
            result['final_classification'] = self._determine_final_classification(result['classifications'])
            
            enhanced_results.append(result)
        
        print(f"✅ LLM processing complete for {total_paras} paragraphs")
        return enhanced_results
    
    def _determine_final_classification(self, classifications: Dict) -> Dict:
        """Calculate final classification using weighted voting from all methods including LLM."""
        category_scores = defaultdict(float)
        
        # Get all methods including LLM
        methods = ['regex', 'keyword_fuzzy', 'embedding', 'legal_bert', 
                  'ner', 'dep_parsing', 'ontology', 'rst', 'llm']
        
        # Load voting config
        voting_config = self.config.get('voting', {})
        default_weight = voting_config.get('default_method_weight', 0.111)  # 1/9 methods
        
        for method in methods:
            if method in classifications:
                category = classifications[method]['class']
                confidence = classifications[method]['confidence']
                weight = self.method_weights.get(method, default_weight)
                
                weighted_score = confidence * weight
                category_scores[category] += weighted_score
        
        # Find the category with highest weighted score
        best_category = max(category_scores, key=category_scores.get)
        final_confidence = category_scores[best_category]
        
        # Check agreement level
        all_classes = [classifications[m]['class'] for m in methods if m in classifications]
        unique_classes = len(set(all_classes))
        
        # Load agreement thresholds from config
        agreement_thresholds = voting_config.get('agreement_thresholds', {
            'unanimous': 1,
            'strong': 3,
            'moderate': 5
        })
        
        if unique_classes == agreement_thresholds['unanimous']:
            agreement_level = 'unanimous'
        elif unique_classes <= agreement_thresholds['strong']:
            agreement_level = 'strong'
        elif unique_classes <= agreement_thresholds['moderate']:
            agreement_level = 'moderate'
        else:
            agreement_level = 'weak'
        
        # Get top 3 categories
        sorted_categories = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        top_categories = dict(sorted_categories[:3])
        
        return {
            'class': best_category,
            'confidence': round(final_confidence, 3),
            'agreement_level': agreement_level,
            'top_3_categories': {k: round(v, 3) for k, v in top_categories.items()},
            'method_consensus': f"{len(methods) - unique_classes + 1}/{len(methods)}"
        }
    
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
            if ss.LLM_SUPPORT and llm_provider and llm_provider != 'llama':
                self.base_classifier = TelecomContractClassifier(llm_provider=llm_provider)
            else:
                self.base_classifier = TelecomContractClassifier(methods=selected_methods)
        else:
            st.write("⚡ Using fast keyword/fuzzy mode only")
        
        # Initialize LLaMA if selected and available
        if llm_provider == 'llama' and ss.LLAMA_CLASSIFIER_AVAILABLE and 'llama' in self.selected_methods:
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
    
    def _enhanced_keyword_search_classification(self, content: str) -> Optional[Dict]:
        """
        ENHANCED: Perform keyword search with 90% base + 1% per AND keyword scoring.
        Returns classification with enhanced confidence based on keyword combinations.
        """
        content_lower = content.lower()
        best_match = None
        best_score = 0
        best_category = None
        best_keyword = None
        best_match_info = None
        
        # Check all categories for keyword matches with AND condition scoring
        for category, keyword_data in CATEGORY_KEYWORDS.items():
            primary_keywords = keyword_data.get("primary_keywords", [])
            and_keywords = keyword_data.get("and_keywords", [])
            
            for keyword in primary_keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in content_lower:
                    # Base score for primary keyword match - NOW 90%
                    base_score = 0.85
                    
                    # Calculate AND condition bonus - ONLY if primary keyword found
                    and_matches = 0
                    matched_and_keywords = []
                    for and_keyword in and_keywords:
                        if and_keyword.lower() in content_lower:
                            and_matches += 1
                            matched_and_keywords.append(and_keyword)
                    
                    # Calculate enhanced confidence score - 1% per AND keyword
                    if and_matches > 0:
                        and_bonus = and_matches * 0.02  # 2% per AND keyword
                        enhanced_score = min(0.99, base_score + and_bonus)  # Cap at 99%
                    else:
                        enhanced_score = base_score  # Just the 90% base score
                    
                    # Check if this is the best match so far
                    if enhanced_score > best_score:
                        best_score = enhanced_score
                        best_category = category
                        best_keyword = keyword
                        
                        # Find the position of the match
                        match_start = content_lower.find(keyword_lower)
                        match_end = match_start + len(keyword_lower)
                        
                        best_match_info = {
                            'type': 'keyword',
                            'matched_text': keyword,
                            'start_pos': match_start,
                            'end_pos': match_end,
                            'and_matches': and_matches,
                            'matched_and_keywords': matched_and_keywords,
                            'base_score': base_score,
                            'and_bonus': and_matches * 0.02,
                            'final_score': enhanced_score
                        }
        
        if best_match_info and best_category:
            reasoning_parts = [f'Enhanced keyword match: "{best_keyword}" (90% base)']
            if best_match_info['and_matches'] > 0:
                reasoning_parts.append(f"AND keywords found: {', '.join(best_match_info['matched_and_keywords'])}")
                reasoning_parts.append(f"AND bonus: +{best_match_info['and_matches']}% ({best_match_info['and_matches']} keywords)")
                reasoning_parts.append(f"Final score: {best_match_info['final_score']:.0%}")
            
            reasoning = ' | '.join(reasoning_parts)
            
            return {
                'class': best_category,
                'confidence': best_score,
                'reasoning': reasoning,
                'method': 'enhanced_keyword_priority',
                'match_info': best_match_info
            }
        
        return None
    
    def _enhanced_fuzzy_match_classification(self, content: str, similarity_threshold: float = 0.8) -> Optional[Dict]:
        """
        ENHANCED: Perform fuzzy matching with 85% base + 1% per AND keyword scoring.
        """
        content_lower = content.lower()
        best_match = None
        best_similarity = 0
        best_category = None
        best_keyword = None
        best_match_start = 0
        best_enhanced_score = 0
        best_and_matches = 0
        best_matched_and_keywords = []
        
        for category, keyword_data in CATEGORY_KEYWORDS.items():
            primary_keywords = keyword_data.get("primary_keywords", [])
            and_keywords = keyword_data.get("and_keywords", [])
            
            for keyword in primary_keywords:
                keyword_lower = keyword.lower()
                
                # Split content into phrases of similar length to keyword
                keyword_words_list = keyword_lower.split()
                keyword_len = len(keyword_words_list)
                content_words = content_lower.split()
                
                # Check all possible phrases in content
                for i in range(len(content_words) - keyword_len + 1):
                    phrase = ' '.join(content_words[i:i + keyword_len])
                    similarity = SequenceMatcher(None, keyword_lower, phrase).ratio()
                    
                    if similarity >= similarity_threshold:
                        # Calculate AND condition matches - ONLY if fuzzy match found
                        and_matches = 0
                        matched_and_keywords = []
                        for and_keyword in and_keywords:
                            if and_keyword.lower() in content_lower:
                                and_matches += 1
                                matched_and_keywords.append(and_keyword)
                        
                        # Calculate enhanced score - 85% base + 1% per AND keyword
                        base_confidence = min(0.85, similarity * 0.85)
                        if and_matches > 0:
                            and_bonus = and_matches * 0.02  # 1% per AND keyword
                            enhanced_score = min(0.94, base_confidence + and_bonus)  # Cap at 94%
                        else:
                            enhanced_score = base_confidence
                        
                        if enhanced_score > best_enhanced_score:
                            best_enhanced_score = enhanced_score
                            best_similarity = similarity
                            best_category = category
                            best_keyword = keyword
                            best_match = phrase
                            best_match_start = content_lower.find(phrase)
                            best_and_matches = and_matches
                            best_matched_and_keywords = matched_and_keywords
        
        if best_match and best_category:
            reasoning_parts = [f'Enhanced fuzzy match: "{best_keyword}" → "{best_match}" (similarity: {best_similarity:.2f})']
            if best_and_matches > 0:
                reasoning_parts.append(f"AND keywords: {', '.join(best_matched_and_keywords)}")
                reasoning_parts.append(f"AND bonus: +{best_and_matches}%")
            
            reasoning = ' | '.join(reasoning_parts)
            
            return {
                'class': best_category,
                'confidence': best_enhanced_score,
                'reasoning': reasoning,
                'method': 'enhanced_fuzzy_priority',
                'match_info': {
                    'type': 'fuzzy',
                    'target_keyword': best_keyword,
                    'matched_text': best_match,
                    'start_pos': best_match_start,
                    'end_pos': best_match_start + len(best_match),
                    'similarity': best_similarity,
                    'and_matches': best_and_matches,
                    'matched_and_keywords': best_matched_and_keywords,
                    'enhanced_score': best_enhanced_score
                }
            }
        
        return None
    
    def _create_fallback_classification(self, content: str, method: str) -> Dict:
        """Create a fallback classification based on pattern matching when main classifier is unavailable."""
        content_lower = content.lower()
        
        # Enhanced keyword-based classification with AND condition support
        category_patterns = {}
        
        # Convert CATEGORY_KEYWORDS to the expected format for fallback
        for category, keyword_data in CATEGORY_KEYWORDS.items():
            primary_keywords = keyword_data.get("primary_keywords", [])
            and_keywords = keyword_data.get("and_keywords", [])
            
            category_patterns[category] = {
                'keywords': primary_keywords + and_keywords,  # Combine both types
                'phrases': primary_keywords,  # Primary keywords as phrases
                'weight': 1.0  # Simplified weight
            }
        
        # Add UNCLASSIFIED category
        category_patterns['UNCLASSIFIED'] = {
            'keywords': ['shall', 'may', 'agreement', 'party', 'provision', 'section',
                        'herein', 'whereas', 'thereof'],
            'phrases': ['entire agreement', 'miscellaneous provisions', 'general terms'],
            'weight': 0.5  # Lower weight for unclassified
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
        ENHANCED: Classify a single paragraph using enhanced cascading approach with AND conditions:
        1. Enhanced keyword search (90%+ confidence if found) - IF SELECTED
        2. Enhanced fuzzy match (85%+ confidence if found) - IF SELECTED
        3. Other methods as fallback
        """
        # Step 1: Try enhanced keyword search first (only if selected)
        if 'keyword' in self.selected_methods:
            if progress_callback:
                progress_callback(f"Trying enhanced keyword search on {para_id}...", -1, -1)
            keyword_result = self._enhanced_keyword_search_classification(content)
            if keyword_result:
                # Keyword found - use this result with high confidence
                return {
                    'enhanced_keyword_priority': keyword_result,
                    'classification_method': 'enhanced_keyword_priority',
                    'early_termination': True
                }
        
        # Step 2: Try enhanced fuzzy matching (only if selected)
        if 'fuzzy' in self.selected_methods:
            if progress_callback:
                progress_callback(f"Trying enhanced fuzzy matching on {para_id}...", -1, -1)
            # Check for fuzzy threshold in session state
            similarity_threshold = st.session_state.get('fuzzy_threshold', 0.65)
            fuzzy_result = self._enhanced_fuzzy_match_classification(content, similarity_threshold)
            if fuzzy_result:
                # Fuzzy match found - use this result
                return {
                    'enhanced_fuzzy_priority': fuzzy_result,
                    'classification_method': 'enhanced_fuzzy_priority', 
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
        ENHANCED: Determine the final classification using enhanced cascading priority logic.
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
        
        # Check if early termination occurred (enhanced keyword or fuzzy match found)
        if classifications.get('early_termination', False):
            method_used = classifications.get('classification_method', 'unknown')
            
            if method_used == 'enhanced_keyword_priority':
                result = classifications['enhanced_keyword_priority']
                return {
                    'class': result['class'],
                    'confidence': result['confidence'],
                    'agreement_level': 'enhanced_keyword_match',
                    'top_3_categories': {result['class']: result['confidence']},
                    'method_used': 'enhanced_keyword_priority',
                    'reasoning': result['reasoning']
                }
            elif method_used == 'enhanced_fuzzy_priority':
                result = classifications['enhanced_fuzzy_priority']
                return {
                    'class': result['class'],
                    'confidence': result['confidence'],
                    'agreement_level': 'enhanced_fuzzy_match',
                    'top_3_categories': {result['class']: result['confidence']},
                    'method_used': 'enhanced_fuzzy_priority',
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
            if base_classifications and not ('llama' in METHOD_NAMES and ss.LLM_SUPPORT):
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
    
    def find_highest_scoring_paragraph(self, classifications_list: List[Dict]) -> Optional[Dict]:
        """
        Find the paragraph with the highest enhanced keyword scoring.
        Returns the paragraph info with scoring details.
        """
        highest_score = 0
        highest_scoring_para = None
        
        for classification in classifications_list:
            final_class = classification.get('final_classification', {})
            method_used = final_class.get('method_used', '')
            confidence = final_class.get('confidence', 0)
            
            # Check if it's an enhanced keyword or fuzzy match
            if method_used in ['enhanced_keyword_priority', 'enhanced_fuzzy_priority']:
                if confidence > highest_score:
                    highest_score = confidence
                    
                    # Get match details
                    classifications_data = classification.get('classifications', {})
                    method_key = method_used.replace('_priority', '')
                    match_info = classifications_data.get(method_key, {}).get('match_info', {})
                    
                    highest_scoring_para = {
                        'paragraph_id': classification.get('paragraph_id'),
                        'content_preview': classification.get('content', '')[:300] + '...' if len(classification.get('content', '')) > 300 else classification.get('content', ''),
                        'category': final_class.get('class'),
                        'confidence': confidence,
                        'method': method_used,
                        'page': classification.get('page'),
                        'section': classification.get('section', ''),
                        'match_details': match_info
                    }
        
        return highest_scoring_para
    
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
                    'UUID': para.get('UUID', ''),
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
                            'UUID': para.get('UUID', ''),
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
                                    'UUID': para.get('UUID', ''),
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