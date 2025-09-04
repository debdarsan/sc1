#!/usr/bin/env python3
"""
Enhanced Telecom contract paragraph classifier with LLM support.
FIXED: Consistent content mapping for decimal subsections and proper paragraph ID handling.
"""

import os
import re
import json
import requests
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# Import the base classifier and its components
from complete_telecom_classifier1 import TelecomContractClassifier

# Check for optional LLM libraries
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class LlamaLocalClassifier:
    """Local LLaMA classifier using Ollama"""
    
    def __init__(self, model_name: str = "llama3.2:3b", ollama_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.ollama_url = ollama_url.rstrip('/')
        self.available = False
        self.available_models = []
        self.debug_info = {}
        
        # Default categories - can be overridden
        self.telecom_categories = [
            "SERVICE_DESCRIPTION",
            "PAYMENT_TERMS", 
            "TERM_TERMINATION",
            "LIABILITY_INDEMNIFICATION",
            "CONFIDENTIALITY",
            "COMPLIANCE_REGULATORY",
            "SECURITY_DEPOSIT",
            "FORCE_MAJEURE",
            "DISPUTE_RESOLUTION",
            "GENERAL_PROVISIONS"
        ]
        
        # Category descriptions for better prompting
        self.category_descriptions = {
            "SERVICE_DESCRIPTION": "Description of services, service levels, and technical specifications",
            "PAYMENT_TERMS": "Payment obligations, billing, pricing, and financial terms",
            "TERM_TERMINATION": "Contract duration, renewal, and termination conditions",
            "LIABILITY_INDEMNIFICATION": "Limitation of liability, indemnification, and risk allocation",
            "CONFIDENTIALITY": "Confidential information handling and disclosure restrictions",
            "COMPLIANCE_REGULATORY": "Legal compliance, regulatory requirements, and government obligations",
            "SECURITY_DEPOSIT": "Security deposits, financial guarantees, and credit requirements",
            "FORCE_MAJEURE": "Unforeseeable circumstances and exemptions from performance",
            "DISPUTE_RESOLUTION": "Dispute resolution, jurisdiction, and governing law",
            "GENERAL_PROVISIONS": "Miscellaneous provisions including assignment, notices, and amendments"
        }
        
        self._check_availability()
    
    def _check_availability(self) -> bool:
        """Check if LLaMA/Ollama is available with detailed debugging"""
        self.debug_info = {
            "ollama_url": self.ollama_url,
            "model_name": self.model_name,
            "connection_test": False,
            "models_endpoint_test": False,
            "available_models": [],
            "model_found": False,
            "errors": []
        }
        
        try:
            # Test connection
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=10)
            
            if response.status_code == 200:
                self.debug_info["models_endpoint_test"] = True
                models_data = response.json()
                
                if 'models' in models_data:
                    self.available_models = [model.get('name', '') for model in models_data['models']]
                    self.debug_info["available_models"] = self.available_models
                    
                    # Enhanced model matching
                    model_found = False
                    original_model_name = self.model_name
                    
                    for available_model in self.available_models:
                        if self.model_name == available_model:
                            model_found = True
                            break
                        elif self.model_name in available_model:
                            model_found = True
                            self.model_name = available_model
                            break
                    
                    # Try common variations if not found
                    if not model_found:
                        variations = [
                            f"{original_model_name}:latest",
                            f"{original_model_name}:3b",
                            f"{original_model_name}:7b",
                            f"{original_model_name}:8b"
                        ]
                        
                        for variation in variations:
                            if variation in self.available_models:
                                model_found = True
                                self.model_name = variation
                                break
                    
                    self.debug_info["model_found"] = model_found
                    
                    if model_found:
                        self.available = True
                    else:
                        self.debug_info["errors"].append(f"Model '{original_model_name}' not found")
                else:
                    self.debug_info["errors"].append("No 'models' key in response")
            else:
                self.debug_info["errors"].append(f"HTTP {response.status_code}")
                
        except Exception as e:
            self.debug_info["errors"].append(str(e))
        
        return self.available
    
    def get_debug_info(self) -> dict:
        """Get detailed debug information"""
        return self.debug_info
    
    def test_generate_endpoint(self) -> dict:
        """Test both old and new API endpoints"""
        if not self.available:
            return {"error": "Model not available", "available": False, "success": False}
        
        # Try new OpenAI-compatible endpoint first
        try:
            response = requests.post(
                f"{self.ollama_url}/v1/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": "Say 'hello' in one word."}],
                    "temperature": 0.1,
                    "max_tokens": 10
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                return {
                    "success": True,
                    "status_code": response.status_code,
                    "response": content,
                    "available": True,
                    "endpoint": "v1_chat_completions"
                }
        except Exception:
            pass
        
        # Try old generate endpoint
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": "Say 'hello' in one word.",
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 10}
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    "success": True,
                    "status_code": response.status_code,
                    "response": result.get('response', ''),
                    "available": True,
                    "endpoint": "api_generate"
                }
        except Exception:
            pass
        
        return {"error": "All endpoints failed", "available": False, "success": False}
    
    def classify_content(self, content: str) -> Dict:
        """Classify content using local LLaMA model"""
        if not self.available:
            return {"error": "LLaMA not available", "success": False}
        
        # Try chat completions API first
        result = self._try_chat_completions_api(content)
        if result.get('success'):
            return result
        
        # Try generate API
        result = self._try_generate_api(content)
        if result.get('success'):
            return result
        
        # Return error
        return {"error": "Both LLaMA API endpoints failed", "success": False}
    
    def _try_chat_completions_api(self, content: str) -> Dict:
        """Try the new OpenAI-compatible chat completions API"""
        try:
            prompt = self._create_classification_prompt(content)
            
            response = requests.post(
                f"{self.ollama_url}/v1/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "You are a legal expert specializing in telecommunications contracts. Respond only with valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.1,
                    "max_tokens": 500
                },
                timeout=60
            )
            
            if response.status_code == 200:
                llama_response = response.json()
                choices = llama_response.get('choices', [])
                
                if choices:
                    generated_text = choices[0].get('message', {}).get('content', '')
                    parsed_result = self._parse_llama_response(generated_text)
                    if parsed_result:
                        parsed_result['api_used'] = 'chat_completions'
                        parsed_result['success'] = True
                        return parsed_result
            
            return {"success": False, "error": f"Chat API error: {response.status_code}"}
                
        except Exception as e:
            return {"success": False, "error": f"Chat API exception: {str(e)}"}
    
    def _try_generate_api(self, content: str) -> Dict:
        """Try the older generate API"""
        try:
            prompt = self._create_classification_prompt(content)
            
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "top_p": 0.9,
                        "num_predict": 500
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                llama_response = response.json()
                generated_text = llama_response.get('response', '')
                parsed_result = self._parse_llama_response(generated_text)
                if parsed_result:
                    parsed_result['api_used'] = 'generate'
                    parsed_result['success'] = True
                    return parsed_result
            
            return {"success": False, "error": f"Generate API error: {response.status_code}"}
                
        except Exception as e:
            return {"success": False, "error": f"Generate API exception: {str(e)}"}
    
    def _create_classification_prompt(self, content: str) -> str:
        """Create a structured prompt for LLaMA classification"""
        # Use category_descriptions if available, otherwise just list categories
        if hasattr(self, 'category_descriptions') and self.category_descriptions:
            categories_str = "\n".join([
                f"{i+1}. {cat}: {self.category_descriptions.get(cat, cat)}" 
                for i, cat in enumerate(self.telecom_categories)
            ])
        else:
            categories_str = "\n".join([
                f"{i+1}. {cat}" 
                for i, cat in enumerate(self.telecom_categories)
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
        
        return prompt
    
    def _parse_llama_response(self, generated_text: str) -> Dict:
        """Parse LLaMA response and extract classification JSON"""
        try:
            clean_text = generated_text.strip()
            
            # Look for JSON in the response
            json_patterns = [
                r'\{[^{}]*"category"[^{}]*\}',
                r'\{.*?\}',
                r'\{.*\}'
            ]
            
            for pattern in json_patterns:
                json_match = re.search(pattern, clean_text, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    try:
                        result = json.loads(json_str)
                        if result.get('category') in self.telecom_categories:
                            result['method'] = 'LLaMA Local'
                            result['model_name'] = self.model_name
                            result['raw_response'] = generated_text[:500]
                            return result
                    except json.JSONDecodeError:
                        continue
            
            return None
                
        except Exception:
            return None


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


def main():
    """Example usage of LLM-enhanced classifier."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced telecom contract classifier with LLM')
    parser.add_argument('--input-json', default="result.json", help='Path to result.json file')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--llm-provider', choices=['openai', 'local', 'mock'], 
                       default='local', help='LLM provider to use')
    parser.add_argument('--api-key', help='API key for LLM provider')
    parser.add_argument('--llama-model', default='llama3.2:3b', help='LLaMA model to use')
    parser.add_argument('--ollama-url', default='http://localhost:11434', help='Ollama server URL')
    parser.add_argument('--test-paragraph', help='Test a single paragraph')
    parser.add_argument('--test-connection', action='store_true', help='Test LLaMA connection')
    parser.add_argument('--config', default='classifier_config.json', help='Path to classifier configuration')
    
    args = parser.parse_args()
    
    # Initialize classifier with LLM
    print(f"Initializing classifier with {args.llm_provider} LLM provider...")
    if args.llm_provider == 'local':
        print(f"Using model: {args.llama_model}")
        print(f"Ollama URL: {args.ollama_url}")
    
    classifier = TelecomContractClassifierWithLLM(
        config_path=args.config,
        llm_provider=args.llm_provider,
        api_key=args.api_key,
        llama_model=args.llama_model,
        ollama_url=args.ollama_url
    )
    
    # Test connection if requested
    if args.test_connection and args.llm_provider == 'local':
        if classifier.llama_classifier:
            print("\n🔍 Testing LLaMA connection...")
            debug_info = classifier.llama_classifier.get_debug_info()
            print(f"Available: {classifier.llama_classifier.available}")
            print(f"Model: {classifier.llama_classifier.model_name}")
            print(f"Available models: {', '.join(debug_info.get('available_models', []))}")
            
            if debug_info.get('errors'):
                print("Errors:")
                for error in debug_info['errors']:
                    print(f"  - {error}")
            
            # Test endpoints
            print("\n🔍 Testing endpoints...")
            test_result = classifier.llama_classifier.test_generate_endpoint()
            print(f"Endpoint test: {'✅ Success' if test_result.get('success') else '❌ Failed'}")
            if test_result.get('success'):
                print(f"Endpoint used: {test_result.get('endpoint')}")
            else:
                print(f"Error: {test_result.get('error')}")
        return
    
    if args.test_paragraph:
        # Test single paragraph
        print(f"\nTesting paragraph classification...")
        llm_class, llm_conf = classifier.classify_llm(args.test_paragraph)
        print(f"\nLLM Classification: {llm_class} (Confidence: {llm_conf:.1%})")
        
        # Show additional details if available
        if hasattr(classifier, '_last_llm_result') and classifier._last_llm_result:
            result = classifier._last_llm_result
            print(f"Method: {result.get('method', 'Unknown')}")
            print(f"Reasoning: {result.get('reasoning', 'N/A')}")
            if result.get('key_indicators'):
                print(f"Key indicators: {', '.join(result['key_indicators'])}")
            if result.get('error'):
                print(f"Error: {result['error']}")
    else:
        # Process full document
        results = classifier.process_json(args.input_json)
        
        output_path = args.output or f'llm_enhanced_classifications_{args.llm_provider}.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nClassifications saved to {output_path}")
        
        # Summary statistics
        llm_success_count = sum(1 for r in results 
                               if r['classifications'].get('llm', {}).get('confidence', 0) > 0.1)
        print(f"\nLLM Classification Summary:")
        print(f"  Total paragraphs: {len(results)}")
        print(f"  LLM classifications: {llm_success_count}")
        print(f"  Success rate: {(llm_success_count/len(results)*100):.1f}%")


if __name__ == "__main__":
    main()