#!/usr/bin/env python3
"""
Enhanced Telecom contract paragraph classifier with LLM support.
Adds LLM-based classification as the 9th method.
"""

import os
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# Import the base classifier and its components - THIS IS THE CRITICAL FIX
from complete_telecom_classifier1 import TelecomContractClassifier

# Check for optional LLM libraries
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from transformers import pipeline
    LOCAL_LLM_AVAILABLE = True
except ImportError:
    LOCAL_LLM_AVAILABLE = False


class TelecomContractClassifierWithLLM(TelecomContractClassifier):
    """Extended classifier that includes LLM-based classification."""
    
    def __init__(self, method_weights=None, llm_provider='local', api_key=None):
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
        super().__init__(method_weights=self.method_weights)
        
        # Initialize LLM
        self.llm_provider = llm_provider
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
            
        elif self.llm_provider == 'local' and LOCAL_LLM_AVAILABLE:
            try:
                # Use a smaller model that can run locally
                self.local_llm = pipeline(
                    "text-classification",
                    model="microsoft/deberta-v3-base",
                    device=-1  # CPU
                )
                self.llm_available = True
            except Exception as e:
                print(f"Warning: Could not load local LLM: {e}")
                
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
    
    def _classify_openai(self, text: str) -> Tuple[str, float]:
        """Classify using OpenAI API."""
        try:
            # Create a prompt for classification
            categories_list = "\n".join([
                f"- {cat}: {info['description']}"
                for cat, info in self.categories.items()
            ])
            
            prompt = f"""Classify the following legal contract paragraph into one of these categories:

{categories_list}

Paragraph:
"{text}"

Respond with ONLY the category name and confidence score (0-1) in the format:
CATEGORY_NAME|0.95

Category:"""
            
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
        """Classify using local LLM with zero-shot classification."""
        try:
            # Use zero-shot classification with category descriptions
            from transformers import pipeline
            
            classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1
            )
            
            # Create candidate labels with descriptions
            candidate_labels = []
            label_to_category = {}
            
            for category, info in self.categories.items():
                label = f"{info['description']}"
                candidate_labels.append(label)
                label_to_category[label] = category
            
            result = classifier(
                text,
                candidate_labels=candidate_labels,
                hypothesis_template="This legal text is about {}.",
                multi_label=False
            )
            
            # Get top result
            top_label = result['labels'][0]
            top_score = result['scores'][0]
            category = label_to_category[top_label]
            
            return category, top_score
            
        except Exception as e:
            print(f"Local LLM classification error: {e}")
            return "GENERAL_PROVISIONS", 0.1
    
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
    
    def create_llm_prompt_template(self) -> str:
        """Create a reusable prompt template for LLM classification."""
        template = """You are a legal contract analysis expert. Classify the following contract paragraph into exactly ONE of these categories:

SERVICE_DESCRIPTION: Description of services, service levels, and technical specifications
PAYMENT_TERMS: Payment obligations, billing, pricing, and financial terms
TERM_TERMINATION: Contract duration, renewal, and termination conditions
LIABILITY_INDEMNIFICATION: Limitation of liability, indemnification, and risk allocation
CONFIDENTIALITY: Confidential information handling and disclosure restrictions
COMPLIANCE_REGULATORY: Legal compliance, regulatory requirements, and government obligations
SECURITY_DEPOSIT: Security deposits, financial guarantees, and credit requirements
FORCE_MAJEURE: Unforeseeable circumstances and exemptions from performance
DISPUTE_RESOLUTION: Dispute resolution, jurisdiction, and governing law
GENERAL_PROVISIONS: Miscellaneous provisions including assignment, notices, and amendments

Consider these factors:
1. Primary topic and purpose of the paragraph
2. Legal terminology and concepts used
3. Contractual obligations or rights being defined
4. Context within a telecommunications service agreement

Paragraph to classify:
{text}

Provide your classification in this format:
Category: [CATEGORY_NAME]
Confidence: [0.00-1.00]
Reasoning: [Brief explanation]

Classification:"""
        return template
    
    def process_json(self, json_path: str) -> List[Dict]:
        """Process the result.json file and classify all paragraphs including LLM."""
        # First, process using parent class to get all 8 classifications
        base_results = super().process_json(json_path)
        
        # Now add LLM classification to each result
        enhanced_results = []
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Create a mapping of paragraph_id to content
        para_contents = {}
        
        # Extract content from opening paragraphs
        if 'opening_paragraphs' in data:
            for i, para in enumerate(data['opening_paragraphs']):
                para_id = f"opening_para_{i+1}"
                para_contents[para_id] = para['content']
        
        # Extract content from sections
        if 'sections' in data:
            for section in data['sections']:
                section_num = section.get('number', 'unnumbered')
                
                if 'paragraphs' in section:
                    for i, para in enumerate(section['paragraphs']):
                        para_id = f"section_{section_num}_para_{i+1}"
                        para_contents[para_id] = para['content']
                
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        if 'paragraphs' in subsection:
                            for i, para in enumerate(subsection['paragraphs']):
                                para_id = f"subsection_{section_num}_{subsection['number']}_para_{i+1}"
                                para_contents[para_id] = para['content']
        
        # Enhance each result with LLM classification
        for result in base_results:
            para_id = result['paragraph_id']
            content = para_contents.get(para_id, '')
            
            # Get LLM classification
            llm_class, llm_conf = self.classify_llm(content)
            
            # Add LLM to classifications
            result['classifications']['llm'] = {
                'class': llm_class,
                'confidence': round(llm_conf, 3)
            }
            
            # Recalculate final classification with LLM included
            result['final_classification'] = self.calculate_final_classification(result['classifications'])
            
            enhanced_results.append(result)
        
        return enhanced_results
    
    def calculate_final_classification(self, classifications: Dict) -> Dict:
        """Override to include LLM in the weighted voting."""
        # Get all methods including LLM
        methods = ['regex', 'keyword_fuzzy', 'embedding', 'legal_bert', 
                  'ner', 'dep_parsing', 'ontology', 'rst', 'llm']
        
        # Use parent's calculation method but with updated weights
        return super().calculate_final_classification(classifications)


def main():
    """Example usage of LLM-enhanced classifier."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced telecom contract classifier with LLM')
    parser.add_argument('--input-json', default="result.json", help='Path to result.json file')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--llm-provider', choices=['openai', 'local', 'mock'], 
                       default='mock', help='LLM provider to use')
    parser.add_argument('--api-key', help='API key for LLM provider')
    parser.add_argument('--test-paragraph', help='Test a single paragraph')
    
    args = parser.parse_args()
    
    # Initialize classifier with LLM
    print(f"Initializing classifier with {args.llm_provider} LLM provider...")
    classifier = TelecomContractClassifierWithLLM(
        llm_provider=args.llm_provider,
        api_key=args.api_key
    )
    
    if args.test_paragraph:
        # Test single paragraph
        result = classifier.classify_llm(args.test_paragraph)
        print(f"\nLLM Classification: {result[0]} (Confidence: {result[1]:.1%})")
        
        # Show prompt template
        if args.llm_provider == 'openai':
            print("\nPrompt template used:")
            print(classifier.create_llm_prompt_template())
    else:
        # Process full document
        results = classifier.process_json(args.input_json)
        
        output_path = args.output or f'llm_enhanced_classifications_{args.llm_provider}.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nClassifications saved to {output_path}")


if __name__ == "__main__":
    main()
