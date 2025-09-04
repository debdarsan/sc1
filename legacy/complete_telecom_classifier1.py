#!/usr/bin/env python3
"""
Enhanced Legal contract paragraph classifier using multiple methods.
FIXED: Correct content mapping for consistent paragraph ID handling including decimal subsections.
"""

from asyncio import subprocess
import re
import json
import sys
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from rapidfuzz.fuzz import partial_ratio
from chromadb.config import Settings
import chromadb
from chromadb.utils import embedding_functions
import spacy
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from collections import defaultdict
import nltk
from nltk.tree import Tree
import networkx as nx
import os


@dataclass
class EnhancedClassificationResult:
    """Stores classification results for all methods."""
    paragraph_id: str
    regex_class: str
    regex_confidence: float
    keyword_class: str
    keyword_confidence: float
    embedding_class: str
    embedding_confidence: float
    legal_bert_class: str
    legal_bert_confidence: float
    ner_class: str
    ner_confidence: float
    dep_parsing_class: str
    dep_parsing_confidence: float
    ontology_class: str
    ontology_confidence: float
    rst_class: str
    rst_confidence: float


class TelecomContractClassifier:
    """Enhanced classifier for legal contract paragraphs using multiple NLP methods."""
    
    def __init__(self, config_path: Optional[str] = None, method_weights: Optional[Dict] = None):
        """
        Initialize classifier with external configuration.
        
        Args:
            config_path: Path to JSON configuration file
            method_weights: Optional override for method weights
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Method weights (can be overridden)
        self.method_weights = method_weights or self.config.get('method_weights', {
            'regex': 0.10,
            'keyword_fuzzy': 0.10,
            'embedding': 0.15,
            'legal_bert': 0.20,
            'ner': 0.15,
            'dep_parsing': 0.10,
            'ontology': 0.10,
            'rst': 0.10
        })
        
        # Validate and normalize weights
        total_weight = sum(self.method_weights.values())
        if abs(total_weight - 1.0) > 0.001:
            for method in self.method_weights:
                self.method_weights[method] /= total_weight
        
        # Load categories from config
        self.categories = self.config.get('categories', self._get_default_categories())
        
        # Load thresholds
        self.thresholds = self.config.get('thresholds', {
            'min_confidence': 0.1,
            'fuzzy_threshold': 0.7,
            'keyword_weight_decay': 0.05,
            'pattern_weight': 0.3,
            'context_weight': 0.2,
            'confidence_cap': 0.95,
            'confidence_boost': 1.2
        })
        
        # Load model configurations
        self.model_config = self.config.get('models', {
            'spacy_model': 'en_core_web_sm',
            'chroma_db_path': './chroma_db',
            'embedding_model': 'all-MiniLM-L6-v2',
            'legal_bert_model': 'nlpaueb/legal-bert-base-uncased',
            'bert_fallback_model': 'bert-base-uncased',
            'max_token_length': 512
        })
        
        # Initialize components
        self._initialize_nlp_models()
        self._initialize_embeddings()
        self._initialize_ontologies()
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from file or use defaults."""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Check for default config file
        default_config_path = "classifier_config.json"
        if os.path.exists(default_config_path):
            with open(default_config_path, 'r') as f:
                return json.load(f)
        
        # Return empty config to use defaults
        return {}
    
    def _get_default_categories(self) -> Dict:
        """Get default categories if not provided in config."""
        return {
            "UNCLASSIFIED": {
                "description": "General content that doesn't fit specific categories",
                "keywords": ["general", "standard", "default"],
                "patterns": [],
                "entities": [],
                "dep_patterns": [],
                "ontology_concepts": [],
                "rst_relations": []
            }
        }
    
    def _initialize_nlp_models(self):
        """Initialize NLP models for various classification methods."""
        # Load spaCy model
        spacy_model = self.model_config.get('spacy_model', 'en_core_web_sm')
        try:
            self.nlp = spacy.load(spacy_model)
        except:
            print(f"Installing spaCy model: {spacy_model}...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", spacy_model])
            self.nlp = spacy.load(spacy_model)
        
        # Try to load Legal-BERT, fall back to standard BERT
        legal_bert_model = self.model_config.get('legal_bert_model')
        bert_fallback_model = self.model_config.get('bert_fallback_model')
        
        try:
            if legal_bert_model:
                self.tokenizer = AutoTokenizer.from_pretrained(legal_bert_model)
                self.legal_bert = AutoModelForSequenceClassification.from_pretrained(
                    legal_bert_model, 
                    num_labels=len(self.categories)
                )
                self.use_legal_bert = True
                print(f"Successfully loaded Legal-BERT model: {legal_bert_model}")
            else:
                raise ValueError("No Legal-BERT model specified")
        except Exception as e:
            print(f"Legal-BERT not available ({str(e)}), using fallback: {bert_fallback_model}")
            self.use_legal_bert = False
            # Fall back to standard BERT
            if bert_fallback_model:
                self.tokenizer = AutoTokenizer.from_pretrained(bert_fallback_model)
                self.legal_bert = AutoModelForSequenceClassification.from_pretrained(
                    bert_fallback_model, 
                    num_labels=len(self.categories)
                )
        
        # Initialize NLTK for RST parsing
        nltk.download('punkt', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        
    def _initialize_embeddings(self):
        """Initialize Chroma collection for embedding-based classification."""
        chroma_path = self.model_config.get('chroma_db_path', './chroma_db')
        embedding_model = self.model_config.get('embedding_model', 'all-MiniLM-L6-v2')
        
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        
        collection_name = self.config.get('chroma_collection_name', 'legal_categories')
        
        try:
            self.chroma_client.delete_collection(collection_name)
        except:
            pass
        
        try:
            self.collection = self.chroma_client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
        
        # Add category descriptions to collection
        documents = []
        metadatas = []
        ids = []
        
        for category, info in self.categories.items():
            doc = f"{info['description']}. Keywords: {', '.join(info['keywords'])}"
            documents.append(doc)
            metadatas.append({"category": category})
            ids.append(category)
        
        if documents:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
    
    def _initialize_ontologies(self):
        """Initialize legal ontology structures."""
        self.ontology = nx.DiGraph()
        
        # Load ontology from config
        ontology_config = self.config.get('ontology_hierarchy', {})
        
        # First, collect ALL concepts from categories
        all_concepts = set()
        for category, info in self.categories.items():
            concepts = info.get('ontology_concepts', [])
            all_concepts.update(concepts)
        
        # Add all concepts as nodes
        for concept in all_concepts:
            self.ontology.add_node(concept)
        
        # Add parent nodes and edges from config
        for parent, children in ontology_config.items():
            if parent not in self.ontology:
                self.ontology.add_node(parent)
            for child in children:
                if child in self.ontology:  # Only add edge if child exists
                    self.ontology.add_edge(parent, child)
                    
    def classify_regex(self, text: str) -> Tuple[str, float]:
        """Classify using regex pattern matching."""
        scores = {}
        
        for category, info in self.categories.items():
            patterns = info.get('patterns', [])
            matches = 0
            
            for pattern in patterns:
                if re.search(pattern, text):
                    matches += 1
            
            if patterns:
                scores[category] = matches / len(patterns)
            else:
                scores[category] = 0
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)

    def classify_keyword_fuzzy(self, text: str) -> Tuple[str, float]:
        """Classify using keyword matching with fuzzy logic."""
        text_lower = text.lower()
        scores = {}
        fuzzy_threshold = self.thresholds.get('fuzzy_threshold', 0.7)
        
        for category, info in self.categories.items():
            keyword_scores = []
            
            for keyword in info.get('keywords', []):
                if keyword.lower() in text_lower:
                    keyword_scores.append(1.0)
                else:
                    fuzzy_score = partial_ratio(keyword.lower(), text_lower) / 100.0
                    if fuzzy_score > fuzzy_threshold:
                        keyword_scores.append(fuzzy_score)
            
            if keyword_scores:
                scores[category] = sum(keyword_scores) / len(info.get('keywords', [1]))
            else:
                scores[category] = 0
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def classify_embedding(self, text: str) -> Tuple[str, float]:
        """Classify using Chroma embedding similarity."""
        n_results = self.config.get('embedding_n_results', 3)
        
        results = self.collection.query(
            query_texts=[text],
            n_results=n_results
        )
        
        if results['metadatas'] and results['metadatas'][0]:
            best_category = results['metadatas'][0][0]['category']
            distance = results['distances'][0][0]
            confidence = max(0, 1 - (distance / 2))
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def classify_legal_bert(self, text: str) -> Tuple[str, float]:
        """Classify using BERT-based model with legal domain adaptation."""
        if not self.use_legal_bert:
            # If no legal BERT available, use enhanced keyword + context analysis
            return self._classify_bert_fallback(text)
        
        max_length = self.model_config.get('max_token_length', 512)
        
        # Tokenize input
        inputs = self.tokenizer(
            text, 
            truncation=True, 
            padding=True, 
            max_length=max_length, 
            return_tensors="pt"
        )
        
        # Get predictions
        with torch.no_grad():
            outputs = self.legal_bert(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
        
        # Map to categories
        category_list = list(self.categories.keys())
        best_idx = torch.argmax(probs).item()
        confidence = probs[0][best_idx].item()
        
        return category_list[best_idx], confidence
    
    def _classify_bert_fallback(self, text: str) -> Tuple[str, float]:
        """Enhanced fallback when Legal-BERT is not available."""
        text_lower = text.lower()
        scores = {}
        
        # Load context terms from config
        context_terms = self.config.get('bert_context_terms', {})
        weight_decay = self.thresholds.get('keyword_weight_decay', 0.05)
        pattern_weight = self.thresholds.get('pattern_weight', 0.3)
        context_weight = self.thresholds.get('context_weight', 0.2)
        
        for category, info in self.categories.items():
            score = 0
            total_weight = 0
            
            # Keyword matching with position weighting
            keywords = info.get('keywords', [])
            for i, keyword in enumerate(keywords):
                # Higher weight for more important keywords (earlier in list)
                weight = 1.0 - (i * weight_decay)
                if keyword.lower() in text_lower:
                    score += weight
                total_weight += weight
            
            # Pattern matching bonus
            patterns = info.get('patterns', [])
            pattern_matches = sum(1 for p in patterns if re.search(p, text))
            if patterns:
                score += pattern_matches * pattern_weight
                total_weight += len(patterns) * pattern_weight
            
            # Context analysis
            if category in context_terms:
                context_score = sum(context_weight for term in context_terms[category] 
                                  if term in text_lower)
                score += context_score
                total_weight += len(context_terms[category]) * context_weight
            
            scores[category] = score / total_weight if total_weight > 0 else 0
        
        best_category = max(scores, key=scores.get)
        confidence_cap = self.thresholds.get('confidence_cap', 0.95)
        confidence_boost = self.thresholds.get('confidence_boost', 1.2)
        confidence = min(confidence_cap, scores[best_category] * confidence_boost)
        
        return best_category, confidence
    
    def classify_ner(self, text: str) -> Tuple[str, float]:
        """Classify using Named Entity Recognition."""
        doc = self.nlp(text)
        
        # Extract entities
        entity_types = [ent.label_ for ent in doc.ents]
        entity_texts = [ent.text.lower() for ent in doc.ents]
        
        # Load NER mappings from config
        ner_mappings = self.config.get('ner_entity_mappings', {})
        
        scores = {}
        for category, info in self.categories.items():
            score = 0
            matches = 0
            
            # Check entity type matches
            expected_entities = info.get('entities', [])
            for expected in expected_entities:
                if expected in entity_types:
                    matches += 1
                # Check for specific terms in entity texts using config mappings
                elif expected in ner_mappings:
                    if any(e in entity_texts for e in ner_mappings[expected]):
                        matches += 1
            
            if expected_entities:
                score = matches / len(expected_entities)
            
            scores[category] = score
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def classify_dependency_parsing(self, text: str) -> Tuple[str, float]:
        """Classify using dependency parsing patterns."""
        doc = self.nlp(text)
        
        # Extract dependency patterns
        dep_patterns = []
        for token in doc:
            if token.dep_ != "punct":
                pattern = f"{token.dep_}:{token.lemma_}"
                dep_patterns.append(pattern)
        
        scores = {}
        for category, info in self.categories.items():
            score = 0
            matches = 0
            
            expected_patterns = info.get('dep_patterns', [])
            for expected in expected_patterns:
                if any(expected in pattern for pattern in dep_patterns):
                    matches += 1
            
            if expected_patterns:
                score = matches / len(expected_patterns)
            
            scores[category] = score
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def classify_ontology(self, text: str) -> Tuple[str, float]:
        """Classify using legal ontology matching."""
        text_lower = text.lower()
        scores = {}
        
        # Load ontology weights from config
        direct_weight = self.config.get('ontology_weights', {}).get('direct', 1.0)
        parent_weight = self.config.get('ontology_weights', {}).get('parent', 0.5)
        
        for category, info in self.categories.items():
            score = 0
            ontology_concepts = info.get('ontology_concepts', [])
            
            for concept in ontology_concepts:
                # Check direct concept mention
                if concept.lower() in text_lower:
                    score += direct_weight
                # Check parent concepts ONLY if concept exists in graph
                elif concept in self.ontology:
                    try:
                        for parent in self.ontology.predecessors(concept):
                            if parent.lower() in text_lower:
                                score += parent_weight
                    except:
                        pass
                
            if ontology_concepts:
                scores[category] = score / len(ontology_concepts)
            else:
                scores[category] = 0
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def classify_rst(self, text: str) -> Tuple[str, float]:
        """Classify using Rhetorical Structure Theory analysis."""
        # Load RST markers from config
        rst_markers = self.config.get('rst_markers', {
            'condition': ['if', 'unless', 'provided that', 'in the event'],
            'elaboration': ['specifically', 'namely', 'including', 'such as'],
            'exception': ['except', 'excluding', 'other than', 'notwithstanding'],
            'temporal': ['after', 'before', 'upon', 'during', 'within'],
            'purpose': ['for', 'in order to', 'so that', 'to'],
            'concession': ['although', 'even though', 'despite', 'however'],
            'penalty': ['penalty', 'fine', 'charge', 'damages'],
            'violation': ['breach', 'violate', 'fail', 'default'],
            'exemption': ['waive', 'exempt', 'excuse', 'relief'],
            'override': ['override', 'supersede', 'prevail', 'notwithstanding']
        })
        
        text_lower = text.lower()
        found_relations = []
        
        for relation, markers in rst_markers.items():
            if any(marker in text_lower for marker in markers):
                found_relations.append(relation)
        
        scores = {}
        for category, info in self.categories.items():
            score = 0
            expected_relations = info.get('rst_relations', [])
            
            for expected in expected_relations:
                if expected in found_relations:
                    score += 1
            
            if expected_relations:
                scores[category] = score / len(expected_relations)
            else:
                scores[category] = 0
        
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
            
            min_conf = self.thresholds.get('min_confidence', 0.1)
            if confidence < min_conf:
                return "UNCLASSIFIED", min_conf
            
            return best_category, confidence
        
        return "UNCLASSIFIED", self.thresholds.get('min_confidence', 0.1)
    
    def _determine_final_classification(self, classifications: Dict) -> Dict:
        """Calculate final classification using weighted voting from all methods."""
        category_scores = defaultdict(float)
        
        # Get all methods
        methods = ['regex', 'keyword_fuzzy', 'embedding', 'legal_bert', 
                  'ner', 'dep_parsing', 'ontology', 'rst']
        
        # Load voting config
        voting_config = self.config.get('voting', {})
        default_weight = voting_config.get('default_method_weight', 0.125)
        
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
    
    def classify_paragraph(self, paragraph_text: str, paragraph_id: str) -> EnhancedClassificationResult:
        """Classify a paragraph using all methods."""
        # Run all classification methods
        regex_class, regex_conf = self.classify_regex(paragraph_text)
        keyword_class, keyword_conf = self.classify_keyword_fuzzy(paragraph_text)
        embedding_class, embedding_conf = self.classify_embedding(paragraph_text)
        legal_bert_class, legal_bert_conf = self.classify_legal_bert(paragraph_text)
        ner_class, ner_conf = self.classify_ner(paragraph_text)
        dep_class, dep_conf = self.classify_dependency_parsing(paragraph_text)
        ontology_class, ontology_conf = self.classify_ontology(paragraph_text)
        rst_class, rst_conf = self.classify_rst(paragraph_text)
        
        return EnhancedClassificationResult(
            paragraph_id=paragraph_id,
            regex_class=regex_class,
            regex_confidence=round(regex_conf, 3),
            keyword_class=keyword_class,
            keyword_confidence=round(keyword_conf, 3),
            embedding_class=embedding_class,
            embedding_confidence=round(embedding_conf, 3),
            legal_bert_class=legal_bert_class,
            legal_bert_confidence=round(legal_bert_conf, 3),
            ner_class=ner_class,
            ner_confidence=round(ner_conf, 3),
            dep_parsing_class=dep_class,
            dep_parsing_confidence=round(dep_conf, 3),
            ontology_class=ontology_class,
            ontology_confidence=round(ontology_conf, 3),
            rst_class=rst_class,
            rst_confidence=round(rst_conf, 3)
        )
    
    def process_json(self, json_path: str) -> List[Dict]:
        """
        FIXED: Process the result.json file and classify all paragraphs with correct content mapping.
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        results = []
        
        # Process opening paragraphs
        if 'opening_paragraphs' in data:
            for i, para in enumerate(data['opening_paragraphs']):
                para_id = f"opening_para_{i+1}"
                result = self.classify_paragraph(para['content'], para_id)
                
                # Prepare classifications dict
                classifications = {
                    'regex': {'class': result.regex_class, 'confidence': result.regex_confidence},
                    'keyword_fuzzy': {'class': result.keyword_class, 'confidence': result.keyword_confidence},
                    'embedding': {'class': result.embedding_class, 'confidence': result.embedding_confidence},
                    'legal_bert': {'class': result.legal_bert_class, 'confidence': result.legal_bert_confidence},
                    'ner': {'class': result.ner_class, 'confidence': result.ner_confidence},
                    'dep_parsing': {'class': result.dep_parsing_class, 'confidence': result.dep_parsing_confidence},
                    'ontology': {'class': result.ontology_class, 'confidence': result.ontology_confidence},
                    'rst': {'class': result.rst_class, 'confidence': result.rst_confidence}
                }
                
                # Calculate final classification
                final_classification = self._determine_final_classification(classifications)
                
                # Load content preview length from config
                preview_length = self.config.get('content_preview_length', 100)
                
                results.append({
                    'paragraph_id': para_id,
                    'page': para['page_number'],
                    'lines': f"{para['start_line']}-{para['end_line']}",
                    'content_preview': para['content'][:preview_length] + '...' if len(para['content']) > preview_length else para['content'],
                    'classifications': classifications,
                    'final_classification': final_classification
                })
        
        # FIXED: Process sections with proper decimal subsection handling
        if 'sections' in data:
            for section in data['sections']:
                section_num = section.get('number', 'unnumbered')
                section_type = section.get('type', 'section')
                
                # FIXED: Use the actual section number (including decimals like "3.9")
                section_identifier = section_num
                
                # Build section display string
                section_display = f"{section_num}. {section['title']}" if section_num != 'unnumbered' else section['title']
                
                # Process paragraphs within sections
                if 'paragraphs' in section:
                    for i, para in enumerate(section['paragraphs']):
                        # FIXED: Use consistent paragraph ID format
                        para_id = f"section_{section_identifier}_para_{i+1}"
                        result = self.classify_paragraph(para['content'], para_id)
                        
                        # Prepare classifications dict
                        classifications = {
                            'regex': {'class': result.regex_class, 'confidence': result.regex_confidence},
                            'keyword_fuzzy': {'class': result.keyword_class, 'confidence': result.keyword_confidence},
                            'embedding': {'class': result.embedding_class, 'confidence': result.embedding_confidence},
                            'legal_bert': {'class': result.legal_bert_class, 'confidence': result.legal_bert_confidence},
                            'ner': {'class': result.ner_class, 'confidence': result.ner_confidence},
                            'dep_parsing': {'class': result.dep_parsing_class, 'confidence': result.dep_parsing_confidence},
                            'ontology': {'class': result.ontology_class, 'confidence': result.ontology_confidence},
                            'rst': {'class': result.rst_class, 'confidence': result.rst_confidence}
                        }
                        
                        # Calculate final classification
                        final_classification = self._determine_final_classification(classifications)
                        
                        preview_length = self.config.get('content_preview_length', 100)
                        
                        results.append({
                            'paragraph_id': para_id,
                            'section': section_display,
                            'page': para['page_number'],
                            'lines': f"{para['start_line']}-{para['end_line']}",
                            'content_preview': para['content'][:preview_length] + '...' if len(para['content']) > preview_length else para['content'],
                            'classifications': classifications,
                            'final_classification': final_classification
                        })
                
                # Process subsections if any
                if 'subsections' in section:
                    for subsection in section['subsections']:
                        if 'paragraphs' in subsection:
                            for i, para in enumerate(subsection['paragraphs']):
                                # FIXED: Use consistent subsection paragraph ID format
                                para_id = f"subsection_{section_identifier}_{subsection['number']}_para_{i+1}"
                                result = self.classify_paragraph(para['content'], para_id)
                                
                                # Prepare classifications dict
                                classifications = {
                                    'regex': {'class': result.regex_class, 'confidence': result.regex_confidence},
                                    'keyword_fuzzy': {'class': result.keyword_class, 'confidence': result.keyword_confidence},
                                    'embedding': {'class': result.embedding_class, 'confidence': result.embedding_confidence},
                                    'legal_bert': {'class': result.legal_bert_class, 'confidence': result.legal_bert_confidence},
                                    'ner': {'class': result.ner_class, 'confidence': result.ner_confidence},
                                    'dep_parsing': {'class': result.dep_parsing_class, 'confidence': result.dep_parsing_confidence},
                                    'ontology': {'class': result.ontology_class, 'confidence': result.ontology_confidence},
                                    'rst': {'class': result.rst_class, 'confidence': result.rst_confidence}
                                }
                                
                                # Calculate final classification
                                final_classification = self._determine_final_classification(classifications)
                                
                                preview_length = self.config.get('content_preview_length', 100)
                                
                                results.append({
                                    'paragraph_id': para_id,
                                    'section': section_display,
                                    'subsection': f"({subsection['number']}) {subsection['title']}",
                                    'page': para['page_number'],
                                    'lines': f"{para['start_line']}-{para['end_line']}",
                                    'content_preview': para['content'][:preview_length] + '...' if len(para['content']) > preview_length else para['content'],
                                    'classifications': classifications,
                                    'final_classification': final_classification
                                })
        
        return results


def main():
    """Main function to run the enhanced classifier."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced legal contract paragraph classifier')
    parser.add_argument('--input-json', required=True, help='Path to extracted JSON file')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--config', default='classifier_config.json', help='Path to classifier configuration JSON file')
    parser.add_argument('--summary', action='store_true', help='Print summary statistics')
    parser.add_argument('--method', help='Run only specific method (optional)')
    parser.add_argument('--weights', nargs=8, type=float, 
                       metavar=('REGEX', 'KEYWORD', 'EMBEDDING', 'LEGAL_BERT', 'NER', 'DEP', 'ONTO', 'RST'),
                       help='Method weights for final classification (must sum to 1.0)')
    
    args = parser.parse_args()
    
    # Set custom weights if provided
    method_weights = None
    if args.weights:
        method_weights = {
            'regex': args.weights[0],
            'keyword_fuzzy': args.weights[1],
            'embedding': args.weights[2],
            'legal_bert': args.weights[3],
            'ner': args.weights[4],
            'dep_parsing': args.weights[5],
            'ontology': args.weights[6],
            'rst': args.weights[7]
        }
    
    # Initialize classifier
    print("Initializing enhanced legal contract classifier...")
    classifier = TelecomContractClassifier(config_path=args.config, method_weights=method_weights)
    
    # Print weights being used
    print(f"\nUsing method weights:")
    for method, weight in classifier.method_weights.items():
        print(f"  {method}: {weight:.2f}")
    
    # Process file
    print(f"\nProcessing {args.input_json}...")
    results = classifier.process_json(args.input_json)
    
    # Save results
    output_path = args.output or f"{args.input_json.replace('.json', '')}_classifications.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nClassifications saved to {output_path}")
    
    # Print summary if requested
    if args.summary:
        print("\n" + "="*80)
        print("LEGAL CONTRACT CLASSIFICATION SUMMARY")
        print("="*80)
        
        # Count classifications by method and final
        method_counts = defaultdict(lambda: defaultdict(int))
        final_counts = defaultdict(int)
        agreement_stats = defaultdict(int)
        confidence_scores = defaultdict(list)
        
        for result in results:
            # Count by method
            for method, classification in result['classifications'].items():
                method_counts[method][classification['class']] += 1
                confidence_scores[method].append(classification['confidence'])
            
            # Count final classifications
            final_class = result['final_classification']['class']
            final_counts[final_class] += 1
            agreement_stats[result['final_classification']['agreement_level']] += 1
        
        print(f"\nTotal paragraphs classified: {len(results)}")
        
        print("\n## Final Classification Distribution:")
        for category, count in sorted(final_counts.items()):
            percentage = (count / len(results)) * 100
            print(f"  {category}: {count} ({percentage:.1f}%)")
        
        print("\n## Individual Method Performance:")
        for method in ['regex', 'keyword_fuzzy', 'embedding', 'legal_bert', 'ner', 'dep_parsing', 'ontology', 'rst']:
            if confidence_scores[method]:
                print(f"\n### {method.replace('_', ' ').title()}:")
                avg_conf = sum(confidence_scores[method]) / len(confidence_scores[method])
                print(f"  Average confidence: {avg_conf:.3f}")
                print("  Top categories:")
                method_cats = sorted(method_counts[method].items(), key=lambda x: x[1], reverse=True)[:3]
                for cat, count in method_cats:
                    print(f"    {cat}: {count}")
        
        print(f"\n## Method Agreement:")
        total = len(results)
        for level, count in sorted(agreement_stats.items()):
            print(f"  {level}: {count} ({count/total*100:.1f}%)")
        
        # Find paragraphs with highest confidence
        print("\n## Highest Confidence Classifications:")
        sorted_results = sorted(results, 
                              key=lambda x: x['final_classification']['confidence'], 
                              reverse=True)[:5]
        for r in sorted_results:
            print(f"  {r['paragraph_id']}: {r['final_classification']['class']} "
                  f"(confidence: {r['final_classification']['confidence']})")


if __name__ == "__main__":
    main()