from dataclasses import dataclass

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