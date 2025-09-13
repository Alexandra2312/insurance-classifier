# src/classifier.py

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load transformer model once
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

def rule_based_classifier(description: str) -> list[str]:
    """
    Rule-based classification using keywords.
    """
    desc = description.lower()
    labels = []
    
    if 'health' in desc:
        labels.append('Health Insurance')
    if 'life' in desc:
        labels.append('Life Insurance')
    if 'auto' in desc or 'car' in desc:
        labels.append('Car Insurance')
    if 'home' in desc or 'property' in desc:
        labels.append('Home Insurance')
    if 'flood' in desc:
        labels.append('Flood Insurance')
    if 'commercial' in desc:
        labels.append('Commercial Insurance')

    return labels if labels else ['Other']


def get_label_embeddings(taxonomy_labels: list[str]) -> np.ndarray:
    """
    Generate embeddings for taxonomy labels.
    """
    return model.encode(taxonomy_labels)


def embedding_based_classifier(description: str, label_embeddings: np.ndarray, taxonomy_labels: list[str], threshold=0.5) -> str:
    """
    Embedding-based classifier using cosine similarity.
    """
    desc_emb = model.encode([description])
    scores = cosine_similarity(desc_emb, label_embeddings)[0]
    best_idx = scores.argmax()
    if scores[best_idx] < threshold:
        return "Other"
    return taxonomy_labels[best_idx]


def hybrid_classifier(description: str, rule_func, embed_func, label_embeddings, taxonomy_labels) -> list[str]:
    """
    Combines rule-based and embedding-based classifiers.
    """
    rule_labels = rule_func(description)
    if 'Other' not in rule_labels:
        return rule_labels
    embedding_label = embed_func(description, label_embeddings, taxonomy_labels)
    if embedding_label not in rule_labels:
        rule_labels.append(embedding_label)
    return rule_labels
