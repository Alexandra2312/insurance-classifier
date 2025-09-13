# Importing necessary libraries
from sentence_transformers import SentenceTransformer
import pandas as pd

# Step 1: Load your data (company descriptions and taxonomy labels)
company_descriptions = [
    "We offer life insurance and financial planning services.",
    "Our company specializes in health insurance and wellness.",
    "We provide auto insurance and roadside assistance.",
    "We offer comprehensive home insurance policies."
]

taxonomy_labels = [
    "Health Insurance",
    "Life Insurance",
    "Car Insurance",
    "Home Insurance"
]

# Step 2: Preprocess the data (convert to lowercase, remove punctuation, etc.)
def preprocess_text(text):
    # Basic text cleaning - remove punctuation, convert to lowercase
    text = text.lower()
    text = ''.join([char if char.isalnum() or char.isspace() else ' ' for char in text])
    return text

# Apply the preprocessing function to both the company descriptions and taxonomy labels
preprocessed_company_descriptions = [preprocess_text(desc) for desc in company_descriptions]
preprocessed_taxonomy_labels = [preprocess_text(label) for label in taxonomy_labels]

# Step 3: Initialize Sentence-BERT model (a smaller version for efficiency)
model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Step 4: Generate embeddings for both company descriptions and taxonomy labels
company_embeddings = model.encode(preprocessed_company_descriptions)
label_embeddings = model.encode(preprocessed_taxonomy_labels)

# Step 5: Print the embeddings (optional, for debugging)
print("Company Embeddings:", company_embeddings)
print("Label Embeddings:", label_embeddings)

# At this point, you have numerical representations (embeddings) for both companies and labels.
