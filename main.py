from src.classifier import rule_based_classifier, embedding_based_classifier
# Example usage
for desc in company_df['Company Description']:
    labels = rule_based_classifier(desc)
    if labels == ['Other']:
        labels = [embedding_based_classifier(desc, label_embeddings, taxonomy_labels)]
    # store labels into your DataFrame...
