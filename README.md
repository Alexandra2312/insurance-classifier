# Insurance Classifier

## Problem Description

This project aims to classify companies into specific insurance categories based on their descriptions and business tags. The taxonomy is pre-defined, and the goal is to use a combination of rule-based and embedding-based approaches to classify companies into one or more relevant categories.

## Approach

The solution uses a hybrid classifier combining:
1. **Rule-based classification** based on keyword matching.
2. **Embedding-based classification** using sentence transformers and cosine similarity.

The classifier assigns one or more insurance labels to each company in the dataset.

## Files

- `data_loader.py`: Contains code to load the company data and insurance taxonomy.
- `classifier.py`: Contains the rule-based and embedding-based classifiers.
- `embedding_generation.py`: Code for generating label embeddings.
- `01_exploration.ipynb`: Jupyter notebook used to load data, apply the classifiers, and output results.
- `classified_companies.csv`: Final classified dataset with the `insurance_label` column.

## Results

The classifier was evaluated manually. The performance was satisfactory, though improvements can be made with a more refined dataset and better labeling techniques.

## How to Run

1. Clone this repository.
2. Install dependencies using `pip install -r requirements.txt`.
3. Run `01_exploration.ipynb` to load data and classify companies.

## Future Work

- Explore advanced models like BERT for even better classification accuracy.
- Optimize for larger datasets by parallelizing processing.
