# Company Similarity Search

An NLP pipeline and Streamlit web app for computing and exploring similarity scores across large company description datasets. Supports 55k+ companies with three embedding methods and an interactive UI.

---

## Features

- **Three similarity methods:** TF-IDF, spaCy word embeddings, and Sentence Transformers (MiniLM)
- **Cosine similarity** for pairwise company comparisons
- **Streamlit UI** — select a company, choose a method, and retrieve top-N similar companies with scores and a bar chart
- **Scalable pipeline design** with modular components for batch processing, vector storage, and real-time similarity queries

---

## Project Structure

```
├── app.py                                  # Streamlit web app
├── analysis.ipynb                          # Data preprocessing, feature extraction, similarity analysis
├── diagram.py                              # Pipeline architecture diagram (Mingrammer)
├── scalable_similarity_score_pipeline.png  # Architecture diagram
```

---

## How It Works

1. **Data Preprocessing** — deduplication, description consolidation, text cleaning, tokenization, stop word removal, lemmatization
2. **Feature Extraction** — three methods compared:
   - TF-IDF (avg score: 0.017) — keyword-focused, sparse
   - spaCy word embeddings (avg score: 0.746) — semantic but over-generalizes
   - Sentence Transformers / MiniLM (avg score: 0.251) — best balance of accuracy and context
3. **Similarity Calculation** — cosine similarity against all company vectors, ranked by score
4. **Visualization** — results table + bar chart in Streamlit

---

## Setup

```bash
# Create and activate environment
conda create -n similarity python=3.10
conda activate similarity

# Install dependencies
pip install streamlit pandas numpy scikit-learn sentence-transformers spacy openpyxl
python -m spacy download en_core_web_md

# Run the notebook first to generate pickle files
jupyter notebook analysis.ipynb

# Launch the app
python -m streamlit run app.py
```

---

## Scalability Design

The pipeline is designed for production-scale deployments:

- **Batch Processor** — handles cleaning and transformation at scale
- **Embedding Service** — dedicated server for pretrained embedding generation
- **Vector Database** — fast retrieval of dense vectors
- **Similarity Database + Cache** — stores precomputed scores with cache for frequent queries
- **Streaming Queue (Kafka)** — supports real-time ingestion of new companies

See `scalable_similarity_score_pipeline.png` for the full architecture diagram.

---

## Technologies

Python, Streamlit, scikit-learn, spaCy, Sentence Transformers, Pandas, NumPy, Jupyter
