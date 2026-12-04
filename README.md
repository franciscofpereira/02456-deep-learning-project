# 02456 Retrieval Project

Starter code for information retrieval project work in the 02456 Deep Learning course (Fall 2026).

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

All settings are managed with Hydra in `config/`. Pick an experiment with `--config-name` and override any value from the command line.

### Experiment configs

| Config                   | Dataset | Retriever | Encoder                              |
|--------------------------|---------|-----------|--------------------------------------|
| `pre_trained_squad`      | SQuAD   | DPR       | DistilBERT (`distilbert-base-uncased`) — default |
| `pre_trained_fiqa`       | FiQA    | DPR       | DistilBERT                           |
| `squad_experiment`       | SQuAD   | DPR       | Transformer trained from scratch     |
| `fiqa_experiment`        | FiQA    | DPR       | Transformer trained from scratch     |

### How to Run Examples

```bash
# DPR + DistilBERT on SQuAD (default)
python main.py

# From-scratch DPR on FiQA
python main.py --config-name fiqa_experiment

# BM25 baseline on the default dataset
python main.py retriever=bm25

 # TF-IDF baseline on FiQA
python main.py retriever=tf_idf dataset=fiqa

# Override hyperparameters
python main.py top_k=20 epochs=5 batch_size=64

# Run on CPU rather than CUDA (default)
python main.py device=cpu
```

Each run prints the config, followed by recall@k, precision@k, MRR and nDCG@k for the train, validation and test splits.

### Data and checkpoints

- On the first run, the dataset is downloaded from the Hugging Face Hub, processed, and saved to `retrieval_data/<dataset>/`.
- Trained encoder weights and document embeddings are saved to `retrieval_data/<dataset>/dpr/<model.name>/`
- If the encoder weights already exist, training is skipped and the saved weights are loaded. Delete them to retrain.

### Attention map visualisation

`src/data_utils/visualizer.py` plots the top-k attention heads of the query encoder for a given query.
To use it, uncomment one of the `plot_attention(...)` lines in the DPR branch of `main.py`.
Plots are saved to `outputs/dpr/attention_maps/`.

## Structure

```
config/
├── *.yaml          Experiment configs (see config table above).
├── dataset/        fiqa, squad.
├── retriever/      tf_idf, bm25, dpr.
└── model/          From-scratch encoder and pre-trained DistilBERT settings.
main.py             Loads data, trains/loads the retriever, evaluates.
src/
├── data_utils/   Dataset loading, corpus, document and query classes.
├── retrievers/   Retriever base class, TF-IDF, BM25 and DPR.
        |── models/     Transformer encoder and pre-trained encoder code
├── training/     DPR loss and trainer.
└── evaluation/   Recall metric.
```

## Code Contribution

| Student (ID) | Data & Eval. | Method: TF-IDF | Method: BM25 | Method: DPR | Method: Transformer Encoder | Results | Visualization | Total |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Francisco Ferro Pereira (`s252992`) |   | ✓ |   | ✓ |   | ✓ |   | 25% |
| Celinna Arellano (`s252660`)        |   |   | ✓ | ✓ | ✓ |   |   | 25% |
| Mauricio Parás (`s253741`)          | ✓ |   |   |   | ✓ | ✓ |   | 25% |
| Trinity Evans (`s252753`)           |   |   | ✓ | ✓ |   |   | ✓ | 25% |
