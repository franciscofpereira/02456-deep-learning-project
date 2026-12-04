from src.data_utils.document import Document
import hydra
from src.data_utils.corpus import Corpus
from src.retrievers import tf_idf
from src.retrievers import dpr
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.training.trainer import Trainer
from src.data_utils.visualizer import plot_attention
import numpy as np
from omegaconf import OmegaConf
import torch
import os

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*nested tensors is in prototype stage.*",
    category=UserWarning,
)


@hydra.main(config_path="config", config_name="pre_trained_squad.yaml", version_base=None)
def main(cfg):

    print(f"Config: \n {OmegaConf.to_yaml(cfg)}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device(cfg.device)
    
    # Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")

    documents = corpus.all_documents

    def make_queries(split):
        return [
            Query(q, id=qid, relevant_document_ids=corpus.relevant_ids[qid])
            for q, qid in zip(split["question"], split["query_id"])
        ]

    train_queries = make_queries(corpus.train)
    val_queries = make_queries(corpus.val)
    test_queries = make_queries(corpus.test)

    lengths = [
        len((" ".join(doc["text"]) if isinstance(doc["text"], list) else doc["text"]).split()) for doc in documents
    ]

    print(f"Number of documents in dataset: {len(corpus.all_documents)}")
   
    ### Initialize TF-IDF class

    print(f"Retriever method: {cfg.retriever.method}")

    if cfg.retriever.method == "tf_idf":
        tf_idf = TFIDF(documents=corpus.all_documents)

        ### Retrieve top-k relevant queries
        tfidf_train_relevancies = retrieveQueryAndGetRelevancies(tf_idf, train_queries, k=cfg.top_k)
        tfidf_val_relevancies = retrieveQueryAndGetRelevancies(tf_idf, val_queries, k=cfg.top_k)
        tfidf_test_relevancies = retrieveQueryAndGetRelevancies(tf_idf, test_queries, k=cfg.top_k)

        ### Evaluate
        train_scores = Evaluate(tfidf_train_relevancies, train_queries)
        val_scores = Evaluate(tfidf_val_relevancies, val_queries)
        test_scores = Evaluate(tfidf_test_relevancies, test_queries)

        print(f"TF-IDF Train results: {train_scores}")
        print(f"TF-IDF Val results: {val_scores}")
        print(f"TF-IDF Test results: {test_scores}")

    # Initialize BM25 class

    elif cfg.retriever.method == "bm25":
        bm25 = BM25(documents=corpus.all_documents)

        ### Retrieve top-k relevant queries
        bm25_train_relevancies = retrieveQueryAndGetRelevancies(bm25, train_queries, k=cfg.top_k)
        bm25_val_relevancies = retrieveQueryAndGetRelevancies(bm25, val_queries, k=cfg.top_k)
        bm25_test_relevancies = retrieveQueryAndGetRelevancies(bm25, test_queries, k=cfg.top_k)

        ### Evaluate
        train_scores = Evaluate(bm25_train_relevancies, train_queries)
        val_scores = Evaluate(bm25_val_relevancies, val_queries)
        test_scores = Evaluate(bm25_test_relevancies, test_queries)

        print(f"BM25 Train results: {train_scores}")
        print(f"BM25 Val results: {val_scores}")
        print(f"BM25 Test results: {test_scores}")

        first_query = train_queries[0]
        print(f"First query: {first_query.text}")

    # Initialize DPR class

    elif cfg.retriever.method == "dpr":
        dpr = DPR(cfg, documents=documents, index_path=None)

        # Skip training automatically if weights are already saved on disk
        if not (
            os.path.exists(cfg.model.query_encoder_weights_path)
            and os.path.exists(cfg.model.document_encoder_weights_path)
        ):
            if cfg.mine_hard_negatives:
                print("Mining BM25 hard negatives for training queries...")
                bm25_retriever = BM25(documents=corpus.all_documents, index_path=None)
                hard_negatives_texts = bm25_retriever.mine_hard_negatives(
                    train_queries, top_k=30, skip_top=cfg.hard_negative_skip_top
                )
            else:
                hard_negatives_texts = None

            trainer = Trainer(device, temperature=cfg.temperature)

            trainer.train(
                query_encoder=dpr.query_encoder,
                document_encoder=dpr.document_encoder,
                corpus=corpus,
                hard_negatives=hard_negatives_texts,
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
                learning_rate=cfg.learning_rate,
                max_seq_length=cfg.max_seq_length,
                query_encoder_weights_path=cfg.model.query_encoder_weights_path,
                document_encoder_weights_path=cfg.model.document_encoder_weights_path,
                tokenizer=dpr.tokenizer,
            )

        document_embeddings = dpr.BuildDocumentEmbeddings(
            batch_size=cfg.batch_size, save_path=cfg.document_embeddings_path
        )

        # Attention mapping (optional, uncomment to perform, pick only one at a time)

        #First one is for fiqa with from scratch
        #pairs = plot_attention(dpr.query_encoder, dpr.tokenizer, "how do i pay less tax on my savings account", device, k=10) 
        
        #Second one is for squad with from scratch
        # pairs = plot_attention(dpr.query_encoder, dpr.tokenizer, "in what country is normandy located", device, k=10, save_path=f"outputs/dpr/attention_maps/{cfg.dataset.name}_{cfg.model.name}")
        
        # print(f"Top attention heads: {pairs}")

        dpr_train_relevancies = retrieveQueryAndGetRelevancies(dpr, train_queries, k=cfg.top_k)
        dpr_val_relevancies = retrieveQueryAndGetRelevancies(dpr, val_queries, k=cfg.top_k)
        dpr_test_relevancies = retrieveQueryAndGetRelevancies(dpr, test_queries, k=cfg.top_k)

        train_scores = Evaluate(dpr_train_relevancies, train_queries)
        val_scores = Evaluate(dpr_val_relevancies, val_queries)
        test_scores = Evaluate(dpr_test_relevancies, test_queries)

        print(f"DPR Train results: {train_scores}")
        print(f"DPR Val results: {val_scores}")
        print(f"DPR Test results: {test_scores}")

if __name__ == "__main__":
    main()
