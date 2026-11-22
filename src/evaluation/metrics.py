from collections import defaultdict
import math
from src.data_utils.query import Query

# This is Chico's imp of the evaluation metrics. I took it and modified it so that it could work with different k values (1, 5, 10). 
# recall divides by the number of relevant documents for that query instead of the min(k, n_relevant) 
# Precision now divides by k  
'''
def calculateRecall(relevancies: list[bool], query: Query) -> float:
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]) -> float:
    if not relevancies:
        return 0.0
    return sum(relevancies) / len(relevancies)

def calculateMRR(relevancies: list[bool]) -> float:
    for rank, is_rel in enumerate(relevancies, start=1):
        if is_rel:
            return 1.0 / rank
    return 0.0

def calculateNDCG(relevancies: list[bool], query: Query) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, is_rel in enumerate(relevancies, start=1)
        if is_rel
    )
    ideal_hits = min(len(relevancies), query.getNumberOfRelevantDocuments())
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]) -> dict[str, float]:
    assert len(relevancies) == len(queries), (
        "The number of relevant passages must match the number of queries"
    )
    n_queries = len(queries)
    total_recall = 0.0
    total_precision = 0.0
    total_mrr = 0.0
    total_ndcg = 0.0

    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_mrr += calculateMRR(relevancies[i])
        total_ndcg += calculateNDCG(relevancies[i], queries[i])

    return {
        "recall": total_recall / n_queries,
        "precision": total_precision / n_queries,
        "mrr": total_mrr / n_queries,
        "ndcg": total_ndcg / n_queries,
    }
'''

def precision_at_k(relevancies: list[bool], k: int)-> float:
    return sum(relevancies[:k]) / k

def recall_at_k(relevancies: list[bool], n_relevant: int, k: int) -> float:
    if n_relevant == 0:
        return 0.0
    return sum(relevancies[:k]) / n_relevant

def reciprocal_rank_at_k(relevancies: list[bool], k: int) -> float:
    for rank, is_rel in enumerate(relevancies[:k], start=1):
        if is_rel:
            return 1.0 / rank
    return 0.0

def ndcg_at_k(relevancies: list[bool], n_relevant: int, k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, is_rel in enumerate(relevancies[:k], start=1)
        if is_rel
    )
    ideal_hits = min(n_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def Evaluate(relevancies: list[list[bool]], queries: list[Query], ks=(1, 5, 10)) -> dict[str, float]:
    assert len(relevancies) == len(queries), (
        "The number of relevant passages must match the number of queries"
    )
    n_queries = len(queries)
    totals = defaultdict(float)

    for i in range(n_queries):
        n_relevant = queries[i].getNumberOfRelevantDocuments()
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(relevancies[i], n_relevant, k)
            totals[f"precision@{k}"] += precision_at_k(relevancies[i], k)
            totals[f"mrr@{k}"] += reciprocal_rank_at_k(relevancies[i], k)
            totals[f"ndcg@{k}"] += ndcg_at_k(relevancies[i], n_relevant, k)

    return {key: total / n_queries for key, total in totals.items()}