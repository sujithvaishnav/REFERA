import os
import torch
from sentence_transformers import CrossEncoder

RERANKER_THREADS = int(os.getenv("RERANKER_THREADS", min(8, os.cpu_count() or 4)))
RERANKER_MAX_SEQ_LENGTH = int(os.getenv("RERANKER_MAX_SEQ_LENGTH", 256))
RERANKER_BATCH_SIZE = int(os.getenv("RERANKER_BATCH_SIZE", 8))
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "torch")

if RERANKER_THREADS > 0:
    torch.set_num_threads(RERANKER_THREADS)

try:
    reranker_model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        backend=RERANKER_BACKEND,
    )
except Exception:
    reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

reranker_model.max_seq_length = RERANKER_MAX_SEQ_LENGTH

def rerank_documents(
    query,
    retrieved_docs,
    top_k=3
):

    docs = retrieved_docs["documents"][0]
    metas = retrieved_docs["metadatas"][0]

    if not docs:
        return {
            "documents": [[]],
            "metadatas": [[]]
        }

    pairs = [[query, doc] for doc in docs]

    scores = reranker_model.predict(
        pairs,
        batch_size=RERANKER_BATCH_SIZE,
        show_progress_bar=False,
    )

    scored_results = []

    for score, doc, meta in zip(
        scores,
        docs,
        metas
    ):

        scored_results.append({
            "score": float(score),
            "document": doc,
            "metadata": meta
        })

    scored_results = sorted(
        scored_results,
        key=lambda x: x["score"],
        reverse=True
    )

    top_results = scored_results[:top_k]

    reranked_docs = {
        "documents": [[
            item["document"]
            for item in top_results
        ]],

        "metadatas": [[
            item["metadata"]
            for item in top_results
        ]]
    }

    return reranked_docs
