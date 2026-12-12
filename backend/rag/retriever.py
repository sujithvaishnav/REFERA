from concurrent.futures import ThreadPoolExecutor
from supabase import create_client, Client
from dotenv import load_dotenv
import hashlib
import os
import re
import threading
from rank_bm25 import BM25Okapi

load_dotenv()

_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|theirs|this|that|these|those|above|same|former|latter)\b",
    re.IGNORECASE,
)


def prepare_query_representations(raw_query: str, recent_history: list = None, max_turns: int = 5) -> dict:
    """
    Separate concise retrieval/reranker query from multi-turn answer context.
    Avoids bloating embeddings and cross-encoder inputs with full assistant responses,
    while preserving context for short or pronoun-based follow-up questions.
    """
    clean_query = (raw_query or "").strip()
    history = (recent_history or [])[-max_turns:]

    retrieval_query = clean_query
    if history:
        last_question = (history[-1].get("question") or "").strip()
        is_short_followup = len(clean_query.split()) <= 4
        if last_question and (_FOLLOWUP_PATTERN.search(clean_query) or is_short_followup):
            retrieval_query = f"{last_question} {clean_query}"

    if history:
        conversation_context = "".join(
            f"\nUser: {item.get('question', '')}\nAssistant: {item.get('answer', '')}\n"
            for item in history
        )
        answer_query = (
            f"Previous Conversation:\n{conversation_context}\nCurrent Question:\n{clean_query}"
        )
    else:
        answer_query = clean_query

    return {
        "raw_query": clean_query,
        "retrieval_query": retrieval_query,
        "reranker_query": retrieval_query,
        "answer_query": answer_query,
    }

def get_config_var(key: str, default: str = None) -> str:
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default

SUPABASE_URL = get_config_var("SUPABASE_URL")
SUPABASE_KEY = get_config_var("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY) if (SUPABASE_URL and SUPABASE_KEY) else None

def get_supabase_client(client: Client = None) -> Client:
    global supabase
    if client:
        return client
    if supabase:
        return supabase
    url = get_config_var("SUPABASE_URL")
    key = get_config_var("SUPABASE_KEY")
    if url and key:
        supabase = create_client(url, key)
        return supabase
    raise ValueError("SUPABASE_URL and SUPABASE_KEY must be configured in your .env file or Streamlit Secrets.")

bm25_index = None
bm25_documents = []
bm25_metadatas = []
_bm25_cache = {}
_bm25_lock = threading.Lock()
_HYBRID_EXECUTOR = ThreadPoolExecutor(max_workers=4)
DEFAULT_MAX_CANDIDATES = int(os.getenv("HYBRID_MAX_CANDIDATES", 8))


def build_bm25_index(user_id=None, client: Client = None):
    """
    Fetches all chunks uploaded by the user to build/rebuild the BM25 index in memory.
    Stores per-user index entries so multi-tenant requests do not overwrite each other.
    """
    c = get_supabase_client(client)
    global bm25_index
    global bm25_documents
    global bm25_metadatas

    if not user_id:
        with _bm25_lock:
            bm25_index = None
            bm25_documents = []
            bm25_metadatas = []
        return

    # Fetch all chunks from Supabase for this user
    try:
        response = c.table("document_chunks") \
            .select("content", "metadata") \
            .eq("user_id", user_id) \
            .execute()
        data = response.data or []
    except Exception:
        data = []

    if not data:
        with _bm25_lock:
            _bm25_cache.pop(user_id, None)
            bm25_index = None
            bm25_documents = []
            bm25_metadatas = []
        return

    docs = [item["content"] for item in data if item.get("content")]
    metas = [item.get("metadata", {}) for item in data if item.get("content")]
    tokenized_docs = [doc.split() for doc in docs]

    if len(tokenized_docs) == 0:
        with _bm25_lock:
            _bm25_cache.pop(user_id, None)
            bm25_index = None
            bm25_documents = []
            bm25_metadatas = []
        return

    index = BM25Okapi(tokenized_docs)
    with _bm25_lock:
        _bm25_cache[user_id] = {
            "index": index,
            "documents": docs,
            "metadatas": metas,
        }
        bm25_index = index
        bm25_documents = docs
        bm25_metadatas = metas

def retrieve(query, user_id=None, top_k=5, selected_docs=None, client: Client = None):
    """
    Queries Supabase using pgvector cosine similarity search.
    """
    c = get_supabase_client(client)
    if not user_id:
        return {"documents": [[]], "metadatas": [[]]}

    from rag.embeddings import generate_embedding
    query_embedding = generate_embedding(query)

    # Call the pgvector similarity search RPC function in Supabase
    params = {
        "query_embedding": query_embedding,
        "match_threshold": -1.0,  # Rank all and sort by distance
        "match_count": top_k,
        "filter_user_id": user_id
    }

    if selected_docs:
        params["filter_filenames"] = selected_docs

    try:
        response = c.rpc("match_document_chunks", params).execute()
        data = response.data or []
    except Exception:
        data = []

    documents = []
    metadatas = []

    for row in data:
        documents.append(row.get("content", ""))
        metadatas.append(row.get("metadata", {}))

    return {
        "documents": [documents],
        "metadatas": [metadatas]
    }

def bm25_search(
    query,
    top_k=5,
    selected_docs=None,
    user_id=None,
):
    with _bm25_lock:
        entry = _bm25_cache.get(user_id) if user_id else None
        if entry is not None:
            idx_obj = entry["index"]
            docs_list = entry["documents"]
            metas_list = entry["metadatas"]
        else:
            idx_obj = bm25_index
            docs_list = bm25_documents
            metas_list = bm25_metadatas

    if idx_obj is None or not docs_list:
        return {
            "documents": [[]],
            "metadatas": [[]]
        }

    tokenized_query = query.split()
    if not tokenized_query:
        return {
            "documents": [[]],
            "metadatas": [[]]
        }

    scores = idx_obj.get_scores(
        tokenized_query
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    retrieved_docs = []
    retrieved_meta = []

    for idx in ranked_indices:
        metadata = metas_list[idx] if idx < len(metas_list) else {}

        source = metadata.get("source", "")
        if selected_docs is not None and source not in selected_docs:
            continue

        retrieved_docs.append(
            docs_list[idx]
        )

        retrieved_meta.append(
            metadata
        )

        if len(retrieved_docs) >= top_k:
            break

    return {
        "documents": [retrieved_docs],
        "metadatas": [retrieved_meta]
    }

def _rrf_dedup_key(doc: str, meta: dict) -> tuple:
    """Collision-free chunk deduplication key using full content SHA-256."""
    digest = hashlib.sha256((doc or "").encode("utf-8")).hexdigest()
    return (
        digest,
        meta.get("page", 1),
        meta.get("source", "unknown"),
    )


def reciprocal_rank_fusion(
    dense_docs,
    dense_meta,
    bm25_docs,
    bm25_meta,
    k=60
):
    """
    Combines dense vector search results and sparse BM25 search results
    using Reciprocal Rank Fusion (RRF).
    """
    scores = {}

    for docs_batch, metas_batch in ((dense_docs, dense_meta), (bm25_docs, bm25_meta)):
        for rank, (doc, meta) in enumerate(zip(docs_batch, metas_batch), start=1):
            key = _rrf_dedup_key(doc, meta)
            if key not in scores:
                scores[key] = {
                    "score": 0.0,
                    "doc": doc,
                    "meta": meta
                }
            scores[key]["score"] += 1.0 / (k + rank)

    ranked = sorted(
        scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return ranked

def hybrid_retrieve(
    query,
    user_id=None,
    top_k_dense=8,
    top_k_bm25=5,
    selected_docs=None,
    client: Client = None,
    max_candidates=DEFAULT_MAX_CANDIDATES,
):
    """
    Executes hybrid retrieval concurrently by combining dense semantic search (pgvector)
    and user-scoped lexical search (BM25) via Reciprocal Rank Fusion (RRF).
    """
    c = get_supabase_client(client)

    def _run_bm25():
        if not user_id:
            return {"documents": [[]], "metadatas": [[]]}
        with _bm25_lock:
            has_user_index = user_id in _bm25_cache
        if not has_user_index:
            build_bm25_index(user_id, client=c)
        return bm25_search(
            query,
            top_k=top_k_bm25,
            selected_docs=selected_docs,
            user_id=user_id,
        )

    dense_future = _HYBRID_EXECUTOR.submit(
        retrieve,
        query,
        user_id=user_id,
        top_k=top_k_dense,
        selected_docs=selected_docs,
        client=c,
    )
    bm25_future = _HYBRID_EXECUTOR.submit(_run_bm25)

    dense_results = dense_future.result()
    try:
        bm25_results = bm25_future.result()
    except Exception:
        bm25_results = {"documents": [[]], "metadatas": [[]]}

    dense_doc_list = dense_results.get("documents", [[]])[0]
    dense_meta_list = dense_results.get("metadatas", [[]])[0]
    bm25_doc_list = bm25_results.get("documents", [[]])[0]
    bm25_meta_list = bm25_results.get("metadatas", [[]])[0]

    if not dense_doc_list and not bm25_doc_list:
        return {"documents": [[]], "metadatas": [[]]}

    fused_results = reciprocal_rank_fusion(
        dense_doc_list,
        dense_meta_list,
        bm25_doc_list,
        bm25_meta_list
    )

    if max_candidates is not None and max_candidates > 0:
        fused_results = fused_results[:max_candidates]

    combined_docs = [item["doc"] for item in fused_results]
    combined_meta = [item["meta"] for item in fused_results]

    return {
        "documents": [combined_docs],
        "metadatas": [combined_meta]
    }
