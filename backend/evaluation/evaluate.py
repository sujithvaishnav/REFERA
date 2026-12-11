import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

# Ensure backend root is in sys.path
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from evaluation.curriculum_dataset import curriculum_evaluation_data
from evaluation.metrics import keyword_match, retrieval_hit, semantic_similarity
from evaluation.sample_dataset import evaluation_data as sample_evaluation_data
from rag.chunker import chunk_text
from rag.embeddings import generate_embedding
from rag.generator import generate_answer
from rag.parser import extract_text_from_pdf
from rag.reranker import rerank_documents
from rag.retriever import hybrid_retrieve, reciprocal_rank_fusion

DEFAULT_PDF_PATH = os.path.join(backend_dir, "uploads", "3-B.Tech (AI&DS) Curriculum .pdf")


class LocalCurriculumRetriever:
    """
    Mirrors the unoptimized hybrid retrieval pipeline (sequential MiniLM embedding,
    cosine dense search, BM25Okapi sparse search, and RRF) over a local PDF when
    no Supabase user_id/indexed documents are supplied.
    """

    def __init__(self, pdf_path: str):
        t0 = time.perf_counter()
        pages = extract_text_from_pdf(pdf_path)
        self.parse_time_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.chunks = chunk_text(pages)
        self.chunk_time_s = time.perf_counter() - t0

        self.source_name = os.path.basename(pdf_path)

        # Sequential per-chunk embedding matching unoptimized vectordb.store_chunks
        t0 = time.perf_counter()
        embeddings = [generate_embedding(chunk["text"]) for chunk in self.chunks]
        self.embed_corpus_time_s = time.perf_counter() - t0

        emb_matrix = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-9
        self.normed_embeddings = emb_matrix / norms

        t0 = time.perf_counter()
        tokenized_docs = [chunk["text"].split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.bm25_build_time_s = time.perf_counter() - t0

    def retrieve(self, query: str, top_k_dense: int = 8, top_k_bm25: int = 5):
        """Run unoptimized sequential dense + BM25 + RRF retrieval and return timings."""
        t0 = time.perf_counter()
        q_emb = generate_embedding(query)
        embed_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        q_vec = np.array(q_emb, dtype=np.float32)
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)
        sims = self.normed_embeddings @ q_vec
        dense_indices = np.argsort(-sims)[:top_k_dense]
        dense_docs = [self.chunks[i]["text"] for i in dense_indices]
        dense_meta = [{"page": self.chunks[i]["page"], "source": self.source_name} for i in dense_indices]
        dense_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        scores = self.bm25.get_scores(query.split())
        bm25_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k_bm25]
        bm25_docs = [self.chunks[i]["text"] for i in bm25_indices]
        bm25_meta = [{"page": self.chunks[i]["page"], "source": self.source_name} for i in bm25_indices]
        bm25_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(dense_docs, dense_meta, bm25_docs, bm25_meta)
        rrf_s = time.perf_counter() - t0

        retrieved_docs = {
            "documents": [[item["doc"] for item in fused]],
            "metadatas": [[item["meta"] for item in fused]],
        }
        timings = {
            "query_embed_s": embed_s,
            "dense_search_s": dense_s,
            "bm25_search_s": bm25_s,
            "rrf_s": rrf_s,
            "retrieval_s": embed_s + dense_s + bm25_s + rrf_s,
        }
        return retrieved_docs, timings


def _build_enhanced_query(query: str, history_turns: list) -> str:
    """Mirrors the prompt wrapper currently used in backend/app.py and frontend/streamlit_app.py."""
    conversation_context = ""
    for item in history_turns:
        conversation_context += f"\nUser: {item['question']}\nAssistant: {item['answer']}\n"

    return f"""
    Previous Conversation:
    {conversation_context}

    Current Question:
    {query}
    """


def run_evaluation(
    user_id=None,
    selected_docs=None,
    save_csv=True,
    dataset_name=None,
    pdf_path=DEFAULT_PDF_PATH,
    history_turns=0,
    top_k_rerank=5,
    output_path=None,
):
    """
    Measure per-component latencies (retrieval, reranking, TTFT, end-to-end)
    and RAG quality metrics (retrieval hit rate, semantic similarity, keyword match)
    against the unoptimized pipeline.
    """
    use_supabase = bool(user_id)
    if dataset_name is None:
        dataset_name = "sample" if use_supabase else "curriculum"

    dataset = sample_evaluation_data if dataset_name == "sample" else curriculum_evaluation_data

    print("=" * 72)
    print("  REFERA - UNOPTIMIZED PIPELINE COMPONENT LATENCY & QUALITY BENCHMARK")
    print("=" * 72)
    print(f"  Mode          : {'Supabase (live hybrid_retrieve)' if use_supabase else 'Local PDF (unoptimized hybrid)'}")
    print(f"  Dataset       : {dataset_name} ({len(dataset)} queries)")
    print(f"  History turns : {history_turns} ({'app.py enhanced_query' if history_turns > 0 else 'single-turn raw query'})")
    print(f"  Rerank top_k  : {top_k_rerank}")

    local_retriever = None
    if not use_supabase:
        local_retriever = LocalCurriculumRetriever(pdf_path)
        print(
            f"  Ingestion     : parse={local_retriever.parse_time_s:.3f}s | "
            f"chunk={local_retriever.chunk_time_s:.3f}s ({len(local_retriever.chunks)} chunks) | "
            f"seq_embed={local_retriever.embed_corpus_time_s:.3f}s | "
            f"bm25_build={local_retriever.bm25_build_time_s:.4f}s"
        )
    print("=" * 72)

    results = []
    chat_history = []

    for idx, item in enumerate(dataset, 1):
        question = item["question"]
        effective_query = (
            _build_enhanced_query(question, chat_history[-history_turns:])
            if history_turns > 0
            else question
        )
        print(f"\n[{idx}/{len(dataset)}] {question[:60]}...")

        # 1. Retrieval
        if use_supabase:
            t0 = time.perf_counter()
            retrieved_docs = hybrid_retrieve(
                query=effective_query,
                user_id=user_id,
                selected_docs=selected_docs,
            )
            retrieval_s = time.perf_counter() - t0
            ret_timings = {
                "query_embed_s": None,
                "dense_search_s": None,
                "bm25_search_s": None,
                "rrf_s": None,
                "retrieval_s": retrieval_s,
            }
        else:
            retrieved_docs, ret_timings = local_retriever.retrieve(effective_query)

        candidate_count = len(retrieved_docs.get("documents", [[]])[0])

        # 2. Cross-Encoder Reranking
        t0 = time.perf_counter()
        reranked_docs = rerank_documents(
            query=effective_query,
            retrieved_docs=retrieved_docs,
            top_k=top_k_rerank,
        )
        rerank_s = time.perf_counter() - t0

        # 3. Streaming Generation (measure TTFT + full stream latency)
        t_gen_start = time.perf_counter()
        completion, _sources = generate_answer(
            query=effective_query,
            retrieved_docs=reranked_docs,
        )
        ttft_s = None
        chunks_out = []
        for chunk in completion:
            delta = chunk.choices[0].delta.content
            if delta:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t_gen_start
                chunks_out.append(delta)
        gen_total_s = time.perf_counter() - t_gen_start
        if ttft_s is None:
            ttft_s = gen_total_s

        answer = "".join(chunks_out)
        contexts = reranked_docs.get("documents", [[]])[0]

        retrieval_s = ret_timings["retrieval_s"]
        e2e_ttft_s = retrieval_s + rerank_s + ttft_s
        e2e_s = retrieval_s + rerank_s + gen_total_s

        # 4. Quality & Retrieval Metrics
        similarity_score = semantic_similarity(item["ground_truth"], answer)
        keyword_score = keyword_match(answer, item["expected_keywords"])
        retrieval_score = retrieval_hit(contexts, item["expected_keywords"])

        if history_turns > 0:
            chat_history.append({"question": question, "answer": answer})

        row = {
            "question": question[:48],
            "candidates": candidate_count,
            "retrieval_s": round(retrieval_s, 4),
            "rerank_s": round(rerank_s, 4),
            "llm_ttft_s": round(ttft_s, 4),
            "llm_gen_s": round(gen_total_s, 4),
            "e2e_ttft_s": round(e2e_ttft_s, 4),
            "e2e_s": round(e2e_s, 4),
            "retrieval_hit": retrieval_score,
            "semantic_sim": round(similarity_score, 3),
            "keyword_match": round(keyword_score, 3),
        }
        if not use_supabase:
            row["query_embed_s"] = round(ret_timings["query_embed_s"], 4)
            row["dense_s"] = round(ret_timings["dense_search_s"], 4)
            row["bm25_s"] = round(ret_timings["bm25_search_s"], 4)

        results.append(row)
        print(
            f"  ret={retrieval_s:.3f}s | rerank={rerank_s:.3f}s ({candidate_count} cands) | "
            f"ttft={ttft_s:.3f}s | gen={gen_total_s:.3f}s | e2e={e2e_s:.3f}s | "
            f"hit={retrieval_score} sim={similarity_score:.3f} kw={keyword_score:.3f}"
        )

    df = pd.DataFrame(results)

    print("\n" + "=" * 72)
    print("  DETAILED PER-QUERY BENCHMARK RESULTS")
    print("=" * 72)
    print(df.to_string(index=False))

    mean_ret = df["retrieval_s"].mean()
    mean_rerank = df["rerank_s"].mean()
    mean_ttft = df["llm_ttft_s"].mean()
    mean_e2e_ttft = df["e2e_ttft_s"].mean()
    mean_e2e = df["e2e_s"].mean()
    mean_hit = df["retrieval_hit"].mean()
    mean_sim = df["semantic_sim"].mean()
    mean_kw = df["keyword_match"].mean()

    print("\n" + "=" * 72)
    print("  BASELINE SUMMARY (UNOPTIMIZED)")
    print("=" * 72)
    print(f"  Retrieval latency        : {mean_ret:.3f}s ({(mean_ret / mean_e2e * 100):.1f}% of E2E)")
    print(f"  Reranking latency        : {mean_rerank:.3f}s ({(mean_rerank / mean_e2e * 100):.1f}% of E2E)")
    print(f"  TTFT (LLM stream)        : {mean_ttft:.3f}s (E2E TTFT: {mean_e2e_ttft:.3f}s)")
    print(f"  End-to-end latency       : {mean_e2e:.3f}s")
    print(f"  Retrieval Hit Rate       : {mean_hit:.3f}")
    print(f"  Answer quality (Sem Sim) : {mean_sim:.3f}")
    print(f"  Answer quality (Keyword) : {mean_kw:.3f}")
    print("=" * 72)

    if save_csv:
        target_csv = output_path or os.path.join(backend_dir, "evaluation", "baseline_results.csv")
        df.to_csv(target_csv, index=False)
        print(f"\nResults saved to: {target_csv}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark unoptimized ReferA RAG pipeline per component.")
    parser.add_argument("user_id", nargs="?", default=None, help="Optional Supabase user UUID for live DB mode.")
    parser.add_argument("--dataset", choices=["curriculum", "sample"], default=None)
    parser.add_argument("--pdf", default=DEFAULT_PDF_PATH, help="PDF path for local benchmark mode.")
    parser.add_argument("--history-turns", type=int, default=0, help="Number of prior turns to include in enhanced_query.")
    parser.add_argument("--top-k-rerank", type=int, default=5)
    parser.add_argument("--output", default=None, help="Output CSV path.")
    args = parser.parse_args()

    run_evaluation(
        user_id=args.user_id,
        dataset_name=args.dataset,
        pdf_path=args.pdf,
        history_turns=args.history_turns,
        top_k_rerank=args.top_k_rerank,
        output_path=args.output,
    )
