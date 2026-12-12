import argparse
import ctypes
import ctypes.wintypes
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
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
from rag.reranker import rerank_documents, reranker_model
from rag.retriever import DEFAULT_MAX_CANDIDATES, hybrid_retrieve, prepare_query_representations, reciprocal_rank_fusion

DEFAULT_PDF_PATH = os.path.join(backend_dir, "uploads", "3-B.Tech (AI&DS) Curriculum .pdf")


def _get_rss_mb() -> float:
    """Return current process resident memory (RSS / WorkingSet) in MiB using stdlib."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
        fn.restype = ctypes.wintypes.BOOL
        if fn(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024 * 1024)
        return 0.0
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return 0.0


def _measure_rerank_tokens(query: str, docs: list) -> dict:
    """Inspect tokenized lengths of [query, doc] pairs without modifying reranker timing."""
    if not docs:
        return {"rerank_mean_toks": 0.0, "rerank_max_toks": 0, "rerank_padded_toks": 0}
    pairs = [[query, doc] for doc in docs]
    enc = reranker_model.tokenizer(pairs, truncation=False, padding=False)
    lengths = [len(ids) for ids in enc["input_ids"]]
    cap = getattr(reranker_model, "max_seq_length", None) or getattr(reranker_model, "max_length", 512) or 512
    return {
        "rerank_mean_toks": round(float(np.mean(lengths)), 1),
        "rerank_max_toks": int(max(lengths)),
        "rerank_padded_toks": int(min(max(lengths), cap)),
    }


def _extract_groq_usage(chunk, prev_usage: dict) -> dict:
    """Capture server-side Groq timing and token counts from streaming chunks."""
    x_groq = getattr(chunk, "x_groq", None)
    usage = getattr(x_groq, "usage", None) if x_groq is not None else None
    if usage is None:
        usage = getattr(chunk, "usage", None)
    if usage is None:
        return prev_usage
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "groq_queue_s": getattr(usage, "queue_time", None),
        "groq_prompt_s": getattr(usage, "prompt_time", None),
        "groq_completion_s": getattr(usage, "completion_time", None),
    }


def _reranker_runtime_info() -> dict:
    """Report active reranker backend, device, thread count, and max sequence cap."""
    backend = getattr(reranker_model, "backend", "torch")
    max_seq = getattr(reranker_model, "max_seq_length", None) or getattr(reranker_model, "max_length", 512)
    return {
        "backend": str(backend),
        "device": str(getattr(reranker_model, "device", "cpu")),
        "torch_threads": int(torch.get_num_threads()),
        "max_seq_length": int(max_seq) if max_seq else 512,
    }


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

    def retrieve(self, query: str, top_k_dense: int = 8, top_k_bm25: int = 5, max_candidates: int = DEFAULT_MAX_CANDIDATES):
        """Run dense + BM25 + RRF retrieval with candidate cap and return timings."""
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
        if max_candidates is not None and max_candidates > 0:
            fused = fused[:max_candidates]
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


def _summarize_latency(series: pd.Series) -> dict:
    """Compute mean, P50, and P95 over non-null numeric values."""
    clean = series.dropna()
    if clean.empty:
        return {"mean": None, "p50": None, "p95": None}
    arr = clean.to_numpy(dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def run_evaluation(
    user_id=None,
    selected_docs=None,
    save_csv=True,
    dataset_name=None,
    pdf_path=DEFAULT_PDF_PATH,
    history_turns=0,
    top_k_rerank=5,
    output_path=None,
    repeats=1,
    warmup=False,
    cooldown_s=0.0,
    json_output_path=None,
    separate_query=True,
    max_candidates=DEFAULT_MAX_CANDIDATES,
):
    """
    Measure per-component latencies (retrieval, reranking, TTFT, end-to-end),
    Groq server timing/token counts, reranker token lengths, and RAG quality metrics.
    """
    use_supabase = bool(user_id)
    if dataset_name is None:
        dataset_name = "sample" if use_supabase else "curriculum"

    dataset = sample_evaluation_data if dataset_name == "sample" else curriculum_evaluation_data
    rt_info = _reranker_runtime_info()
    rss_start_mb = _get_rss_mb()

    print("=" * 80)
    print("  REFERA - PIPELINE COMPONENT LATENCY & QUALITY BENCHMARK")
    print("=" * 80)
    print(f"  Mode          : {'Supabase (live hybrid_retrieve)' if use_supabase else 'Local PDF (unoptimized hybrid)'}")
    print(f"  Dataset       : {dataset_name} ({len(dataset)} queries x {repeats} repeat(s))")
    print(f"  History turns : {history_turns} ({'separated retrieval/rerank' if (history_turns > 0 and separate_query) else ('app.py legacy enhanced_query' if history_turns > 0 else 'single-turn raw query')})")
    print(f"  Rerank config : backend={rt_info['backend']} device={rt_info['device']} "
          f"threads={rt_info['torch_threads']} max_seq={rt_info['max_seq_length']} top_k={top_k_rerank}")
    print(f"  Warmup / Cool : warmup={warmup} | cooldown={cooldown_s:.1f}s | RSS_start={rss_start_mb:.1f} MiB")

    local_retriever = None
    if not use_supabase:
        local_retriever = LocalCurriculumRetriever(pdf_path)
        print(
            f"  Ingestion     : parse={local_retriever.parse_time_s:.3f}s | "
            f"chunk={local_retriever.chunk_time_s:.3f}s ({len(local_retriever.chunks)} chunks) | "
            f"seq_embed={local_retriever.embed_corpus_time_s:.3f}s | "
            f"bm25_build={local_retriever.bm25_build_time_s:.4f}s"
        )

    if warmup and dataset:
        t_warm = time.perf_counter()
        w_query = dataset[0]["question"]
        if use_supabase:
            w_docs = hybrid_retrieve(query=w_query, user_id=user_id, selected_docs=selected_docs, max_candidates=max_candidates)
        else:
            w_docs, _ = local_retriever.retrieve(w_query, max_candidates=max_candidates)
        w_reranked = rerank_documents(query=w_query, retrieved_docs=w_docs, top_k=top_k_rerank)
        w_stream, _ = generate_answer(query=w_query, retrieved_docs=w_reranked)
        for _ in w_stream:
            pass
        print(f"  Warmup pass   : {time.perf_counter() - t_warm:.3f}s (excluded from timed runs)")

    rss_ready_mb = _get_rss_mb()
    print(f"  RSS ready     : {rss_ready_mb:.1f} MiB")
    print("=" * 80)

    results = []

    for rep in range(1, repeats + 1):
        chat_history = []
        if repeats > 1:
            print(f"\n--- Repeat {rep}/{repeats} ---")

        for idx, item in enumerate(dataset, 1):
            question = item["question"]
            if history_turns > 0 and separate_query:
                q_reps = prepare_query_representations(question, chat_history, max_turns=history_turns)
                retrieval_q = q_reps["retrieval_query"]
                reranker_q = q_reps["reranker_query"]
                answer_q = q_reps["answer_query"]
            elif history_turns > 0:
                enhanced_q = _build_enhanced_query(question, chat_history[-history_turns:])
                retrieval_q = enhanced_q
                reranker_q = enhanced_q
                answer_q = enhanced_q
            else:
                retrieval_q = question
                reranker_q = question
                answer_q = question
            print(f"\n[R{rep} {idx}/{len(dataset)}] {question[:60]}...")

            # 1. Retrieval
            if use_supabase:
                t0 = time.perf_counter()
                retrieved_docs = hybrid_retrieve(
                    query=retrieval_q,
                    user_id=user_id,
                    selected_docs=selected_docs,
                    max_candidates=max_candidates,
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
                retrieved_docs, ret_timings = local_retriever.retrieve(retrieval_q, max_candidates=max_candidates)

            cand_docs = retrieved_docs.get("documents", [[]])[0]
            candidate_count = len(cand_docs)
            tok_stats = _measure_rerank_tokens(reranker_q, cand_docs)

            # 2. Cross-Encoder Reranking
            t0 = time.perf_counter()
            reranked_docs = rerank_documents(
                query=reranker_q,
                retrieved_docs=retrieved_docs,
                top_k=top_k_rerank,
            )
            rerank_s = time.perf_counter() - t0

            # 3. Streaming Generation (measure TTFT + full stream latency + Groq usage)
            rate_limited = 0
            for attempt in range(4):
                t_gen_start = time.perf_counter()
                try:
                    completion, _sources = generate_answer(
                        query=answer_q,
                        retrieved_docs=reranked_docs,
                    )
                    ttft_s = None
                    chunks_out = []
                    groq_usage = {
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "groq_queue_s": None,
                        "groq_prompt_s": None,
                        "groq_completion_s": None,
                    }
                    for chunk in completion:
                        groq_usage = _extract_groq_usage(chunk, groq_usage)
                        delta = chunk.choices[0].delta.content
                        if delta:
                            if ttft_s is None:
                                ttft_s = time.perf_counter() - t_gen_start
                            chunks_out.append(delta)
                    gen_total_s = time.perf_counter() - t_gen_start
                    if ttft_s is None:
                        ttft_s = gen_total_s
                    break
                except Exception as exc:
                    if "rate_limit" in str(exc).lower() or "429" in str(exc):
                        rate_limited = 1
                        if attempt < 3:
                            time.sleep(15.0)
                            continue
                    raise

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
                "repeat": rep,
                "question": question[:48],
                "candidates": candidate_count,
                "rerank_mean_toks": tok_stats["rerank_mean_toks"],
                "rerank_padded_toks": tok_stats["rerank_padded_toks"],
                "retrieval_s": round(retrieval_s, 4),
                "rerank_s": round(rerank_s, 4),
                "llm_ttft_s": round(ttft_s, 4),
                "llm_gen_s": round(gen_total_s, 4),
                "e2e_ttft_s": round(e2e_ttft_s, 4),
                "e2e_s": round(e2e_s, 4),
                "groq_queue_s": round(groq_usage["groq_queue_s"], 4) if groq_usage["groq_queue_s"] is not None else None,
                "groq_prompt_s": round(groq_usage["groq_prompt_s"], 4) if groq_usage["groq_prompt_s"] is not None else None,
                "groq_completion_s": round(groq_usage["groq_completion_s"], 4) if groq_usage["groq_completion_s"] is not None else None,
                "prompt_tokens": groq_usage["prompt_tokens"],
                "completion_tokens": groq_usage["completion_tokens"],
                "rate_limited": rate_limited,
                "retrieval_hit": retrieval_score,
                "semantic_sim": round(similarity_score, 3),
                "keyword_match": round(keyword_score, 3),
            }
            if not use_supabase:
                row["query_embed_s"] = round(ret_timings["query_embed_s"], 4)
                row["dense_s"] = round(ret_timings["dense_search_s"], 4)
                row["bm25_s"] = round(ret_timings["bm25_search_s"], 4)

            results.append(row)
            q_str = f"{groq_usage['groq_queue_s']:.3f}s" if groq_usage["groq_queue_s"] is not None else "n/a"
            print(
                f"  ret={retrieval_s:.3f}s | rerank={rerank_s:.3f}s (cands={candidate_count}, pad_toks={tok_stats['rerank_padded_toks']}) | "
                f"ttft={ttft_s:.3f}s (q={q_str}) | e2e={e2e_s:.3f}s | "
                f"hit={retrieval_score} sim={similarity_score:.3f} kw={keyword_score:.3f}"
            )

            if cooldown_s > 0:
                time.sleep(cooldown_s)

    df = pd.DataFrame(results)
    rss_end_mb = _get_rss_mb()

    print("\n" + "=" * 80)
    print("  DETAILED PER-QUERY BENCHMARK RESULTS")
    print("=" * 80)
    display_cols = [
        "repeat", "question", "candidates", "rerank_padded_toks",
        "retrieval_s", "rerank_s", "llm_ttft_s", "e2e_ttft_s", "e2e_s",
        "groq_queue_s", "prompt_tokens", "retrieval_hit", "semantic_sim", "keyword_match"
    ]
    print(df[display_cols].to_string(index=False))

    stats = {
        "retrieval": _summarize_latency(df["retrieval_s"]),
        "rerank": _summarize_latency(df["rerank_s"]),
        "llm_ttft": _summarize_latency(df["llm_ttft_s"]),
        "e2e_ttft": _summarize_latency(df["e2e_ttft_s"]),
        "e2e_total": _summarize_latency(df["e2e_s"]),
        "groq_queue": _summarize_latency(df["groq_queue_s"]),
        "groq_prompt": _summarize_latency(df["groq_prompt_s"]),
        "groq_completion": _summarize_latency(df["groq_completion_s"]),
    }

    mean_hit = float(df["retrieval_hit"].mean())
    mean_sim = float(df["semantic_sim"].mean())
    mean_kw = float(df["keyword_match"].mean())
    mean_cands = float(df["candidates"].mean())
    mean_toks = float(df["rerank_mean_toks"].mean())
    mean_padded = float(df["rerank_padded_toks"].mean())

    print("\n" + "=" * 80)
    print("  BENCHMARK SUMMARY (MEAN / P50 / P95)")
    print("=" * 80)
    for label, key in [
        ("Retrieval latency", "retrieval"),
        ("Reranking latency", "rerank"),
        ("LLM TTFT", "llm_ttft"),
        ("End-to-end TTFT", "e2e_ttft"),
        ("End-to-end Total", "e2e_total"),
        ("Groq queue_time", "groq_queue"),
        ("Groq prompt_time", "groq_prompt"),
    ]:
        s = stats[key]
        if s["mean"] is not None:
            print(f"  {label:<22} : mean={s['mean']:.3f}s | P50={s['p50']:.3f}s | P95={s['p95']:.3f}s")
    print("-" * 80)
    print(f"  Retrieval Hit Rate     : {mean_hit:.3f}")
    print(f"  Semantic Similarity    : {mean_sim:.3f}")
    print(f"  Keyword Score          : {mean_kw:.3f}")
    print(f"  Rerank candidates/toks : cands={mean_cands:.1f} | mean_toks={mean_toks:.1f} | padded_toks={mean_padded:.1f}")
    print(f"  Runtime / Memory       : {rt_info['backend']} | threads={rt_info['torch_threads']} | "
          f"max_seq={rt_info['max_seq_length']} | RSS={rss_end_mb:.1f} MiB")
    print("=" * 80)

    if save_csv:
        target_csv = output_path or os.path.join(backend_dir, "evaluation", "baseline_results.csv")
        df.to_csv(target_csv, index=False)
        print(f"\nCSV saved to: {target_csv}")

        target_json = json_output_path or os.path.splitext(target_csv)[0] + "_summary.json"
        summary_payload = {
            "mode": "supabase" if use_supabase else "local",
            "dataset": dataset_name,
            "history_turns": history_turns,
            "repeats": repeats,
            "warmup": warmup,
            "cooldown_s": cooldown_s,
            "runtime": rt_info,
            "rss_start_mb": round(rss_start_mb, 1),
            "rss_ready_mb": round(rss_ready_mb, 1),
            "rss_end_mb": round(rss_end_mb, 1),
            "ingestion": (
                {
                    "parse_s": round(local_retriever.parse_time_s, 4),
                    "chunk_s": round(local_retriever.chunk_time_s, 4),
                    "seq_embed_s": round(local_retriever.embed_corpus_time_s, 4),
                    "bm25_build_s": round(local_retriever.bm25_build_time_s, 4),
                    "chunks": len(local_retriever.chunks),
                }
                if local_retriever is not None
                else None
            ),
            "latency_stats": stats,
            "quality": {
                "retrieval_hit_rate": round(mean_hit, 4),
                "semantic_similarity": round(mean_sim, 4),
                "keyword_score": round(mean_kw, 4),
            },
            "reranker_inputs": {
                "mean_candidates": round(mean_cands, 2),
                "mean_tokens": round(mean_toks, 1),
                "mean_padded_tokens": round(mean_padded, 1),
            },
        }
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)
        print(f"Summary saved to: {target_json}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ReferA RAG pipeline per component.")
    parser.add_argument("user_id", nargs="?", default=None, help="Optional Supabase user UUID for live DB mode.")
    parser.add_argument("--dataset", choices=["curriculum", "sample"], default=None)
    parser.add_argument("--pdf", default=DEFAULT_PDF_PATH, help="PDF path for local benchmark mode.")
    parser.add_argument("--history-turns", type=int, default=0, help="Number of prior turns to include in enhanced_query.")
    parser.add_argument("--top-k-rerank", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES, help="Max fused candidates sent to reranker (0 = uncapped).")
    parser.add_argument("--repeats", type=int, default=1, help="Number of full dataset repetitions.")
    parser.add_argument("--warmup", action="store_true", help="Run 1 untimed warmup query before timing.")
    parser.add_argument("--cooldown", type=float, default=0.0, help="Optional sleep seconds between queries.")
    parser.add_argument("--legacy-query", action="store_true", help="Pass full enhanced_query to retrieval/rerank (unoptimized).")
    parser.add_argument("--output", default=None, help="Output CSV path.")
    parser.add_argument("--json-output", default=None, help="Optional summary JSON path.")
    args = parser.parse_args()

    run_evaluation(
        user_id=args.user_id,
        dataset_name=args.dataset,
        pdf_path=args.pdf,
        history_turns=args.history_turns,
        top_k_rerank=args.top_k_rerank,
        repeats=args.repeats,
        warmup=args.warmup,
        cooldown_s=args.cooldown,
        output_path=args.output,
        json_output_path=args.json_output,
        separate_query=not args.legacy_query,
        max_candidates=(None if args.max_candidates <= 0 else args.max_candidates),
    )
