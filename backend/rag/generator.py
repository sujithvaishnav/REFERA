from groq import Groq
from dotenv import load_dotenv
import os
import logging

load_dotenv()

logger = logging.getLogger(__name__)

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

client = None

def get_groq_client():
    global client
    if client is not None:
        return client
    api_key = get_config_var("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY must be set in your .env file or Streamlit Secrets.")
    client = Groq(api_key=api_key)
    return client

FALLBACK_MODELS = [
    get_config_var("GROQ_MODEL", "qwen/qwen3.8-27b"),
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
_unavailable_models = set()


def create_groq_completion(**kwargs):
    """
    Attempts completion with preferred model and gracefully falls back across available Groq models.
    Caches unavailable (404) models per process to avoid repeated failed round-trips.
    """
    c = get_groq_client()
    last_exception = None
    seen = set()
    models_to_try = [
        m for m in FALLBACK_MODELS
        if m and m not in _unavailable_models and not (m in seen or seen.add(m))
    ]
    if not models_to_try:
        models_to_try = [m for m in FALLBACK_MODELS if m]

    for model_name in models_to_try:
        try:
            kwargs["model"] = model_name
            return c.chat.completions.create(**kwargs)
        except Exception as e:
            err_str = str(e)
            last_exception = e
            if "model_not_found" in err_str or "does not exist" in err_str or "404" in err_str:
                logger.warning(f"Groq model {model_name} not available, trying next fallback...")
                _unavailable_models.add(model_name)
                continue
            raise e

    raise last_exception

def generate_answer(query, retrieved_docs):
    context_parts = []
    sources = []

    docs = retrieved_docs["documents"][0]
    metas = retrieved_docs["metadatas"][0]

    for doc, meta in zip(docs, metas):
        page = meta.get("page", 1)
        source = meta.get("source", "Unknown")

        sources.append({
            "page": page,
            "source": source,
            "snippet": doc[:300]
        })

        context_parts.append(f"Page: {page}\nSource: {source}\n{doc}")

    context = "\n\n".join(context_parts)

    prompt = (
        "You are a technical research assistant.\n\n"
        "Answer ONLY using the provided context.\n\n"
        "IMPORTANT RULES:\n"
        "- Preserve exact technical terminology from the context\n"
        "- Do NOT overly paraphrase\n"
        "- Use exact phrases when possible\n"
        "- Include important concepts explicitly\n"
        "- If multiple sources discuss the topic, combine them carefully\n"
        "- Mention page references clearly\n"
        "- If answer is not found, say so\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Provide a technically accurate answer."
    )

    completion = create_groq_completion(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful PDF assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        stream=True
    )

    return completion, sources

def generate_answer_eval(query, retrieved_docs):
    context = ""

    docs = retrieved_docs["documents"][0]
    metas = retrieved_docs["metadatas"][0]

    for doc, meta in zip(docs, metas):
        context += f"""
        Page: {meta.get('page', 1)}
        Source: {meta.get('source', 'Unknown')}
        {doc}
        """

    prompt = f"""
    Answer ONLY from provided context.

    CONTEXT:
    {context}

    QUESTION:
    {query}
    """

    completion = create_groq_completion(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        stream=False
    )

    answer = completion.choices[0].message.content

    return {
        "answer": answer
    }