
"""
cascader.py
A minimal cascaded retriever for long texts.

Pipeline:
1) Split document into overlapping passages.
2) Prefilter with TF‑IDF cosine def _prefilter_tfidf(query: str, passages: List[Dict], lowercase: bool, k: int) -> Tuple[List[int], np.ndarray]:
    docs = [query] + [p["text"] for p in passages]
    vec = TfidfVectorizer(lowercase=lowercase, stop_words="english")
    X = vec.fit_transform(docs)
    qvec = X[0]
    dmat = X[1:]
    sims = cosine_similarity(qvec, dmat)[0]
    idx = np.argsort(-sims)[:k]
    return idx.tolist(), simsy.
3) Optional rerank with a HuggingFace cross‑encoder (e.g., "cross-encoder/ms-marco-MiniLM-L6-v2").

Usage:
    from cascader import cascade_select, CascaderConfig
    cfg = CascaderConfig(window_words=120, stride_words=60, prefilter_k=64, final_k=8,
                         cross_encoder_model="cross-encoder/ms-marco-MiniLM-L6-v2", batch_size=16)
    results = cascade_select("what is the warranty period?", open("manual.txt").read(), cfg)
    for r in results:
        print(r["score"], r["text"])

Dependencies:
    pip install scikit-learn torch sentence-transformers transformers

Notes:
    - If sentence-transformers / transformers are missing, the rerank step is skipped.
    - This module avoids external tokenizers; it uses word counts as a proxy for tokens.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math
import re
import numpy as np

# Prefilter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Cross-encoder (optional)
_CE = None
_torch = None

def _try_load_cross_encoder(model_name: str):
    global _CE, _torch
    if model_name is None:
        return None
    if _CE is not None:
        return _CE
    try:
        import torch
        from sentence_transformers import CrossEncoder
        _torch = torch
        _CE = CrossEncoder(model_name, max_length=256)
        print(f"✓ Loaded cross-encoder: {model_name}")
        return _CE
    except Exception as e:
        print(f"⚠️ Cross-encoder failed: {e}")
        _CE = None
        _torch = None
        return None


@dataclass
class CascaderConfig:
    # Passageing
    window_words: int = 120
    stride_words: int = 60

    # Prefilter
    prefilter_k: int = 64
    # Final selection size (after rerank or prefilter if no rerank present)
    final_k: int = 8

    # Reranker
    cross_encoder_model: Optional[str] = "cross-encoder/ms-marco-MiniLM-L6-v2"
    batch_size: int = 16

    # Scoring
    combine: str = "max"  # reserve for hierarchical combine strategies
    lowercase: bool = True

    # Bookkeeping
    return_indices: bool = True


_SENT_SPLIT_RE = re.compile(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!|\n)\s")

def _normalize(text: str, lowercase: bool) -> str:
    text = text.replace("\r\n", "\n")
    return text.lower() if lowercase else text

def _word_tokens(s: str) -> List[str]:
    # Simple word tokenizer; keeps numbers and alphanumerics
    return re.findall(r"[A-Za-z0-9_]+(?:'[A-Za-z0-9_]+)?", s)

def _sentences(text: str) -> List[Tuple[str, int, int]]:
    """
    Returns list of (sentence, start_char, end_char).
    Uses a simple regex-based splitter with newlines as hard breaks.
    """
    spans = []
    start = 0
    for part in re.split(_SENT_SPLIT_RE, text):
        if not part:
            continue
        part = part.strip()
        if not part:
            start += 1
            continue
        idx = text.find(part, start)
        if idx == -1:
            idx = start
        end = idx + len(part)
        spans.append((part, idx, end))
        start = end
    return spans

def _build_passages(text: str, window_words: int, stride_words: int) -> List[Dict]:
    """
    Construct overlapping passages from sentence buckets to approximate word windows.
    Returns list of dicts: {text, start, end}
    """
    sents = _sentences(text)
    passages = []
    i = 0
    while i < len(sents):
        cur_words = 0
        start_char = sents[i][1]
        j = i
        buf = []
        while j < len(sents) and cur_words < window_words:
            sent, s, e = sents[j]
            w = len(_word_tokens(sent))
            buf.append(sent)
            cur_words += w
            j += 1
        end_char = sents[j-1][2] if j > i else start_char
        passages.append({
            "text": " ".join(buf),
            "start": start_char,
            "end": end_char
        })
        # Move by stride in sentences estimated by words
        # Compute how many sentences roughly equal stride_words
        stride_sents = 1
        acc = 0
        while i + stride_sents < len(sents) and acc < stride_words:
            acc += len(_word_tokens(sents[i + stride_sents][0]))
            stride_sents += 1
        i += max(1, stride_sents - 1)
    return passages

def _prefilter_tfidf(query: str, passages: List[Dict], lowercase: bool, k: int) -> List[int]:
    docs = [query] + [p["text"] for p in passages]
    vec = TfidfVectorizer(lowercase=lowercase, stop_words="english")
    X = vec.fit_transform(docs)
    qvec = X[0]
    dmat = X[1:]
    sims = cosine_similarity(qvec, dmat)[0]
    idx = np.argsort(-sims)[:k]
    return idx.tolist(), sims

def _rerank_cross_encoder(query: str, passages: List[Dict], idxs: List[int], model_name: Optional[str], batch_size: int) -> List[Tuple[int, float]]:
    if model_name is None:
        return [(i, 0.0) for i in idxs]
    
    ce = _try_load_cross_encoder(model_name)
    if ce is None:
        return [(i, 0.0) for i in idxs]

    try:
        pairs = [(query, passages[i]["text"]) for i in idxs]
        scores = ce.predict(pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        order = np.argsort(-scores)
        ranked = [(idxs[o], float(scores[o])) for o in order]
        return ranked
    except Exception as e:
        print(f"⚠️ Reranking failed: {e}")
        return [(i, 0.0) for i in idxs]

def cascade_select(query: str, document: str, config: CascaderConfig) -> List[Dict]:
    """
    Returns top passages with fields: text, start, end, score, prefilter_score
    """
    if not document or not query:
        return []

    text = _normalize(document, config.lowercase)
    passages = _build_passages(text, config.window_words, config.stride_words)
    if not passages:
        return []

    # Prefilter with TF-IDF
    k = min(config.prefilter_k, len(passages))
    query_for_tfidf = query if not config.lowercase else query.lower()
    idxs, sims = _prefilter_tfidf(query_for_tfidf, passages, config.lowercase, k)

    # Rerank if cross-encoder available
    ranked = _rerank_cross_encoder(query, passages, idxs, config.cross_encoder_model, config.batch_size)
    
    # Check if reranking worked (non-zero scores)
    has_rerank_scores = any(score != 0.0 for _, score in ranked)
    if not has_rerank_scores and config.cross_encoder_model:
        # Fall back to TF-IDF ordering
        ranked = [(i, float(sims[i])) for i in idxs]
        ranked.sort(key=lambda x: -x[1])

    # Build final results
    final_k = min(config.final_k, len(ranked))
    out = []
    for idx, score in ranked[:final_k]:
        p = passages[idx]
        result = {
            "text": p["text"],
            "start": p["start"], 
            "end": p["end"],
            "score": float(score),
            "prefilter_score": float(sims[idx])
        }
        if config.return_indices:
            result["index"] = idx
        out.append(result)
    return out

if __name__ == "__main__":
    sample_doc = """
    The warranty period for the X200 vacuum is two years from the date of purchase.
    To claim service, contact support with your serial number. Batteries are covered for one year.
    Do not use the device near water. This manual explains maintenance.
    """
    q = "what is the warranty period?"
    cfg = CascaderConfig()
    res = cascade_select(q, sample_doc, cfg)
    for r in res:
        print(f"[{r['score']:.3f}] {r['text'][:80]} ... ({r['start']}–{r['end']})")
