from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Nota, norm_code, norm_text

PORTUGUESE_STOPWORDS = [
    "a",
    "o",
    "os",
    "as",
    "um",
    "uma",
    "uns",
    "umas",
    "de",
    "do",
    "da",
    "dos",
    "das",
    "e",
    "ou",
    "mas",
    "que",
    "quem",
    "como",
    "quando",
    "onde",
    "por",
    "para",
    "com",
    "sem",
    "no",
    "na",
    "nos",
    "nas",
    "é",
    "são",
    "foi",
    "ser",
    "ter",
    "se",
    "ao",
    "à",
    "às",
    "sobre",
    "entre",
    "mais",
    "menos",
]

CONCEPT_SYNONYMS: Dict[str, List[str]] = {
    "território": [
        "territorial",
        "territorialização",
        "desterritorialização",
        "reterritorialização",
    ],
    "plataforma": [
        "plataformas digitais",
        "plataformização",
        "plataforma digital",
    ],
    "trabalho": [
        "trabalhador",
        "trabalhadores",
        "trabalho digital",
        "trabalho por plataformas",
    ],
}


def expand_query(query: str) -> List[str]:
    q = (query or "").strip().lower()
    if not q:
        return []

    terms = {q}
    for base, synonyms in CONCEPT_SYNONYMS.items():
        if q == base or q in [s.lower() for s in synonyms]:
            terms.add(base)
            terms.update(synonyms)
    return list(terms)


def build_tfidf_index(notas: List[Nota]) -> Tuple[TfidfVectorizer, Any]:
    corpus = [n.semantic_text() for n in notas]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words=PORTUGUESE_STOPWORDS)
    matrix = vectorizer.fit_transform(corpus) if corpus else None
    return vectorizer, matrix


def semantic_search(
    notas: List[Nota],
    query: str,
    tfidf_index: Optional[Tuple[TfidfVectorizer, Any]],
    min_score: float = 0.05,
) -> List[Tuple[Nota, float]]:
    q = norm_text(query)
    if not q:
        return [(n, 1.0) for n in notas]

    if not tfidf_index:
        return []

    vectorizer, matrix = tfidf_index
    if matrix is None:
        return []

    expanded_terms = expand_query(q)
    query_text = " ".join(expanded_terms) if expanded_terms else q

    query_vec = vectorizer.transform([query_text])
    similarities = cosine_similarity(query_vec, matrix)[0]

    best_by_code: Dict[str, Tuple[Nota, float]] = {}
    for nota, score in zip(notas, similarities):
        if score < float(min_score):
            continue
        key = norm_code(nota.codigo)
        if not key:
            continue
        if key not in best_by_code or score > best_by_code[key][1]:
            best_by_code[key] = (nota, float(score))

    results = list(best_by_code.values())
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def apply_filters(
    notas: List[Nota],
    categorias: Set[str],
    secoes: Set[str],
    fontes: Set[str],
) -> List[Nota]:
    out: List[Nota] = []
    for n in notas:
        if categorias and not (set(n.categorias) & categorias):
            continue
        if secoes and n.secao not in secoes:
            continue
        if fontes and n.fonte not in fontes:
            continue
        out.append(n)
    return out
