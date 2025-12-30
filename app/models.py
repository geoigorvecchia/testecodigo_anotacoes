from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
import hashlib
import re

CODE_MAX_LEN = 100
TITLE_MAX_LEN = 200
CONTENT_MAX_LEN = 10000
SECTION_MAX_LEN = 200
SOURCE_MAX_LEN = 200


def norm_text(s: str) -> str:
    return (s or "").strip()


def norm_code(code: str) -> str:
    return (code or "").strip().lower()


def safe_split_categories(raw: str) -> List[str]:
    """Converte texto em lista de categorias, removendo duplicadas e vazios."""
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"[;,]", raw) if p.strip()]
    seen = set()
    out: List[str] = []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def file_md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


@dataclass
class Nota:
    """Representa uma anotação persistida."""

    titulo: str
    conteudo: str
    categorias: List[str]
    fonte: str
    secao: str
    codigo: str

    def semantic_text(self) -> str:
        return " ".join([
            self.titulo or "",
            " ".join(self.categorias or []),
            self.conteudo or "",
        ])

    def to_row(self, score: float) -> Dict[str, Any]:
        return {
            "Código": self.codigo,
            "Título": self.titulo,
            "Categorias": "; ".join(self.categorias),
            "Seção": self.secao,
            "Fonte": self.fonte,
            "Similaridade": round(float(score), 3),
        }


def validate_note_fields(note: Nota) -> List[str]:
    """Retorna lista de erros de validação para os campos obrigatórios/limites."""
    errors: List[str] = []

    if not norm_code(note.codigo):
        errors.append("O campo Código é obrigatório.")
    if not norm_text(note.titulo):
        errors.append("O campo Título é obrigatório.")
    if not norm_text(note.conteudo):
        errors.append("O campo Conteúdo é obrigatório.")
    if not norm_text(note.secao):
        errors.append("O campo Seção da tese é obrigatório.")
    if not norm_text(note.fonte):
        errors.append("O campo Fonte é obrigatório.")

    if len(note.codigo or "") > CODE_MAX_LEN:
        errors.append(f"Código deve ter até {CODE_MAX_LEN} caracteres.")
    if len(note.titulo or "") > TITLE_MAX_LEN:
        errors.append(f"Título deve ter até {TITLE_MAX_LEN} caracteres.")
    if len(note.conteudo or "") > CONTENT_MAX_LEN:
        errors.append(f"Conteúdo deve ter até {CONTENT_MAX_LEN} caracteres.")
    if len(note.secao or "") > SECTION_MAX_LEN:
        errors.append(f"Seção deve ter até {SECTION_MAX_LEN} caracteres.")
    if len(note.fonte or "") > SOURCE_MAX_LEN:
        errors.append(f"Fonte deve ter até {SOURCE_MAX_LEN} caracteres.")

    return errors
