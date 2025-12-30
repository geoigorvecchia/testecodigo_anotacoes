from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Dict, List, Optional
import re

from docx import Document

from .models import Nota, norm_text, safe_split_categories

FIELD_MAP = {
    "título": "titulo",
    "titulo": "titulo",
    "conteúdo": "conteudo",
    "conteudo": "conteudo",
    "categoria(s)": "categorias",
    "categorias": "categorias",
    "fonte": "fonte",
    "seção da tese": "secao",
    "secao da tese": "secao",
    "código": "codigo",
    "codigo": "codigo",
}

MAX_DOCX_MB = 5


@dataclass
class ImportResult:
    notas: List[Nota] = field(default_factory=list)
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


class DocxImportError(Exception):
    """Erro controlado na importação de .docx."""


def read_docx(file_like) -> str:
    try:
        doc = Document(file_like)
    except Exception as exc:  # pragma: no cover - dependente de arquivo externo
        raise DocxImportError(f"Falha ao abrir .docx: {exc}") from exc
    return "\n".join(p.text for p in doc.paragraphs if p.text and p.text.strip())


def split_blocks(text: str) -> List[str]:
    return re.split(r"(?=^\s*T[ií]tulo\s*:)", text, flags=re.MULTILINE | re.IGNORECASE)


def parse_block(block: str) -> Nota:
    data: Dict[str, Any] = {
        "titulo": "",
        "conteudo": "",
        "categorias": [],
        "fonte": "",
        "secao": "",
        "codigo": "",
    }

    current: Optional[str] = None

    for line in block.splitlines():
        if ":" in line:
            label, value = line.split(":", 1)
            key = FIELD_MAP.get(label.strip().lower())
            if key:
                current = key
                if key == "categorias":
                    data[key] = safe_split_categories(value)
                else:
                    data[key] = value.strip()
                continue

        if current == "conteudo":
            line_clean = line.strip()
            if line_clean:
                if data["conteudo"]:
                    data["conteudo"] += "\n" + line_clean
                else:
                    data["conteudo"] = line_clean

    data["titulo"] = norm_text(data["titulo"])
    data["conteudo"] = norm_text(data["conteudo"])
    data["fonte"] = norm_text(data["fonte"])
    data["secao"] = norm_text(data["secao"])
    data["codigo"] = norm_text(data["codigo"])

    return Nota(**data)


def parse_docx_bytes(file_bytes: bytes, max_size_mb: int = MAX_DOCX_MB) -> ImportResult:
    if len(file_bytes or b"") > max_size_mb * 1024 * 1024:
        return ImportResult(error=f"Arquivo excede {max_size_mb} MB.")

    try:
        text = read_docx(BytesIO(file_bytes))
    except DocxImportError as exc:
        return ImportResult(error=str(exc))

    blocks = split_blocks(text)
    notas = [parse_block(b) for b in blocks if b.strip()]
    notas = [n for n in notas if n.titulo or n.conteudo or n.codigo]

    warnings: List[str] = []
    if not notas:
        warnings.append("Arquivo .docx não contém blocos reconhecidos.")

    return ImportResult(notas=notas, warnings=warnings)
