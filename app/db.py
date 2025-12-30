from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import Nota, norm_code, norm_text


def get_db_path() -> str:
    base_dir = Path(__file__).resolve().parent.parent
    return str(base_dir / "notes.db")


def db_connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def db_init(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()

    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    """
    )

    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS notas (
        codigo TEXT PRIMARY KEY,
        titulo TEXT NOT NULL,
        conteudo TEXT NOT NULL,
        categorias_json TEXT NOT NULL,
        fonte TEXT NOT NULL,
        secao TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """
    )

    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS tombstones (
        codigo TEXT PRIMARY KEY,
        deleted_at TEXT NOT NULL,
        reason TEXT
    );
    """
    )

    cur.execute("CREATE INDEX IF NOT EXISTS idx_notas_secao ON notas(secao);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_notas_fonte ON notas(fonte);")
    cur.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', '1');")

    conn.commit()


def db_note_to_row(n: Nota) -> Dict[str, Any]:
    return {
        "codigo": norm_text(n.codigo),
        "titulo": norm_text(n.titulo),
        "conteudo": norm_text(n.conteudo),
        "categorias_json": json.dumps(n.categorias or [], ensure_ascii=False),
        "fonte": norm_text(n.fonte),
        "secao": norm_text(n.secao),
        "updated_at": datetime.utcnow().isoformat(),
    }


def db_upsert_notes(
    conn: sqlite3.Connection,
    notas: List[Nota],
    skip_tombstones: bool = True,
) -> Tuple[int, int, int]:
    inserted = 0
    updated = 0
    skipped = 0

    cur = conn.cursor()

    tomb = set()
    if skip_tombstones:
        cur.execute("SELECT codigo FROM tombstones;")
        tomb = {norm_code(r["codigo"]) for r in cur.fetchall()}

    for n in notas:
        code = norm_text(n.codigo)
        if not code:
            skipped += 1
            continue

        if skip_tombstones and norm_code(code) in tomb:
            skipped += 1
            continue

        row = db_note_to_row(n)

        cur.execute("SELECT codigo FROM notas WHERE lower(trim(codigo)) = ?;", (norm_code(code),))
        exists = cur.fetchone() is not None

        cur.execute(
            """
        INSERT INTO notas (codigo, titulo, conteudo, categorias_json, fonte, secao, updated_at)
        VALUES (:codigo, :titulo, :conteudo, :categorias_json, :fonte, :secao, :updated_at)
        ON CONFLICT(codigo) DO UPDATE SET
            titulo=excluded.titulo,
            conteudo=excluded.conteudo,
            categorias_json=excluded.categorias_json,
            fonte=excluded.fonte,
            secao=excluded.secao,
            updated_at=excluded.updated_at;
        """,
            row,
        )

        if exists:
            updated += 1
        else:
            inserted += 1

    conn.commit()
    return inserted, updated, skipped


def db_fetch_all_notes(conn: sqlite3.Connection) -> List[Nota]:
    cur = conn.cursor()
    cur.execute(
        """
    SELECT codigo, titulo, conteudo, categorias_json, fonte, secao
    FROM notas
    ORDER BY codigo COLLATE NOCASE;
    """
    )
    rows = cur.fetchall()

    notas: List[Nota] = []
    for r in rows:
        cats = []
        try:
            cats = json.loads(r["categorias_json"]) if r["categorias_json"] else []
        except Exception:
            cats = []
        notas.append(
            Nota(
                codigo=r["codigo"],
                titulo=r["titulo"],
                conteudo=r["conteudo"],
                categorias=cats,
                fonte=r["fonte"],
                secao=r["secao"],
            )
        )
    return notas


def db_fetch_note_by_code(conn: sqlite3.Connection, code: str) -> Optional[Nota]:
    c = norm_code(code)
    if not c:
        return None

    cur = conn.cursor()
    cur.execute(
        """
    SELECT codigo, titulo, conteudo, categorias_json, fonte, secao
    FROM notas
    WHERE lower(trim(codigo)) = ?
    LIMIT 1;
    """,
        (c,),
    )
    r = cur.fetchone()
    if not r:
        return None

    try:
        cats = json.loads(r["categorias_json"]) if r["categorias_json"] else []
    except Exception:
        cats = []

    return Nota(
        codigo=r["codigo"],
        titulo=r["titulo"],
        conteudo=r["conteudo"],
        categorias=cats,
        fonte=r["fonte"],
        secao=r["secao"],
    )


def db_delete_note_permanently(
    conn: sqlite3.Connection,
    code: str,
    add_tombstone: bool = True,
    reason: str = "deleted_in_app",
) -> bool:
    c = norm_code(code)
    if not c:
        return False

    cur = conn.cursor()
    cur.execute("DELETE FROM notas WHERE lower(trim(codigo)) = ?;", (c,))
    deleted_rows = cur.rowcount

    if add_tombstone and deleted_rows > 0:
        cur.execute(
            """
        INSERT INTO tombstones (codigo, deleted_at, reason)
        VALUES (?, ?, ?)
        ON CONFLICT(codigo) DO UPDATE SET
            deleted_at=excluded.deleted_at,
            reason=excluded.reason;
        """,
            (c, datetime.utcnow().isoformat(), reason),
        )

    conn.commit()
    return deleted_rows > 0


def db_remove_tombstone(conn: sqlite3.Connection, code: str) -> bool:
    c = norm_code(code)
    if not c:
        return False
    cur = conn.cursor()
    cur.execute("DELETE FROM tombstones WHERE codigo = ?;", (c,))
    conn.commit()
    return cur.rowcount > 0


def db_list_tombstones(conn: sqlite3.Connection) -> List[str]:
    cur = conn.cursor()
    cur.execute("SELECT codigo FROM tombstones ORDER BY codigo;")
    return [r["codigo"] for r in cur.fetchall()]
