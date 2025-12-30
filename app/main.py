from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Tuple
from io import BytesIO

import pandas as pd
import streamlit as st

from app.db import (
    db_connect,
    db_delete_note_permanently,
    db_fetch_all_notes,
    db_fetch_note_by_code,
    db_init,
    db_list_tombstones,
    db_remove_tombstone,
    db_upsert_notes,
    get_db_path,
)
from app.importer import ImportResult, parse_docx_bytes
from app.models import (
    CONTENT_MAX_LEN,
    CODE_MAX_LEN,
    Nota,
    SECTION_MAX_LEN,
    SOURCE_MAX_LEN,
    TITLE_MAX_LEN,
    file_md5,
    norm_code,
    norm_text,
    safe_split_categories,
    validate_note_fields,
)
from app.search import apply_filters, build_tfidf_index, semantic_search
from app.state import UIState


# =============================================================================
# CONFIGURAÇÃO DA PÁGINA
# =============================================================================

st.set_page_config(
    page_title="Anotações da Tese (Persistente)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CSS: VISUAL (LEITURA / COMPARAÇÃO / EDITOR)
# =============================================================================

st.markdown(
    """
<style>
.block-container { padding-top: 1.0rem; padding-bottom: 2.0rem; }
.reading-panel { background: rgba(248, 250, 252, 1); border: 1px solid rgba(226, 232, 240, 1); border-radius: 14px; padding: 22px 24px; margin: 14px 0 18px 0; max-width: 980px; box-shadow: 0 1px 0 rgba(15, 23, 42, 0.03); }
.reading-panel.compact { max-width: 100%; }
.reading-header { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
.reading-title { font-size: 1.35rem; font-weight: 800; line-height: 1.25; margin: 0; }
.reading-badge { display: inline-flex; align-items: center; gap: 8px; font-size: 0.85rem; font-weight: 650; color: rgba(71, 85, 105, 1); }
.badge-dot { width: 10px; height: 10px; border-radius: 999px; background: rgba(148, 163, 184, 1); }
.badge-dot.pinned { background: rgba(34, 197, 94, 1); }
.badge-dot.active { background: rgba(59, 130, 246, 1); }
.reading-body { font-size: 1rem; line-height: 1.65; color: rgba(15, 23, 42, 1); margin-top: 12px; white-space: pre-wrap; }
.reading-mode-label { font-size: 0.95rem; font-weight: 800; color: rgba(51, 65, 85, 1); margin: 6px 0 8px 0; }
.editor-panel { background: rgba(255, 255, 255, 1); border: 1px dashed rgba(203, 213, 225, 1); border-radius: 14px; padding: 16px 18px; margin: 12px 0 18px 0; }
.editor-title { font-size: 1.05rem; font-weight: 900; margin: 0 0 8px 0; color: rgba(15, 23, 42, 1); }
.small-hint { font-size: 0.9rem; color: rgba(71, 85, 105, 1); margin-top: -2px; }
.sidebar-card { background: rgba(248, 250, 252, 1); border: 1px solid rgba(226, 232, 240, 1); border-radius: 12px; padding: 12px 12px; margin: 8px 0 12px 0; }
.sidebar-title { font-weight: 800; margin-bottom: 6px; }
.sidebar-muted { color: rgba(71, 85, 105, 1); font-size: 0.9rem; }
.action-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0 4px 0; }
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# HELPERS
# =============================================================================


def html_escape(s: str) -> str:
    if s is None:
        return ""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_reading_panel(nota: Nota, badge: str, dot_class: str, compact: bool) -> None:
    panel_class = "reading-panel compact" if compact else "reading-panel"
    st.markdown(
        f"""
<div class="{panel_class}">
  <div class="reading-header">
    <div class="reading-badge">
      <span class="badge-dot {dot_class}"></span>
      {html_escape(badge)}
    </div>
    <h2 class="reading-title">{html_escape(nota.titulo)}</h2>
  </div>
  <div class="reading-body">{html_escape(nota.conteudo)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def find_in_results_by_code(
    results: List[Tuple[Nota, float]], code: Optional[str]
) -> Tuple[Optional[Nota], Optional[float]]:
    c = norm_code(code or "")
    if not c:
        return None, None
    for n, score in results:
        if norm_code(n.codigo) == c:
            return n, score
    return None, None


# =============================================================================
# FLUXO PRINCIPAL
# =============================================================================


def reload_from_db_and_reindex(conn, ui_state: UIState) -> None:
    ui_state.session.notas = db_fetch_all_notes(conn)
    ui_state.session.tfidf_index = (
        build_tfidf_index(ui_state.session.notas) if ui_state.session.notas else None
    )
    ui_state.session.last_loaded_at = datetime.utcnow().isoformat()


def render_sidebar(conn, ui_state: UIState) -> dict:
    with st.sidebar:
        st.markdown(
            """
<div class="sidebar-card">
  <div class="sidebar-title">🧭 Fluxo recomendado</div>
  <div class="sidebar-muted">1) Filtre e/ou busque<br/>2) Selecione na tabela<br/>3) Leia no painel (ou compare com fixada)<br/>4) Edite/Crie/Exclua quando necessário</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.header("🗄️ Banco de dados")
        st.caption("SQLite local (arquivo .db). Bom para uso individual e persistência.")
        st.text_input("Caminho do DB (somente leitura)", value=ui_state.session.db_path, disabled=True)

        col_db1, col_db2 = st.columns(2)
        with col_db1:
            if st.button("🔄 Recarregar do DB", use_container_width=True):
                reload_from_db_and_reindex(conn, ui_state)
                ui_state.clear_table_selection()
                st.rerun()
        with col_db2:
            if st.button("🧹 Limpar seleção", use_container_width=True):
                ui_state.set_selected_code(None)
                ui_state.set_pinned_code(None)
                ui_state.clear_table_selection()
                st.rerun()

        st.divider()

        st.header("📥 Importar anotações (.docx)")
        file = st.file_uploader("Arquivo Word (.docx)", type="docx", key="uploader_docx")
        skip_tombs = st.checkbox(
            "Ignorar códigos excluídos (tombstones) na importação",
            value=True,
            help="Se ativado, notas excluídas permanentemente não serão reinseridas por reimportação.",
        )

        if file is not None:
            file_bytes = file.getvalue()
            fhash = file_md5(file_bytes)
            if fhash in ui_state.session.imported_files:
                st.info("Este arquivo já foi importado nesta sessão.")
            else:
                import_result: ImportResult = parse_docx_bytes(file_bytes)
                if import_result.error:
                    st.error(import_result.error)
                else:
                    ins, upd, skp = db_upsert_notes(
                        conn, import_result.notas, skip_tombstones=skip_tombs
                    )
                    reload_from_db_and_reindex(conn, ui_state)
                    ui_state.session.imported_files.add(fhash)
                    if import_result.warnings:
                        for warn in import_result.warnings:
                            st.warning(warn)
                    st.success(f"Importação: {ins} inseridas, {upd} atualizadas, {skp} ignoradas.")
                    st.rerun()

        st.divider()

        st.header("🔎 Filtros e Busca")
        categorias_all = sorted({c for n in ui_state.session.notas for c in (n.categorias or [])})
        secoes_all = sorted({n.secao for n in ui_state.session.notas if n.secao})
        fontes_all = sorted({n.fonte for n in ui_state.session.notas if n.fonte})

        sel_cats = set(st.multiselect("Categorias", categorias_all))
        sel_secs = set(st.multiselect("Seções da tese", secoes_all))
        sel_fonts = set(st.multiselect("Fontes", fontes_all))

        query = st.text_input("Busca semântica (conceitual)", value="")
        min_score = st.slider("Score mínimo", min_value=0.0, max_value=0.5, value=0.05, step=0.01)

        st.divider()

        st.header("➕ Criar / ✏️ Editar")
        if st.button("➕ Nova anotação", use_container_width=True):
            ui_state.toggle_creator(True)
            ui_state.toggle_editor(False)
            st.rerun()

        if st.button(
            "✏️ Editar selecionada",
            use_container_width=True,
            disabled=not ui_state.session.selected_code,
        ):
            ui_state.toggle_editor(True)
            ui_state.toggle_creator(False)
            st.rerun()

        st.divider()

        st.header("🧨 Exclusão permanente")
        st.caption("Remove do SQLite. Tombstone opcional impede reimportação.")
        if st.button(
            "🗑️ Excluir selecionada (permanente)",
            use_container_width=True,
            disabled=not ui_state.session.selected_code,
        ):
            ui_state.toggle_delete_confirmation(True)
            st.rerun()

        st.divider()

        st.header("🧰 Administração")
        st.caption("Exportação e diagnóstico ficam aqui (não aparecem na tela principal).")
        ui_state.session.admin_open = st.toggle("Mostrar Administração", value=ui_state.session.admin_open)

        export_format = "CSV"
        if ui_state.session.admin_open:
            st.markdown(
                """
<div class="sidebar-card">
  <div class="sidebar-title">📤 Exportação</div>
  <div class="sidebar-muted">Exporta o conjunto atual após filtros + busca.</div>
</div>
""",
                unsafe_allow_html=True,
            )

            export_format = st.selectbox("Formato", ["CSV", "Excel (.xlsx)"], index=1)
            export_df = ui_state.session.get("export_df_sidebar")
            if export_df is None:
                st.info("A exportação ficará disponível quando houver resultados.")
            elif export_df.shape[0] == 0:
                st.info("Sem linhas para exportar.")
            else:
                if export_format == "CSV":
                    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Baixar CSV",
                        data=csv_bytes,
                        file_name="anotacoes_export.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    out = BytesIO()
                    with pd.ExcelWriter(out, engine="openpyxl") as writer:
                        export_df.to_excel(writer, index=False, sheet_name="Notas")
                    st.download_button(
                        "⬇️ Baixar Excel (.xlsx)",
                        data=out.getvalue(),
                        file_name="anotacoes_export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

            st.markdown(
                """
<div class="sidebar-card">
  <div class="sidebar-title">🧪 Diagnóstico</div>
  <div class="sidebar-muted">Informações técnicas úteis para depuração.</div>
</div>
""",
                unsafe_allow_html=True,
            )

            with st.expander("Ver diagnóstico"):
                st.write("**DB path:**", ui_state.session.db_path)
                st.write("**Notas (cache):**", len(ui_state.session.notas))
                st.write("**Último reload:**", ui_state.session.last_loaded_at)
                st.write("**Selecionada:**", ui_state.session.selected_code)
                st.write("**Fixada:**", ui_state.session.pinned_code)
                st.write("**TF-IDF index:**", "OK" if ui_state.session.tfidf_index else "None")
                st.write("**Arquivos importados (sessão):**", len(ui_state.session.imported_files))

    return {
        "sel_cats": sel_cats,
        "sel_secs": sel_secs,
        "sel_fonts": sel_fonts,
        "query": query,
        "min_score": min_score,
        "export_format": export_format,
    }


def render_results_table(results: List[Tuple[Nota, float]]) -> Optional[int]:
    rows = [n.to_row(score) for n, score in results]
    df_results = pd.DataFrame(rows)
    st.session_state.export_df_sidebar = df_results
    table = st.dataframe(df_results, use_container_width=True, hide_index=True, key="results_table")

    selected_idx: Optional[int] = None
    if "results_table" in st.session_state:
        table_state = st.session_state["results_table"]
        try:
            rows_selected = table_state.get("selection", {}).get("rows", [])
            if rows_selected:
                selected_idx = rows_selected[0]
        except Exception:
            selected_idx = None
    return selected_idx


def render_navigation(results: List[Tuple[Nota, float]], selected_idx: Optional[int], ui_state: UIState) -> None:
    if selected_idx is not None and 0 <= selected_idx < len(results):
        ui_state.set_selected_code(results[selected_idx][0].codigo)

    col_nav1, col_nav2, col_nav3, col_nav4 = st.columns(4)
    with col_nav1:
        if st.button("⬅️ Anterior", use_container_width=True):
            move_selection(results, ui_state, direction=-1)
            st.rerun()
    with col_nav2:
        if st.button("Próxima ➡️", use_container_width=True):
            move_selection(results, ui_state, direction=1)
            st.rerun()
    with col_nav3:
        if st.button("📌 Fixar/Desfixar", use_container_width=True, disabled=not ui_state.session.selected_code):
            if ui_state.session.pinned_code == ui_state.session.selected_code:
                ui_state.set_pinned_code(None)
            else:
                ui_state.set_pinned_code(ui_state.session.selected_code)
            st.rerun()
    with col_nav4:
        st.write(" ")


def move_selection(results: List[Tuple[Nota, float]], ui_state: UIState, direction: int) -> None:
    codes = [norm_code(n.codigo) for n, _ in results]
    current = norm_code(ui_state.session.get("selected_code") or "")
    if not codes:
        return
    if current not in codes:
        ui_state.set_selected_code(codes[0])
        return
    idx = codes.index(current)
    new_idx = idx + direction
    if 0 <= new_idx < len(codes):
        ui_state.set_selected_code(codes[new_idx])


def render_reader(results: List[Tuple[Nota, float]], ui_state: UIState) -> None:
    st.subheader("Modo leitura")
    selected_note, selected_score = find_in_results_by_code(results, ui_state.session.selected_code)
    pinned_note, pinned_score = find_in_results_by_code(results, ui_state.session.pinned_code)

    col_read1, col_read2 = st.columns(2)
    with col_read1:
        if selected_note:
            render_reading_panel(selected_note, "Selecionada", "active", compact=False)
        else:
            st.info("Selecione uma anotação na tabela para ler aqui.")

    with col_read2:
        if pinned_note:
            render_reading_panel(pinned_note, "Fixada", "pinned", compact=False)
        else:
            st.info("Use 'Fixar' para comparar lado a lado.")

    st.caption("Similaridade selecionada: " + (f"{selected_score:.3f}" if selected_score is not None else "-"))
    st.caption("Similaridade fixada: " + (f"{pinned_score:.3f}" if pinned_score is not None else "-"))


def render_create_note(conn, ui_state: UIState) -> None:
    st.markdown(
        """
<div class="editor-panel">
  <div class="editor-title">➕ Criar nova anotação</div>
  <div class="small-hint">Será salva permanentemente no SQLite. O campo "Código" deve ser único.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.form("form_create_note", clear_on_submit=False):
        codigo = st.text_input("Código (único)", value="", max_chars=CODE_MAX_LEN)
        titulo = st.text_input("Título", value="", max_chars=TITLE_MAX_LEN)
        categorias_txt = st.text_input("Categorias (separadas por ; ou ,)", value="")
        fonte = st.text_input("Fonte", value="", max_chars=SOURCE_MAX_LEN)
        secao = st.text_input("Seção da tese", value="", max_chars=SECTION_MAX_LEN)
        conteudo = st.text_area("Conteúdo", value="", height=220, max_chars=CONTENT_MAX_LEN)
        allow_overwrite = st.checkbox("Permitir sobrescrever se o código já existir", value=False)

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            submitted = st.form_submit_button("💾 Salvar", use_container_width=True)
        with col2:
            cancel = st.form_submit_button("↩ Cancelar", use_container_width=True)
        with col3:
            clear = st.form_submit_button("🧹 Limpar campos", use_container_width=True)

        if clear:
            ui_state.toggle_creator(True)
            st.rerun()

        if cancel:
            ui_state.toggle_creator(False)
            st.rerun()

        if submitted:
            note = Nota(
                codigo=norm_text(codigo),
                titulo=norm_text(titulo),
                conteudo=norm_text(conteudo),
                categorias=safe_split_categories(categorias_txt),
                fonte=norm_text(fonte),
                secao=norm_text(secao),
            )
            errors = validate_note_fields(note)
            if errors:
                st.error("\n".join(errors))
                return

            existing = db_fetch_note_by_code(conn, note.codigo)
            if existing and not allow_overwrite:
                st.warning("Código já existe. Marque 'Permitir sobrescrever' para atualizar a anotação.")
                return

            ins, upd, _ = db_upsert_notes(conn, [note], skip_tombstones=True)
            reload_from_db_and_reindex(conn, ui_state)
            ui_state.set_selected_code(note.codigo)
            ui_state.toggle_creator(False)
            ui_state.clear_table_selection()

            if ins:
                st.success("Nova anotação criada e salva no banco.")
            else:
                st.success("Anotação atualizada (código já existia).")
            st.rerun()


def render_edit_note(conn, ui_state: UIState) -> None:
    note = db_fetch_note_by_code(conn, ui_state.session.selected_code)
    if not note:
        st.warning("Não foi possível carregar a anotação selecionada no banco.")
        return

    st.markdown(
        """
<div class="editor-panel">
  <div class="editor-title">✏️ Editar anotação</div>
  <div class="small-hint">Alterações serão salvas permanentemente no SQLite (por código).</div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.form("form_edit_note", clear_on_submit=False):
        st.text_input("Código (chave)", value=note.codigo, disabled=True)
        titulo = st.text_input("Título", value=note.titulo, max_chars=TITLE_MAX_LEN)
        categorias_txt = st.text_input(
            "Categorias (separadas por ; ou ,)", value="; ".join(note.categorias or [])
        )
        fonte = st.text_input("Fonte", value=note.fonte, max_chars=SOURCE_MAX_LEN)
        secao = st.text_input("Seção da tese", value=note.secao, max_chars=SECTION_MAX_LEN)
        conteudo = st.text_area("Conteúdo", value=note.conteudo, height=260, max_chars=CONTENT_MAX_LEN)

        col1, col2 = st.columns(2)
        with col1:
            save = st.form_submit_button("💾 Salvar alterações", use_container_width=True)
        with col2:
            cancel = st.form_submit_button("↩ Fechar editor", use_container_width=True)

        if cancel:
            ui_state.toggle_editor(False)
            st.rerun()

        if save:
            updated = Nota(
                codigo=note.codigo,
                titulo=norm_text(titulo),
                conteudo=norm_text(conteudo),
                categorias=safe_split_categories(categorias_txt),
                fonte=norm_text(fonte),
                secao=norm_text(secao),
            )
            errors = validate_note_fields(updated)
            if errors:
                st.error("\n".join(errors))
                return

            db_upsert_notes(conn, [updated], skip_tombstones=True)
            reload_from_db_and_reindex(conn, ui_state)
            ui_state.toggle_editor(False)
            ui_state.clear_table_selection()
            st.success("Alterações salvas no banco.")
            st.rerun()


def render_delete_confirmation(conn, ui_state: UIState) -> None:
    note = db_fetch_note_by_code(conn, ui_state.session.selected_code)
    if not note:
        st.warning("A anotação não foi encontrada no banco (talvez já tenha sido excluída).")
        ui_state.toggle_delete_confirmation(False)
        return

    st.markdown(
        f"""
<div class="editor-panel">
  <div class="editor-title">🗑️ Exclusão permanente</div>
  <div class="small-hint">Você está prestes a excluir <b>{html_escape(note.codigo)}</b> do banco. Isso remove definitivamente do SQLite.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.form("form_delete_note", clear_on_submit=False):
        add_tombstone = st.checkbox(
            "Registrar tombstone (impede reimportação futura)", value=True
        )
        reason = st.text_input("Motivo (opcional)", value="deleted_in_app")

        col1, col2 = st.columns(2)
        with col1:
            confirm = st.form_submit_button("🗑️ Confirmar exclusão", use_container_width=True)
        with col2:
            cancel = st.form_submit_button("↩ Cancelar", use_container_width=True)

        if cancel:
            ui_state.toggle_delete_confirmation(False)
            st.rerun()

        if confirm:
            ok = db_delete_note_permanently(
                conn, note.codigo, add_tombstone=add_tombstone, reason=reason or "deleted_in_app"
            )
            reload_from_db_and_reindex(conn, ui_state)
            ui_state.set_selected_code(None)
            ui_state.set_pinned_code(None)
            ui_state.toggle_delete_confirmation(False)
            ui_state.clear_table_selection()

            if ok:
                st.success("Anotação excluída do banco.")
            else:
                st.warning("Nenhuma anotação foi excluída.")
            st.rerun()


def render_tombstone_panel(conn) -> None:
    st.subheader("Tombstones (códigos bloqueados)")
    tombs = db_list_tombstones(conn)
    if not tombs:
        st.info("Nenhum tombstone registrado.")
        return

    selected = st.selectbox("Escolha um tombstone para remover", tombs)
    if st.button("Remover tombstone"):
        removed = db_remove_tombstone(conn, selected)
        if removed:
            st.success("Tombstone removido.")
            st.rerun()
        else:
            st.warning("Não foi possível remover o tombstone.")


def main() -> None:
    ui_state = UIState()
    ui_state.ensure_defaults(get_db_path())

    conn = db_connect(ui_state.session.db_path)
    db_init(conn)

    if not ui_state.session.notas:
        reload_from_db_and_reindex(conn, ui_state)

    st.title("📘 Sistema de Anotações da Tese (Persistente no SQLite)")

    sidebar_state = render_sidebar(conn, ui_state)

    filtered_notes = apply_filters(
        ui_state.session.notas,
        sidebar_state["sel_cats"],
        sidebar_state["sel_secs"],
        sidebar_state["sel_fonts"],
    )

    results = semantic_search(
        notas=filtered_notes,
        query=sidebar_state["query"],
        tfidf_index=ui_state.session.tfidf_index,
        min_score=float(sidebar_state["min_score"]),
    )

    st.write(f"### Resultados encontrados: {len(results)}")

    selected_idx = render_results_table(results)
    render_navigation(results, selected_idx, ui_state)
    render_reader(results, ui_state)

    if ui_state.session.create_open:
        render_create_note(conn, ui_state)

    if ui_state.session.editor_open and ui_state.session.selected_code:
        render_edit_note(conn, ui_state)

    if ui_state.session.delete_confirm_open and ui_state.session.selected_code:
        render_delete_confirmation(conn, ui_state)

    st.divider()
    render_tombstone_panel(conn)


if __name__ == "__main__":
    main()
