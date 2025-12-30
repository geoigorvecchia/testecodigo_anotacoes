from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import streamlit as st

from .models import norm_code


@dataclass
class UIState:
    session: Any = st.session_state

    def ensure_defaults(self, db_path: str) -> None:
        defaults = {
            "db_path": db_path,
            "notas": [],
            "tfidf_index": None,
            "imported_files": set(),
            "selected_code": None,
            "pinned_code": None,
            "nav_lock": False,
            "editor_open": False,
            "create_open": False,
            "delete_confirm_open": False,
            "last_loaded_at": None,
            "show_tombs": False,
            "admin_open": False,
        }
        for key, value in defaults.items():
            if key not in self.session:
                self.session[key] = value

    def clear_table_selection(self) -> None:
        if "results_table" in self.session:
            try:
                self.session["results_table"].setdefault("selection", {})
                self.session["results_table"]["selection"]["rows"] = []
            except Exception:
                self.session.pop("results_table", None)

    def set_selected_code(self, code: Optional[str]) -> None:
        self.session.selected_code = norm_code(code or "") if code else None

    def set_pinned_code(self, code: Optional[str]) -> None:
        self.session.pinned_code = norm_code(code or "") if code else None

    def toggle_creator(self, open_: bool) -> None:
        self.session.create_open = open_
        if open_:
            self.session.editor_open = False

    def toggle_editor(self, open_: bool) -> None:
        self.session.editor_open = open_
        if open_:
            self.session.create_open = False

    def toggle_delete_confirmation(self, open_: bool) -> None:
        self.session.delete_confirm_open = open_

    def set_nav_lock(self, value: bool) -> None:
        self.session.nav_lock = value
