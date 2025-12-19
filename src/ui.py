from __future__ import annotations

import streamlit as st


def inject_css(path: str) -> None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass


def codebox(text: str) -> None:
    st.markdown(f'<div class="codebox"><pre>{escape_html(text)}</pre></div>', unsafe_allow_html=True)


def escape_html(s: str) -> str:
    return (
        (s or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
