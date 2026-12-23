"""Shared Streamlit UI helpers (theme and small components)."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    """Apply a simple premium dark navy + cyan theme using CSS."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #071a2f 0%, #0b223d 100%);
            color: #e6f2ff;
        }
        [data-testid="stSidebar"] {
            background-color: #08182b;
            border-right: 1px solid #163b5c;
        }
        .civic-card {
            background: #102a45;
            border: 1px solid #1e4f78;
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.15);
            margin-bottom: 12px;
        }
        .civic-title {
            color: #7ee7ff;
            font-size: 0.9rem;
            margin-bottom: 4px;
        }
        .civic-value {
            color: #ffffff;
            font-size: 1.8rem;
            font-weight: 700;
        }
        .civic-note {
            color: #a9c7df;
            font-size: 0.9rem;
        }
        .stButton>button {
            background: linear-gradient(90deg, #00bcd4 0%, #19d3e6 100%);
            color: #042033;
            border: none;
            border-radius: 8px;
            font-weight: 700;
        }
        .stButton>button:hover {
            filter: brightness(1.05);
            color: #042033;
        }
        /* Improve input contrast on dark theme */
        .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
            background-color: #0f2943 !important;
            color: #e6f2ff !important;
            border-color: #1e4f78 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(title: str, value: str | int, note: str = "") -> None:
    """Render a simple metric card."""
    st.markdown(
        f"""
        <div class="civic-card">
            <div class="civic-title">{title}</div>
            <div class="civic-value">{value}</div>
            <div class="civic-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str) -> None:
    """Render page title and subtitle."""
    st.markdown(f"# {title}")
    st.markdown(f"<p class='civic-note'>{subtitle}</p>", unsafe_allow_html=True)
