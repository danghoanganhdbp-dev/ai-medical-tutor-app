"""UI/UX Pro Max — Dark Clinical Slate Design System for AI Medical Tutor V2.0."""

from __future__ import annotations

import html
import streamlit as st


def inject_pro_theme() -> None:
    """Inject cohesive Dark Clinical Slate typography, spacing, cards, and responsive chat styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Noto+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #0F172A;
            --bg-sidebar: #0B1220;
            --bg-card: #1E293B;
            --bg-card-hover: #253349;
            --border-subtle: #334155;
            --accent-teal: #0891B2;
            --accent-cyan: #22D3EE;
            --accent-green: #16A34A;
            --text-primary: #F1F5F9;
            --text-muted: #94A3B8;
        }

        html, body, [class*="css"] {
            font-family: 'Figtree', 'Noto Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-canvas);
        }

        /* Clean layout spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.45rem 0.65rem;
            border-radius: 8px;
            transition: background-color 160ms ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: var(--bg-card);
        }

        /* Elevated KPI & Bordered Cards */
        div[data-testid="stMetric"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            transition: border-color 180ms ease, transform 180ms ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: var(--accent-teal);
        }
        div[data-testid="stMetric"] label {
            color: var(--text-muted) !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            font-weight: 700 !important;
            color: var(--text-primary) !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: rgba(30, 41, 59, 0.72);
            border-color: var(--border-subtle) !important;
            border-radius: 14px !important;
        }

        /* ChatGPT / Claude-inspired Message Styling */
        div[data-testid="stChatMessage"] {
            background-color: transparent;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.5rem;
        }
        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
        }
        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li {
            font-size: 1rem;
            line-height: 1.65;
            color: var(--text-primary);
        }

        /* Tables inside chat & progress */
        div[data-testid="stChatMessage"] table {
            width: 100%;
            border-collapse: collapse;
            margin: 0.75rem 0;
            border-radius: 8px;
            overflow: hidden;
        }
        div[data-testid="stChatMessage"] th {
            background-color: #162235;
            color: var(--accent-cyan);
            text-align: left;
            padding: 0.55rem 0.75rem;
            border: 1px solid var(--border-subtle);
        }
        div[data-testid="stChatMessage"] td {
            padding: 0.5rem 0.75rem;
            border: 1px solid var(--border-subtle);
        }

        /* Touch-friendly & crisp buttons */
        .stButton > button,
        div[data-testid="stPopover"] > button {
            min-height: 40px;
            border-radius: 10px;
            border: 1px solid var(--border-subtle);
            font-weight: 500;
            transition: all 160ms ease;
            cursor: pointer;
        }
        .stButton > button:hover,
        div[data-testid="stPopover"] > button:hover {
            border-color: var(--accent-cyan);
            background-color: var(--bg-card-hover);
        }
        .stButton > button[kind="primary"] {
            background-color: var(--accent-teal);
            border-color: var(--accent-teal);
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #0E7490;
            border-color: var(--accent-cyan);
        }

        /* Visible focus ring for keyboard navigation */
        button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
            outline: 2px solid var(--accent-cyan) !important;
            outline-offset: 2px !important;
        }

        /* Custom Brand Header */
        .amt-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0.85rem 1.15rem;
            margin-bottom: 1rem;
            background: linear-gradient(135deg, rgba(8, 145, 178, 0.14), rgba(30, 41, 59, 0.85));
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
        }
        .amt-header-title {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: var(--text-primary);
            margin: 0;
        }
        .amt-header-sub {
            font-size: 0.88rem;
            color: var(--text-muted);
            margin: 0.15rem 0 0 0;
        }
        .amt-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: rgba(8, 145, 178, 0.22);
            color: var(--accent-cyan);
            border: 1px solid rgba(34, 211, 238, 0.35);
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.85rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .amt-header-title {
                font-size: 1.12rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(title: str, subtitle: str = "", badge: str = "") -> None:
    """Render a clean, developer-grade clinical header card."""
    safe_title = html.escape(title)
    safe_sub = f'<p class="amt-header-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    safe_badge = f'<span class="amt-badge">{html.escape(badge)}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="amt-header">
            <div>
                <h1 class="amt-header-title">{safe_title}</h1>
                {safe_sub}
            </div>
            {safe_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )
