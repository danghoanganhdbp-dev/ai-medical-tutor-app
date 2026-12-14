"""Minimalism & Swiss Style Design System (Claude / Linear-inspired) for AI Medical Tutor V2.0."""

from __future__ import annotations

import html
import streamlit as st


def inject_pro_theme() -> None:
    """Inject restrained, high-contrast Minimalist Charcoal CSS with zero gradients or neon glows."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg: #0D0E11;
            --bg-sidebar: #0A0B0E;
            --surface: #14161B;
            --surface-hover: #1B1E25;
            --border: rgba(255, 255, 255, 0.08);
            --border-strong: rgba(255, 255, 255, 0.14);
            --text: #ECEEF2;
            --text-secondary: #9AA1AE;
            --text-muted: #666D7A;
            --accent: #E4E4E7;
            --accent-ink: #09090B;
            --font-sans: 'Inter', 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'JetBrains Mono', monospace;
        }

        html, body, [class*="css"] {
            font-family: var(--font-sans);
            color: var(--text);
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background-color: var(--bg);
        }

        /* Centered breathable reading canvas */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3rem;
            max-width: 980px;
        }

        /* Sidebar (Linear-inspired minimal hairline) */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.15rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.42rem 0.65rem;
            border-radius: 7px;
            font-size: 0.9rem;
            color: var(--text-secondary);
            transition: background-color 140ms ease, color 140ms ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: var(--surface);
            color: var(--text);
        }

        /* Hairline KPI & Cards */
        div[data-testid="stMetric"] {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetric"] label {
            color: var(--text-secondary) !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em !important;
            color: var(--text) !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--surface);
            border-color: var(--border-strong) !important;
            border-radius: 12px !important;
        }

        /* Claude-like Chat Typography & Bubbles */
        div[data-testid="stChatMessage"] {
            background-color: transparent;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.4rem;
        }
        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background-color: var(--surface);
            border: 1px solid var(--border);
        }
        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li {
            font-size: 0.97rem;
            line-height: 1.65;
            color: #D8DCE4;
        }
        div[data-testid="stChatMessage"] h1,
        div[data-testid="stChatMessage"] h2,
        div[data-testid="stChatMessage"] h3,
        div[data-testid="stChatMessage"] h4 {
            color: var(--text);
            letter-spacing: -0.015em;
            font-weight: 600;
        }

        /* Clean Hairline Tables */
        div[data-testid="stChatMessage"] table {
            width: 100%;
            border-collapse: collapse;
            margin: 0.8rem 0;
            font-size: 0.9rem;
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }
        div[data-testid="stChatMessage"] th {
            background-color: var(--surface);
            color: var(--text-secondary);
            font-weight: 500;
            text-align: left;
            padding: 0.55rem 0.75rem;
            border-bottom: 1px solid var(--border);
        }
        div[data-testid="stChatMessage"] td {
            padding: 0.55rem 0.75rem;
            border-bottom: 1px solid var(--border);
            color: var(--text);
        }

        /* Restrained Ghost & Monochrome Primary Buttons */
        .stButton > button,
        div[data-testid="stPopover"] > button {
            min-height: 38px;
            border-radius: 8px;
            border: 1px solid var(--border);
            background-color: transparent;
            color: var(--text-secondary);
            font-size: 0.86rem;
            font-weight: 500;
            transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease;
            cursor: pointer;
        }
        .stButton > button:hover,
        div[data-testid="stPopover"] > button:hover {
            background-color: var(--surface);
            border-color: var(--border-strong);
            color: var(--text);
        }
        .stButton > button[kind="primary"] {
            background-color: var(--accent);
            border-color: var(--accent);
            color: var(--accent-ink);
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #FFFFFF;
            border-color: #FFFFFF;
            color: var(--accent-ink);
        }

        /* Clean Segmented Radio Switch */
        div[role="radiogroup"][aria-orientation="horizontal"] {
            gap: 0.35rem;
        }

        /* Visible focus ring */
        button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
            outline: 1.5px solid var(--accent) !important;
            outline-offset: 2px !important;
        }

        /* Minimal Header (Hairline bottom border, zero gradient) */
        .amt-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0 0 0.85rem 0;
            margin-bottom: 1rem;
            border-bottom: 1px solid var(--border);
        }
        .amt-header-title {
            font-size: 1.3rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--text);
            margin: 0;
        }
        .amt-header-sub {
            font-size: 0.85rem;
            color: var(--text-secondary);
            margin: 0.2rem 0 0 0;
        }
        .amt-badge {
            font-family: var(--font-mono);
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.6rem;
            border-radius: 6px;
            font-size: 0.74rem;
            font-weight: 500;
            background-color: var(--surface);
            color: var(--text-secondary);
            border: 1px solid var(--border);
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.75rem;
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
    """Render a minimal Swiss-style hairline page header."""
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
