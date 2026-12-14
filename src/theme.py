"""Claude / Linear Dark Minimalist Design System for AI Medical Tutor."""

from __future__ import annotations

import html
import streamlit as st


def inject_pro_theme() -> None:
    """Inject restrained Claude / Linear dark CSS with Be Vietnam Pro + Noto Sans typography."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Noto+Sans:wght@400;500;600&display=swap');

        :root {
            --bg: #111215;
            --bg-sidebar: #0C0D10;
            --surface: #17181D;
            --surface-hover: #1E2028;
            --border: rgba(255, 255, 255, 0.08);
            --border-strong: rgba(255, 255, 255, 0.15);
            --text: #F1F3F5;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
            --accent: #F4F4F5;
            --accent-ink: #09090B;
            --info: #38BDF8;
            --font-heading: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-body: 'Noto Sans', 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'JetBrains Mono', monospace;
        }

        html, body, [class*="css"] {
            font-family: var(--font-body);
            color: var(--text);
            -webkit-font-smoothing: antialiased;
        }

        h1, h2, h3, h4, .stButton > button, a[data-testid="stLinkButton"] {
            font-family: var(--font-heading) !important;
        }

        .stApp {
            background-color: var(--bg);
        }

        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(17, 18, 21, 0.72);
            backdrop-filter: blur(8px);
        }

        /* Breathable centered reading canvas */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3.5rem;
            max-width: 860px;
        }

        /* Minimal sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border);
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.2rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 0.5rem 0.75rem;
            border-radius: 8px;
            font-family: var(--font-heading);
            font-size: 0.92rem;
            font-weight: 500;
            color: var(--text-secondary);
            transition: background-color 140ms ease, color 140ms ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: var(--surface);
            color: var(--text);
        }
        section[data-testid="stSidebar"] .stRadio label[data-checked="true"],
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) {
            background-color: var(--surface-hover);
            color: var(--text);
        }

        /* Restrained KPI cards */
        div[data-testid="stMetric"] {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
        }
        div[data-testid="stMetric"] label {
            color: var(--text-secondary) !important;
            font-family: var(--font-heading) !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            font-family: var(--font-mono) !important;
            font-size: 1.15rem !important;
            font-weight: 500 !important;
            letter-spacing: -0.02em !important;
            color: var(--text) !important;
        }

        /* Flat clean card containers (avoid heavy nested glow) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            padding: 0.25rem;
        }

        /* Clean Expander */
        div[data-testid="stExpander"] {
            background-color: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
        }

        /* Clean Tabs */
        button[data-baseweb="tab"] {
            font-family: var(--font-heading) !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: var(--text-secondary) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--text) !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: var(--accent) !important;
        }

        /* Claude-like chat reading typography */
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
            font-size: 15.5px;
            line-height: 1.65;
            color: #E2E6ED;
        }
        div[data-testid="stChatMessage"] h1,
        div[data-testid="stChatMessage"] h2,
        div[data-testid="stChatMessage"] h3 {
            color: var(--text);
            letter-spacing: -0.015em;
            font-weight: 600;
        }

        /* Clean tables */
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

        /* Unified 42px Buttons & Link Buttons (44px on mobile touch) */
        .stButton > button,
        a[data-testid="stLinkButton"],
        div[data-testid="stPopover"] > button {
            min-height: 42px;
            border-radius: 8px !important;
            border: 1px solid var(--border-strong) !important;
            background-color: #181A20 !important;
            color: var(--text) !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
            cursor: pointer;
        }
        .stButton > button:hover,
        a[data-testid="stLinkButton"]:hover,
        div[data-testid="stPopover"] > button:hover {
            background-color: var(--surface-hover) !important;
            border-color: rgba(255, 255, 255, 0.28) !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"] {
            background-color: var(--accent) !important;
            border-color: var(--accent) !important;
            color: var(--accent-ink) !important;
            font-weight: 600 !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #FFFFFF !important;
            border-color: #FFFFFF !important;
            color: var(--accent-ink) !important;
        }

        /* Visible focus ring */
        button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
            outline: 1.5px solid var(--info) !important;
            outline-offset: 2px !important;
        }

        /* High-contrast multiselect tags & BaseWeb dropdowns (never white-on-white) */
        span[data-baseweb="tag"] {
            background-color: #262933 !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            color: #F1F3F5 !important;
            border-radius: 6px !important;
        }
        span[data-baseweb="tag"] span,
        span[data-baseweb="tag"] svg {
            color: #F1F3F5 !important;
            fill: #F1F3F5 !important;
        }
        div[data-baseweb="popover"] ul[role="listbox"] {
            background-color: #17181D !important;
            border: 1px solid var(--border-strong) !important;
        }
        div[data-baseweb="popover"] li[role="option"] {
            color: var(--text) !important;
        }
        div[data-baseweb="popover"] li[role="option"]:hover {
            background-color: var(--surface-hover) !important;
        }

        /* Minimal Hairline Page Header */
        .amt-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0 0 0.9rem 0;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid var(--border);
        }
        .amt-header-title {
            font-family: var(--font-heading);
            font-size: 1.35rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--text);
            margin: 0;
        }
        .amt-header-sub {
            font-family: var(--font-body);
            font-size: 0.86rem;
            color: var(--text-secondary);
            margin: 0.25rem 0 0 0;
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
            color: var(--info);
            border: 1px solid var(--border);
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.85rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .amt-header-title {
                font-size: 1.14rem;
            }
            .stButton > button,
            a[data-testid="stLinkButton"],
            div[data-testid="stPopover"] > button {
                min-height: 44px;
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
    """Render a minimal Claude/Linear hairline page header."""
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
