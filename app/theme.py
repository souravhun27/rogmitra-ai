"""Visual theme of the RogMitra.AI web app: dark / light palettes, CSS and small HTML components.

Streamlit has no runtime theme switch, so the look is produced here: ``inject_css(mode)`` writes one
style block (CSS variables for the palette + overrides for Streamlit widgets) and the ``*_html``
helpers build the card-style markup used by every page. All helpers return single-line HTML strings
(no blank lines or indentation) because Markdown would otherwise treat indented lines as code.
"""
from __future__ import annotations

import html
import math
import urllib.parse
from typing import Iterable, Sequence

import streamlit as st

# --------------------------------------------------------------------------- #
# Palettes (every colour used by the app comes from one of these two dicts)
# --------------------------------------------------------------------------- #
PALETTES: dict[str, dict[str, str]] = {
    # Apple-style neutrals (near-black / soft grey surfaces, hairline borders, soft shadows) with the
    # RogMitra orange kept as the single accent colour, so the brand stays recognisable.
    "dark": {
        "bg": "#000000",
        "bg_glow": "radial-gradient(1100px 520px at 50% -12%, rgba(242,120,58,.16), transparent 62%)",
        "side": "rgba(22,22,23,.78)",
        "card": "#161617",
        "card2": "#232325",
        "input": "#0f0f10",
        "border": "rgba(255,255,255,.08)",
        "border2": "rgba(255,255,255,.15)",
        "text": "#f5f5f7",
        "muted": "#a1a1a6",
        "faint": "#6e6e73",
        "accent": "#f2783a",
        "accent2": "#e0571f",
        "accent_soft": "rgba(242,120,58,.14)",
        "good": "#30d158",
        "good_soft": "rgba(48,209,88,.13)",
        "bad": "#ff453a",
        "bad_soft": "rgba(255,69,58,.13)",
        "warn": "#ffd60a",
        "warn_soft": "rgba(255,214,10,.10)",
        "track": "rgba(255,255,255,.09)",
        "shadow": "0 0 0 1px rgba(255,255,255,.03), 0 20px 40px rgba(0,0,0,.45)",
        "shadow_hover": "0 0 0 1px rgba(255,255,255,.06), 0 24px 48px rgba(0,0,0,.55)",
        "hero_glow": "rgba(242,120,58,.30)",
    },
    "light": {
        "bg": "#f5f5f7",
        "bg_glow": "radial-gradient(1100px 520px at 50% -12%, rgba(242,120,58,.10), transparent 62%)",
        "side": "rgba(251,251,253,.80)",
        "card": "#ffffff",
        "card2": "#e8e8ed",
        "input": "#ffffff",
        "border": "rgba(0,0,0,.07)",
        "border2": "rgba(0,0,0,.14)",
        "text": "#1d1d1f",
        "muted": "#6e6e73",
        "faint": "#86868b",
        "accent": "#e0622a",
        "accent2": "#c94d17",
        "accent_soft": "rgba(224,98,42,.10)",
        "good": "#248a3d",
        "good_soft": "rgba(36,138,61,.10)",
        "bad": "#d70015",
        "bad_soft": "rgba(215,0,21,.08)",
        "warn": "#b25000",
        "warn_soft": "rgba(255,159,10,.12)",
        "track": "rgba(0,0,0,.07)",
        "shadow": "0 2px 6px rgba(0,0,0,.03), 0 12px 32px rgba(0,0,0,.06)",
        "shadow_hover": "0 4px 10px rgba(0,0,0,.05), 0 18px 40px rgba(0,0,0,.09)",
        "hero_glow": "rgba(242,120,58,.22)",
    },
}

NAV = [
    ("check", "Home.py", "Check Symptoms", ":material/monitor_heart:"),
    ("results", "pages/2_Results.py", "Results", ":material/fact_check:"),
    ("performance", "pages/3_Model_Performance.py", "Model Performance", ":material/bar_chart:"),
    ("about", "pages/4_About.py", "About", ":material/info:"),
]

# --------------------------------------------------------------------------- #
# Inline SVG icons (24x24, stroke = currentColor)
# --------------------------------------------------------------------------- #
_ICON_PATHS = {
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "pulse": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "check-circle": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "alert": '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3Z"/><path d="M12 9v4M12 17h.01"/>',
    "doc": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5z"/><path d="M14 2v6h6M8 13h8M8 17h8"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.5 19 2c1 2 2 4.2 2 8 0 5.5-4.8 10-10 10z"/><path d="M2 21c0-3 1.9-5.4 5.1-6.9"/>',
    "bars": '<path d="M3 3v18h18"/><path d="M7 16v-5M12 16V6M17 16v-8"/>',
    "bulb": '<path d="M9 18h6M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.3h6c0-1 .4-1.8 1-2.3A7 7 0 0 0 12 2z"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/>',
    "refresh": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "star": '<path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z"/>',
    "db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
    "scale": '<path d="M12 3v18M5 21h14M5 7h14"/><path d="m5 7-3 7a3 3 0 0 0 6 0zM19 7l-3 7a3 3 0 0 0 6 0z"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "flow": '<rect x="3" y="3" width="6" height="6" rx="1"/><rect x="15" y="15" width="6" height="6" rx="1"/><path d="M9 6h4a2 2 0 0 1 2 2v7"/>',
    "caduceus": '<path d="M12 3v18"/><path d="M12 6.5C10 5 7 5.2 4.5 6c1.6 1.7 4.4 2.1 7.5 1.6M12 6.5c2-1.5 5-1.3 7.5-.5-1.6 1.7-4.4 2.1-7.5 1.6"/>'
                '<path d="M12 9.5c-3.2.8-3.2 3.1 0 3.9s3.2 3.1 0 3.9M12 9.5c3.2.8 3.2 3.1 0 3.9s-3.2 3.1 0 3.9"/><circle cx="12" cy="2.6" r=".9"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/>',
}


def icon(name: str, size: int = 18, cls: str = "") -> str:
    """Inline stroke icon (inherits the surrounding text colour)."""
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    return (f'<svg class="edx-ico {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')


def esc(text: object) -> str:
    """HTML-escape any value."""
    return html.escape(str(text), quote=True)


# --------------------------------------------------------------------------- #
# Artwork: hero banner (dusk mountains, sun, caduceus) and body silhouette
# --------------------------------------------------------------------------- #
_HERO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 320' preserveAspectRatio='xMaxYMid slice'>"
    "<defs><linearGradient id='s' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#1a1316'/>"
    "<stop offset='.5' stop-color='#47261f'/><stop offset='1' stop-color='#c35f2c'/></linearGradient>"
    "<radialGradient id='g' cx='.5' cy='.5' r='.5'><stop offset='0' stop-color='#ffb36b' stop-opacity='.95'/>"
    "<stop offset='1' stop-color='#ff7a2f' stop-opacity='0'/></radialGradient></defs>"
    "<rect width='1200' height='320' fill='url(#s)'/>"
    "<circle cx='1030' cy='235' r='150' fill='url(#g)'/><circle cx='1030' cy='235' r='40' fill='#ffd9a5'/>"
    "<polygon points='420,320 640,200 760,250 880,175 1000,255 1100,185 1200,250 1200,320' fill='#3a1f1d'/>"
    "<polygon points='380,320 560,215 660,262 780,200 900,270 1030,215 1200,290 1200,320' fill='#251516'/>"
    "<polygon points='0,320 0,285 140,250 260,285 420,240 600,300 760,270 900,305 1200,285 1200,320' fill='#170e0f'/>"
    "<g fill='none' stroke='#efe3d6' stroke-linecap='round' stroke-width='5' opacity='.95'>"
    "<path d='M1010 28 V262'/>"
    "<path d='M1010 62 C960 40 928 52 906 40 C920 70 960 76 1010 74'/>"
    "<path d='M1010 62 C1060 40 1092 52 1114 40 C1100 70 1060 76 1010 74'/>"
    "<path d='M1010 96 C960 112 960 140 1010 152 C1060 164 1060 192 1010 206' stroke-width='4'/>"
    "<path d='M1010 96 C1060 112 1060 140 1010 152 C960 164 960 192 1010 206' stroke-width='4'/></g>"
    "<circle cx='1010' cy='24' r='9' fill='#efe3d6'/></svg>"
)
HERO_URI = "url(\"data:image/svg+xml;utf8," + urllib.parse.quote(_HERO_SVG, safe="/:=,;'() ") + "\")"

_MOUNTAINS_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 160' preserveAspectRatio='xMidYMax slice'>"
    "<polygon points='0,160 0,110 60,70 100,100 150,50 210,105 255,75 300,110 300,160' fill='#7a3a24' fill-opacity='.35'/>"
    "<polygon points='0,160 0,130 70,100 130,128 190,92 250,125 300,105 300,160' fill='#0f0909' fill-opacity='.65'/></svg>"
)
MOUNTAINS_URI = "url(\"data:image/svg+xml;utf8," + urllib.parse.quote(_MOUNTAINS_SVG, safe="/:=,;'() ") + "\")"


def body_svg() -> str:
    """Human silhouette with glowing lungs (decorative, shown beside the symptom form)."""
    return (
        '<svg class="edx-body" viewBox="0 0 180 260" xmlns="http://www.w3.org/2000/svg">'
        '<defs><radialGradient id="lg" cx=".5" cy=".4" r=".7"><stop offset="0" stop-color="#ffb06a"/>'
        '<stop offset="1" stop-color="#d4501f"/></radialGradient>'
        '<radialGradient id="gl" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#ec7a3c" stop-opacity=".45"/>'
        '<stop offset="1" stop-color="#ec7a3c" stop-opacity="0"/></radialGradient></defs>'
        '<circle cx="90" cy="118" r="86" fill="url(#gl)"/>'
        '<g fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" opacity=".75">'
        '<circle cx="90" cy="34" r="19"/><path d="M82 52v12M98 52v12"/>'
        '<path d="M82 64C54 68 40 78 38 104L34 170M98 64c28 4 42 14 44 40l4 66"/>'
        '<path d="M60 150c-2 30-4 60-2 96M120 150c2 30 4 60 2 96M60 150h60"/></g>'
        '<path d="M84 84c-6-4-16 2-22 18-6 16-8 34-4 44 3 7 12 6 20 0 7-5 8-14 8-26z" fill="url(#lg)" opacity=".92"/>'
        '<path d="M96 84c6-4 16 2 22 18 6 16 8 34 4 44-3 7-12 6-20 0-7-5-8-14-8-26z" fill="url(#lg)" opacity=".92"/>'
        '<g stroke="#ffe3c4" stroke-width="1.6" fill="none" stroke-linecap="round" opacity=".85">'
        '<path d="M90 62v28M90 90c-6 4-10 8-14 14M90 90c6 4 10 8 14 14M76 104l-6 10M104 104l6 10"/></g></svg>'
    )


# --------------------------------------------------------------------------- #
# CSS
# --------------------------------------------------------------------------- #
_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700;800&display=swap');
:root{__VARS__;--sans:-apple-system,BlinkMacSystemFont,'SF Pro Display','SF Pro Text',Inter,'Segoe UI',system-ui,sans-serif;--serif:Fraunces,Georgia,'Times New Roman',serif;--radius:22px;--ease:cubic-bezier(.25,.1,.25,1);}
html, body, .stApp, [data-testid="stAppViewContainer"]{font-family:var(--sans);color:var(--text);-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;}
.stApp{background:var(--bg_glow), var(--bg) !important;background-attachment:fixed !important;}
[data-testid="stHeader"]{background:transparent !important;}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer{display:none !important;}
.block-container, [data-testid="stMainBlockContainer"]{padding-top:2rem !important;padding-bottom:4rem !important;max-width:1280px;}
h1,h2,h3,h4{font-family:var(--sans) !important;color:var(--text) !important;letter-spacing:-.022em;font-weight:700 !important;}
.stMarkdown p, .stMarkdown li, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li{color:var(--text);}
[data-testid="stCaptionContainer"], .stCaption, small{color:var(--muted) !important;}
a{color:var(--accent) !important;text-decoration:none;}
a:hover{text-decoration:underline;}
hr{border-color:var(--border) !important;}

/* ---------- sidebar: frosted glass ---------- */
section[data-testid="stSidebar"]{background:var(--side) !important;-webkit-backdrop-filter:saturate(180%) blur(20px);backdrop-filter:saturate(180%) blur(20px);border-right:1px solid var(--border);width:264px !important;min-width:264px !important;max-width:264px !important;}
section[data-testid="stSidebar"] > div{background:transparent !important;}
[data-testid="stSidebarNav"]{display:none !important;}
[data-testid="stSidebarHeader"]{padding-bottom:0 !important;min-height:2.2rem;}
[data-testid="stSidebarUserContent"]{padding-top:.4rem !important;padding-left:1rem;padding-right:1rem;}
section[data-testid="stSidebar"] *{color:var(--text);}
.edx-brand{display:flex;align-items:center;gap:10px;margin:0 0 1.6rem .2rem;}
.edx-logo{width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent2));}
.edx-logo .edx-ico{stroke:#fff;}
.edx-brandname{font-family:var(--serif);font-size:1.4rem;font-weight:600;color:var(--text);letter-spacing:-.01em;}
.edx-brandname b{color:var(--accent);font-weight:700;}
[class*="st-key-nav_"] a{display:flex !important;align-items:center;gap:.7rem;padding:.55rem .85rem !important;border-radius:10px !important;color:var(--muted) !important;text-decoration:none !important;font-weight:500;font-size:.95rem;transition:background .2s var(--ease), color .2s var(--ease);}
[class*="st-key-nav_"] a:hover{background:var(--card2) !important;color:var(--text) !important;text-decoration:none !important;}
[class*="st-key-nav_"] a *{color:inherit !important;}
[class*="st-key-nav_"]{margin-bottom:-.45rem;}
.edx-sidenote{margin-top:1.4rem;padding:.8rem .9rem;border-radius:14px;background:var(--card2);font-size:.76rem;line-height:1.4;color:var(--muted);}
.edx-sidenote b{color:var(--text);}
.st-key-themebar{position:fixed;bottom:18px;left:16px;width:230px;z-index:5;}
.st-key-themebar [data-testid="stHorizontalBlock"]{gap:0 !important;background:var(--card2);border-radius:999px;padding:3px;flex-wrap:nowrap !important;}
.st-key-themebar [data-testid="stColumn"], .st-key-themebar [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;}
.st-key-themebar button{border-radius:999px !important;min-height:32px !important;padding:.1rem .5rem !important;font-size:.82rem !important;border:0 !important;background:transparent !important;box-shadow:none !important;color:var(--muted) !important;transform:none !important;}
.st-key-themebar button[data-testid="stBaseButton-primary"]{background:var(--card) !important;box-shadow:0 1px 4px rgba(0,0,0,.18) !important;filter:none !important;}
.st-key-themebar button[data-testid="stBaseButton-primary"] p{color:var(--text) !important;font-weight:600;}
.st-key-themebar button[data-testid="stBaseButton-secondary"] p{color:var(--muted) !important;font-size:.82rem !important;}

/* ---------- cards (st.container(key="card_...")) and html cards ---------- */
[class*="st-key-card"], .edx-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:1.5rem 1.7rem;box-shadow:var(--shadow);transition:box-shadow .3s var(--ease);}
[class*="st-key-card"]{gap:.8rem;box-sizing:border-box !important;width:100% !important;}
[class*="st-key-card"] > div, [class*="st-key-card"] > [data-testid="stElementContainer"], [class*="st-key-card"] [data-testid="stMarkdown"], [class*="st-key-card"] [data-testid="stMarkdownContainer"]{width:100% !important;max-width:100% !important;}
.edx-pagehead h1, .edx-hero h1, .edx-card h3, .edx-sec h4, .edx-emergency h2{padding:0 !important;}
.edx-card{margin-bottom:1.1rem;}
.edx-card h3, .edx-ctitle{font-family:var(--sans) !important;font-size:1.06rem !important;font-weight:650 !important;margin:0 0 .85rem 0 !important;display:flex;align-items:center;gap:.55rem;color:var(--text) !important;letter-spacing:-.01em;}
.edx-ctitle .edx-ico, .edx-card h3 .edx-ico{color:var(--accent);}
.edx-sub{color:var(--muted);font-size:.9rem;margin:-.45rem 0 .8rem 0;line-height:1.45;}
.edx-ico{flex:none;vertical-align:-3px;}

/* ---------- hero (Apple-style: centred, big type, one warm glow) ---------- */
.edx-hero{position:relative;overflow:hidden;text-align:center;border-radius:28px;border:1px solid var(--border);padding:3.4rem 2rem 2.8rem;margin-bottom:1.6rem;background:radial-gradient(620px 260px at 50% 118%, var(--hero_glow), transparent 70%), var(--card);box-shadow:var(--shadow);}
.edx-mark{display:inline-grid;place-items:center;width:58px;height:58px;border-radius:16px;margin-bottom:1rem;color:#fff;background:linear-gradient(135deg,#ff9a5a,var(--accent2));box-shadow:0 10px 30px var(--hero_glow);}
.edx-eyebrow{font-size:.95rem;font-weight:600;color:var(--accent);letter-spacing:.01em;margin-bottom:.35rem;}
.edx-hero h1{font-family:var(--serif) !important;font-size:clamp(2.8rem,6.2vw,4.8rem) !important;line-height:1.02 !important;font-weight:650 !important;margin:0 0 .7rem 0 !important;letter-spacing:-.025em;color:var(--text) !important;}
.edx-hero h1 b{background:linear-gradient(90deg,#ff9a5a,var(--accent2));-webkit-background-clip:text;background-clip:text;color:transparent;}
.edx-hero p{font-size:clamp(1.15rem,2.1vw,1.6rem);line-height:1.25;font-weight:600;letter-spacing:-.015em;color:var(--text) !important;margin:0 auto 1.6rem auto;max-width:640px;}
.edx-hero p span{color:var(--muted);}
.edx-chips{display:flex;flex-wrap:wrap;gap:.5rem 1.4rem;justify-content:center;}
.edx-chip{display:inline-flex;align-items:center;gap:.35rem;color:var(--muted);font-size:.9rem;font-weight:500;}
.edx-chip .edx-ico{color:var(--accent);}
.edx-pagehead{margin-bottom:.4rem;}
.edx-pagehead h1{font-size:clamp(2rem,3.6vw,2.9rem) !important;margin:0 !important;line-height:1.08;letter-spacing:-.028em;}
.edx-pagehead p{color:var(--muted);margin:.45rem 0 .3rem 0;font-size:1.05rem;}

/* ---------- check-symptoms panel ---------- */
.edx-checklist{list-style:none;margin:.6rem 0 0 0;padding:0;}
.edx-checklist li{display:flex;align-items:center;gap:.6rem;padding:.45rem 0;font-size:.92rem;color:var(--text);border-bottom:1px solid var(--border);}
.edx-checklist li:last-child{border-bottom:0;}
.edx-checklist li .edx-ico{color:var(--accent);}
.edx-bodywrap{display:flex;justify-content:center;color:var(--faint);padding-top:.2rem;}
.edx-body{width:140px;height:auto;}

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p, label p{color:var(--text) !important;font-size:.9rem !important;font-weight:500;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], textarea, input{background:var(--input) !important;color:var(--text) !important;border-color:var(--border2) !important;border-radius:12px !important;}
[data-baseweb="textarea"], [data-baseweb="input"], [data-testid="stNumberInputContainer"], [data-testid="stTextAreaRootElement"], [data-testid="stMultiSelect"] [role="group"], [data-testid="stSelectbox"] [role="group"]{background:var(--input) !important;border:1px solid var(--border2) !important;border-radius:12px !important;transition:border-color .2s var(--ease), box-shadow .2s var(--ease);}
[data-baseweb="select"] > div{min-height:50px;}
[data-testid="stSpinner"], [data-testid="stSpinner"] > div{background:transparent !important;color:var(--muted) !important;}
[data-baseweb="select"] input, [data-baseweb="select"] div{color:var(--text);}
[data-baseweb="select"] svg{fill:var(--muted) !important;}
[data-baseweb="tag"]{background:var(--accent_soft) !important;color:var(--text) !important;border:0 !important;border-radius:999px !important;padding-left:.35rem !important;}
[data-baseweb="tag"] span{color:var(--text) !important;font-weight:500;}
[data-baseweb="tag"] svg{fill:var(--accent) !important;}
textarea::placeholder, input::placeholder{color:var(--faint) !important;opacity:1;}
[data-baseweb="popover"], [data-baseweb="popover"] div, [data-baseweb="menu"], ul[role="listbox"]{background:var(--card) !important;color:var(--text) !important;}
[data-baseweb="popover"] > div{border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow_hover);overflow:hidden;}
[role="option"], [role="option"] *{color:var(--text) !important;background:transparent !important;}
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"]:hover *{background:var(--accent_soft) !important;}
[data-testid="stNumberInput"] button{background:var(--card2) !important;color:var(--text) !important;border-color:var(--border2) !important;}
[data-baseweb="input"]:focus-within, [data-baseweb="select"]:focus-within > div, [data-baseweb="textarea"]:focus-within, textarea:focus{border-color:var(--accent) !important;box-shadow:0 0 0 4px var(--accent_soft) !important;}

/* Buttons: Apple pill shapes, flat colour, gentle hover */
button[data-testid="stBaseButton-primary"]{background:var(--accent) !important;color:#fff !important;border:0 !important;border-radius:999px !important;font-weight:600 !important;min-height:46px;padding:.5rem 1.6rem !important;box-shadow:none;transition:filter .2s var(--ease), transform .2s var(--ease);}
button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08);transform:scale(1.015);}
button[data-testid="stBaseButton-primary"]:active{transform:scale(.985);}
button[data-testid="stBaseButton-primary"] p, button[data-testid="stBaseButton-primary"] span{color:#fff !important;}
button[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button{background:var(--card2) !important;color:var(--text) !important;border:1px solid transparent !important;border-radius:999px !important;min-height:42px;font-weight:500;transition:background .2s var(--ease), color .2s var(--ease), border-color .2s var(--ease);}
button[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover{border-color:var(--accent) !important;color:var(--accent) !important;background:var(--accent_soft) !important;}
button[data-testid="stBaseButton-secondary"] p, [data-testid="stDownloadButton"] button p{color:inherit !important;}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]{min-height:32px;}
[data-testid="stBaseButton-headerNoPadding"], [data-testid="stBaseButton-header"]{color:var(--muted) !important;}

/* Tabs as an Apple segmented control */
[data-baseweb="tab-list"]{gap:2px !important;background:var(--card2) !important;border-bottom:0 !important;flex-wrap:wrap;margin-bottom:1rem;padding:3px;border-radius:12px;width:fit-content;max-width:100%;}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"]{display:none !important;}
button[data-baseweb="tab"], button[role="tab"]{background:transparent !important;border:0 !important;border-radius:9px !important;padding:.42rem 1rem !important;height:auto !important;color:var(--muted) !important;transition:background .2s var(--ease), color .2s var(--ease);}
button[data-baseweb="tab"] p, button[role="tab"] p{color:inherit !important;font-size:.88rem;font-weight:500;}
button[data-baseweb="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"]{background:var(--card) !important;color:var(--text) !important;box-shadow:0 1px 4px rgba(0,0,0,.16);}
button[data-baseweb="tab"][aria-selected="true"] p, button[role="tab"][aria-selected="true"] p{color:var(--text) !important;font-weight:600;}

[data-testid="stExpander"]{border:1px solid var(--border) !important;border-radius:16px !important;background:var(--card);}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p{color:var(--text) !important;}
[data-testid="stAlert"]{border-radius:14px;color:var(--text);}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:.9rem 1.1rem;}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] p{color:var(--text) !important;}
pre, code{background:var(--card2) !important;color:var(--text) !important;}
[data-testid="stImage"] img{border-radius:14px;}

/* ---------- html components ---------- */
.edx-top{display:flex;align-items:center;gap:1.1rem;flex-wrap:wrap;}
.edx-top .edx-tico{width:56px;height:56px;border-radius:16px;display:grid;place-items:center;color:var(--accent);background:var(--accent_soft);}
.edx-toplabel{font-size:.92rem;color:var(--muted);font-weight:500;}
.edx-topname{display:block;font-family:var(--sans);font-size:clamp(1.6rem,2.6vw,2.2rem);font-weight:700;letter-spacing:-.025em;line-height:1.1;color:var(--text);margin:.1rem 0 0 0;}
.edx-confrow{margin-top:.35rem;font-size:.92rem;color:var(--muted);}
.edx-badge{display:inline-block;padding:.1rem .6rem;border-radius:999px;font-weight:600;font-size:.86rem;}
.edx-badge.good{background:var(--good_soft);color:var(--good);}
.edx-badge.warn{background:var(--warn_soft);color:var(--warn);}
.edx-badge.bad{background:var(--bad_soft);color:var(--bad);}
.edx-pill{margin-left:auto;display:inline-flex;align-items:center;gap:.4rem;padding:.42rem .95rem;border-radius:999px;font-size:.84rem;font-weight:600;color:var(--warn);background:var(--warn_soft);}
.edx-pill.good{color:var(--good);background:var(--good_soft);}
.edx-pill.bad{color:var(--bad);background:var(--bad_soft);}
.edx-t3{display:grid;grid-template-columns:28px 1fr 56px;align-items:center;gap:.2rem .75rem;margin:.6rem 0 .85rem 0;}
.edx-rank{width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-size:.76rem;font-weight:700;color:var(--muted);background:var(--card2);}
.edx-ctitle + .edx-t3 .edx-rank, .edx-t3:first-child .edx-rank{color:#fff;background:var(--accent);}
.edx-t3name{font-size:.96rem;font-weight:600;color:var(--text);margin-bottom:.35rem;}
.edx-track{height:8px;border-radius:99px;background:var(--track);position:relative;overflow:hidden;}
.edx-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--accent2),var(--accent));min-width:3px;}
.edx-whisk{position:relative;height:5px;margin-top:5px;}
.edx-whisk i{position:absolute;top:1px;height:3px;border-radius:2px;background:var(--faint);opacity:.7;}
.edx-whisk i::before, .edx-whisk i::after{content:"";position:absolute;top:-2px;width:1px;height:7px;background:var(--faint);}
.edx-whisk i::before{left:0;} .edx-whisk i::after{right:0;}
.edx-pct{text-align:right;font-weight:650;font-size:.98rem;color:var(--text);font-variant-numeric:tabular-nums;}
.edx-note{font-size:.78rem;color:var(--faint);margin-top:.3rem;line-height:1.45;}
.edx-why{font-size:.92rem;color:var(--muted);margin:0 0 .7rem 0;line-height:1.5;}
.edx-contrib{display:flex;gap:.65rem;align-items:flex-start;margin:.6rem 0;}
.edx-dot{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;}
.edx-dot.plus{background:var(--good_soft);color:var(--good);}
.edx-dot.minus{background:var(--bad_soft);color:var(--bad);}
.edx-cname{font-size:.92rem;font-weight:600;color:var(--text);}
.edx-cname span{font-weight:500;color:var(--muted);}
.edx-cdesc{font-size:.8rem;color:var(--muted);line-height:1.45;}
.edx-div{position:relative;margin:.25rem 0 0 0;}
.edx-drow{display:grid;grid-template-columns:110px 1fr;align-items:center;gap:.6rem;margin:.34rem 0;}
.edx-dlab{text-align:right;font-size:.84rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.edx-dtrack{position:relative;height:22px;}
.edx-dtrack::before{content:"";position:absolute;left:var(--z);top:-5px;bottom:-5px;width:1px;background:var(--border2);}
.edx-dbar{position:absolute;top:3px;height:16px;}
.edx-dbar.pos{background:var(--good);border-radius:0 8px 8px 0;}
.edx-dbar.neg{background:var(--bad);border-radius:8px 0 0 8px;}
.edx-dval{position:absolute;top:3px;font-size:.78rem;font-weight:600;color:var(--text);white-space:nowrap;font-variant-numeric:tabular-nums;}
.edx-daxis{position:relative;height:18px;margin-left:calc(110px + .6rem);}
.edx-daxis span{position:absolute;transform:translateX(-50%);font-size:.7rem;color:var(--faint);}
.edx-axname{text-align:center;font-size:.72rem;color:var(--faint);margin-left:calc(110px + .6rem);}
.edx-table{width:100%;border-collapse:collapse;font-size:.88rem;}
.edx-table th{text-align:left;color:var(--muted);font-weight:500;font-size:.78rem;padding:.4rem .55rem;border-bottom:1px solid var(--border2);}
.edx-table td{padding:.6rem .55rem;border-bottom:1px solid var(--border);color:var(--text);}
.edx-table tr:last-child td{border-bottom:0;}
.edx-table td, .edx-table th{vertical-align:top;}
.edx-table td.num, .edx-table th.num{text-align:right;font-variant-numeric:tabular-nums;}
.edx-table td.num{white-space:nowrap;}
.edx-card:has(> .edx-table), .edx-card:has(> .edx-ctitle + .edx-table){overflow-x:auto;}
.edx-table td.best{color:var(--accent);font-weight:700;}
.edx-neg{color:var(--bad);font-weight:600;}
.edx-pos{color:var(--good);font-weight:600;}
.edx-flat{color:var(--muted);}
.edx-avatar{width:60px;height:60px;border-radius:18px;display:grid;place-items:center;font-size:1.9rem;background:var(--card2);}
.edx-dxhead{display:flex;align-items:center;gap:.95rem;margin-bottom:.9rem;}
.edx-dxhead .l{font-size:.85rem;color:var(--muted);font-weight:500;}
.edx-dxhead .n{font-family:var(--sans);font-size:1.6rem;font-weight:700;letter-spacing:-.02em;color:var(--text);line-height:1.1;}
.edx-sec{margin:1.1rem 0 .2rem 0;padding-top:1rem;border-top:1px solid var(--border);}
.edx-sec h4{font-family:var(--sans) !important;font-size:.95rem !important;font-weight:650 !important;margin:0 0 .4rem 0 !important;display:flex;align-items:center;gap:.5rem;color:var(--text) !important;letter-spacing:-.01em;}
.edx-sec h4 .edx-ico{color:var(--accent);}
.edx-sec p, .edx-sec li{font-size:.88rem;color:var(--text);line-height:1.5;}
.edx-list{margin:.2rem 0 0 0;padding-left:1.1rem;}
.edx-list li{margin:.2rem 0;}
.edx-list li::marker{color:var(--accent);}
.edx-doc{margin-top:1.1rem;padding:.9rem 1rem;border:0;border-radius:16px;background:var(--warn_soft);}
.edx-doc h4{color:var(--warn) !important;}
.edx-doc h4 .edx-ico{color:var(--warn);}
.edx-src{font-size:.78rem;color:var(--faint);margin-top:.7rem;}
.edx-notice{display:flex;gap:.75rem;align-items:flex-start;padding:.95rem 1.15rem;border-radius:18px;border:0;background:var(--card);margin-bottom:1.1rem;font-size:.92rem;line-height:1.5;color:var(--text);}
.edx-notice .edx-ico{margin-top:2px;}
.edx-notice.warn{background:var(--warn_soft);}
.edx-notice.warn .edx-ico{color:var(--warn);}
.edx-notice.info{background:var(--accent_soft);}
.edx-notice.info .edx-ico{color:var(--accent);}
.edx-notice.good{background:var(--good_soft);}
.edx-notice.good .edx-ico{color:var(--good);}
.edx-notice.bad{background:var(--bad_soft);}
.edx-notice.bad .edx-ico{color:var(--bad);}
.edx-notice ul{margin:.3rem 0 0 1rem;padding:0;}
.edx-emergency{border-radius:var(--radius);padding:1.3rem 1.5rem;margin-bottom:1.2rem;background:linear-gradient(135deg,#d70015,#ff3b30);color:#fff;box-shadow:0 18px 40px rgba(255,59,48,.28);}
.edx-emergency h2{font-family:var(--sans) !important;color:#fff !important;font-size:1.3rem !important;letter-spacing:-.015em;margin:0 0 .45rem 0 !important;}
.edx-emergency p, .edx-emergency li{color:#fff !important;font-size:.95rem;margin:.2rem 0;}
.edx-metric{display:flex;align-items:center;gap:.95rem;}
.edx-metric .ico{width:50px;height:50px;border-radius:14px;display:grid;place-items:center;color:var(--accent);background:var(--accent_soft);}
.edx-metric .lbl{font-size:.84rem;color:var(--muted);font-weight:500;}
.edx-metric .val{font-family:var(--sans);font-size:2rem;font-weight:700;letter-spacing:-.03em;color:var(--text);line-height:1.1;font-variant-numeric:tabular-nums;}
.edx-disclaimer{display:flex;align-items:center;gap:.6rem;padding:.55rem .95rem;border-radius:14px;background:var(--warn_soft);font-size:.8rem;color:var(--muted);margin-bottom:1rem;}
.edx-disclaimer b{color:var(--warn);}
.edx-disclaimer .edx-ico{color:var(--warn);}
.edx-flow{display:flex;flex-wrap:wrap;gap:.6rem;align-items:stretch;}
.edx-step{flex:1 1 150px;border:0;border-radius:16px;padding:.9rem 1rem;background:var(--card2);}
.edx-step b{display:block;font-size:.9rem;margin-bottom:.25rem;color:var(--text);font-weight:650;}
.edx-step span{font-size:.8rem;color:var(--muted);line-height:1.4;display:block;}
.edx-arrow{align-self:center;color:var(--faint);}
.edx-kv{display:grid;grid-template-columns:auto 1fr;gap:.4rem 1rem;font-size:.9rem;}
.edx-kv dt{color:var(--muted);} .edx-kv dd{margin:0;color:var(--text);font-weight:500;}
.edx-tags{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center;margin:.4rem 0 1.2rem 0;}
.edx-tagsl{font-size:.84rem;color:var(--muted);margin-right:.3rem;}
.edx-tag{padding:.28rem .85rem;border-radius:999px;font-size:.82rem;font-weight:500;background:var(--card2);color:var(--text);}
.edx-fig{display:block;width:100%;border-radius:14px;}
/* Follow-up card: Streamlit gives markdown blocks a -1rem bottom margin, which lets the button cover the last line. */
.st-key-card_next [data-testid="stMarkdownContainer"]{margin-bottom:0 !important;}
[class*="st-key-card"] .stButton, [class*="st-key-card"] [data-testid="stButton"], [class*="st-key-card"] .stButton button, [class*="st-key-card"] .stButton [data-testid="stTooltipHoverTarget"]{max-width:100% !important;box-sizing:border-box !important;}
/* Sample-patient buttons wrap into as many per row as fit. */
.st-key-card_samples [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important;gap:.5rem !important;}
.st-key-card_samples [data-testid="stColumn"], .st-key-card_samples [data-testid="column"]{min-width:160px !important;flex:1 1 160px !important;}
/* Laptops and projectors (narrower than ~1200px): side-by-side cards wrap instead of squeezing their text
   into one word per line (e.g. "Dow / nloa / d PDF"). Streamlit itself only stacks columns below 640px. */
@media (max-width:1200px){
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"], [data-testid="stHorizontalBlock"] > [data-testid="column"]{min-width:min(100%, 260px) !important;flex:1 1 260px !important;}
  .st-key-themebar [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;}
  .st-key-themebar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"], .st-key-themebar [data-testid="stHorizontalBlock"] > [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important;}
}
@media (max-width:640px){
  [class*="st-key-card"] .stButton, [class*="st-key-card"] .stButton button, [class*="st-key-card"] [data-testid="stButton"]{width:100% !important;max-width:100% !important;}
  [class*="st-key-card"] .stButton button{white-space:normal;height:auto;min-height:2.6rem;}
  [class*="st-key-card"], .edx-card{padding:1.1rem 1.15rem;border-radius:18px;}
  .edx-hero{padding:2.4rem 1.2rem 2rem;border-radius:22px;}
  [data-testid="column"]:has(.edx-metric), [data-testid="stColumn"]:has(.edx-metric){min-width:calc(50% - .5rem) !important;flex:1 1 calc(50% - .5rem) !important;}
  .edx-metric{gap:.6rem;} .edx-metric .ico{transform:scale(.8);margin:-.3rem;} .edx-metric .val{font-size:1.5rem;}
  .edx-table{display:block;overflow-x:auto;-webkit-overflow-scrolling:touch;}
  .block-container{padding-left:1rem !important;padding-right:1rem !important;}
}
@media (prefers-reduced-motion:reduce){*{transition:none !important;}}
"""


def _css_vars(pal: dict[str, str]) -> str:
    """The ``--name:value`` declarations of one palette."""
    return ";".join(f"--{k}:{v}" for k, v in pal.items()) + ";"


def inject_css(mode: str, active: str | None = None) -> None:
    """Write the style block for ``mode`` ('dark' | 'light'); ``active`` highlights one nav item."""
    css = (_CSS.replace("__VARS__", _css_vars(PALETTES[mode]))
           .replace("__HERO__", HERO_URI).replace("__MOUNTAINS__", MOUNTAINS_URI))
    if active:
        css += (f'.st-key-nav_{active} a, .st-key-nav_{active} a:hover{{background:var(--accent_soft) !important;'
                f'color:var(--accent) !important;font-weight:600 !important;}}')
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# HTML components
# --------------------------------------------------------------------------- #
def html_block(markup: str) -> None:
    """Render one HTML string (single line) through Markdown."""
    st.markdown(markup.replace("\n", ""), unsafe_allow_html=True)


def card_title(text: str, icon_name: str) -> str:
    """Card heading with an accent icon."""
    return f'<div class="edx-ctitle">{icon(icon_name, 18)}<span>{esc(text)}</span></div>'


def card(inner: str, title: str | None = None, icon_name: str = "info", sub: str | None = None, extra_cls: str = "") -> str:
    """A rounded card as one HTML string."""
    head = card_title(title, icon_name) if title else ""
    subtitle = f'<div class="edx-sub">{sub}</div>' if sub else ""
    return f'<div class="edx-card {extra_cls}">{head}{subtitle}{inner}</div>'


def notice(kind: str, inner: str, icon_name: str | None = None) -> str:
    """Inline notice box. kind: warn | info | good | bad."""
    ico = icon_name or {"warn": "alert", "info": "info", "good": "check-circle", "bad": "alert"}.get(kind, "info")
    return f'<div class="edx-notice {kind}">{icon(ico, 20)}<div>{inner}</div></div>'


def disclaimer_strip() -> str:
    """The permanent one-line disclaimer shown at the top of every page."""
    return ('<div class="edx-disclaimer">' + icon("alert", 18) +
            '<span><b>Academic project &middot; not a medical device &middot; not a diagnosis.</b> '
            'Please consult a qualified doctor for any health concern; in an emergency call your local emergency number.</span></div>')


def page_head(title: str, subtitle: str) -> str:
    """Page title block (serif heading + muted subtitle)."""
    return f'<div class="edx-pagehead"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'


def hero_html() -> str:
    """Banner of the Check Symptoms page."""
    chips = "".join(f'<span class="edx-chip">{icon("check", 16)}{esc(c)}</span>' for c in
                    ("Likely diseases", "Why, symptom by symptom", "Honest uncertainty", "Safe care tips"))
    return (f'<div class="edx-hero"><div class="edx-mark">{icon("caduceus", 32)}</div>'
            '<div class="edx-eyebrow">Explainable AI symptom checker</div><h1>RogMitra<b>.AI</b></h1>'
            '<p>Know what your symptoms may mean. <span>And exactly why.</span></p>'
            f'<div class="edx-chips">{chips}</div></div>')


def checklist_html(items: Iterable[str]) -> str:
    """Tick list shown beside the body illustration."""
    lis = "".join(f"<li>{icon('check', 18)}<span>{esc(i)}</span></li>" for i in items)
    return f'<div class="edx-bodywrap">{body_svg()}</div><ul class="edx-checklist">{lis}</ul>'


def bullet_list(items: Sequence[str]) -> str:
    """Plain bullet list."""
    return '<ul class="edx-list">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"


def top3_html(rows: Sequence[tuple[str, float, float, float]]) -> str:
    """Probability bars. ``rows`` = (disease, prob, low, high); the grey whisker is the 5-95 % MC-dropout range."""
    out = []
    for i, (name, p, lo, hi) in enumerate(rows, 1):
        out.append(
            f'<div class="edx-t3"><div class="edx-rank">{i}</div><div><div class="edx-t3name">{esc(name)}</div>'
            f'<div class="edx-track" title="{p:.0%} (range {lo:.0%} to {hi:.0%})"><div class="edx-fill" style="width:{max(p, 0.005) * 100:.1f}%"></div></div>'
            f'<div class="edx-whisk"><i style="left:{lo * 100:.1f}%;width:{max((hi - lo) * 100, 0.8):.1f}%"></i></div></div>'
            f'<div class="edx-pct">{p:.0%}</div></div>')
    return "".join(out)


def contribution_chart_html(items: Sequence[tuple[str, float]], axis_title: str = "Contribution to prediction") -> str:
    """Diverging bar chart (green = supports, red = argues against) drawn with HTML so it follows the theme."""
    if not items:
        return '<div class="edx-note">No symptom had a measurable effect.</div>'
    vals = [v for _, v in items]
    hi = max(max(vals), 0.0)
    lo = min(min(vals), 0.0)
    span = max(hi, -lo, 1e-6)
    hi_d = max(hi * 1.28, span * 0.35)
    lo_d = min(lo * 1.28, -span * 0.12) if lo < 0 else -span * 0.12
    total = hi_d - lo_d
    zero = (-lo_d) / total * 100
    rows = []
    for label, v in items:
        w = abs(v) / total * 100
        if v >= 0:
            bar = f'<div class="edx-dbar pos" style="left:{zero:.2f}%;width:{w:.2f}%"></div><div class="edx-dval" style="left:calc({zero + w:.2f}% + 6px)">{v:+.2f}</div>'
        else:
            bar = f'<div class="edx-dbar neg" style="left:{zero - w:.2f}%;width:{w:.2f}%"></div><div class="edx-dval" style="left:calc({zero:.2f}% + 6px)">{v:+.2f}</div>'
        rows.append(f'<div class="edx-drow"><div class="edx-dlab" title="{esc(label)}">{esc(label)}</div>'
                    f'<div class="edx-dtrack" style="--z:{zero:.2f}%">{bar}</div></div>')
    step = _nice_step(total)
    decimals = len(f"{step:.6f}".rstrip("0").split(".")[1]) if "." in f"{step:.6f}".rstrip("0") else 0
    ticks, k = [], math.ceil(lo_d / step - 1e-9)
    while k * step <= hi_d + 1e-9:
        t = k * step
        ticks.append(f'<span style="left:{(t - lo_d) / total * 100:.2f}%">{t:.{decimals}f}</span>')
        k += 1
    return (f'<div class="edx-div">{"".join(rows)}<div class="edx-daxis">{"".join(ticks)}</div>'
            f'<div class="edx-axname">{esc(axis_title)}</div></div>')


def _nice_step(total: float) -> float:
    """Tick spacing (1, 2, 2.5 or 5 times a power of ten) giving at most about six ticks."""
    mag = 10 ** math.floor(math.log10(total / 5))
    for m in (1, 2, 2.5, 5, 10):
        if total / (m * mag) <= 6:
            return m * mag
    return 10 * mag


def html_table(headers: Sequence[str], rows: Sequence[Sequence[str]], numeric_from: int = 1, best_cols: dict[int, set[int]] | None = None) -> str:
    """Styled table. ``rows`` hold already-escaped HTML strings. ``best_cols`` maps column -> set of row indices to highlight."""
    best_cols = best_cols or {}
    head = "".join(f'<th class="{"num" if i >= numeric_from else ""}">{h}</th>' for i, h in enumerate(headers))
    body = ""
    for r, row in enumerate(rows):
        cells = ""
        for i, c in enumerate(row):
            cls = ("num " if i >= numeric_from else "") + ("best" if r in best_cols.get(i, ()) else "")
            cells += f'<td class="{cls.strip()}">{c}</td>'
        body += f"<tr>{cells}</tr>"
    return f'<table class="edx-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def metric_card(label: str, value: str, icon_name: str) -> str:
    """KPI tile with an icon."""
    return card(f'<div class="edx-metric"><div class="ico">{icon(icon_name, 26)}</div>'
                f'<div><div class="lbl">{esc(label)}</div><div class="val">{esc(value)}</div></div></div>')


def flow_html(steps: Sequence[tuple[str, str]]) -> str:
    """Horizontal pipeline of (title, description) steps."""
    parts = []
    for i, (t, d) in enumerate(steps):
        parts.append(f'<div class="edx-step"><b>{i + 1}. {esc(t)}</b><span>{esc(d)}</span></div>')
        if i < len(steps) - 1:
            parts.append('<div class="edx-arrow">&#10140;</div>')
    return f'<div class="edx-flow">{"".join(parts)}</div>'


# Emoji avatar of the diagnosed disease (purely decorative; unknown diseases fall back to a stethoscope).
DISEASE_EMOJI = {
    "Malaria": "🦟", "Dengue": "🦟", "Typhoid": "🧫", "Common Cold": "🤧", "Pneumonia": "🫁", "Tuberculosis": "🫁",
    "Bronchial Asthma": "🫁", "Heart attack": "❤️", "Hypertension": "❤️", "Diabetes": "🩸", "Hypoglycemia": "🩸",
    "Migraine": "🤕", "Fungal infection": "🍄", "Allergy": "🤧", "Gastroenteritis": "🤢", "GERD": "🔥",
    "Urinary tract infection": "💧", "Jaundice": "🟡", "Chickenpox": "🔴", "Paralysis (brain hemorrhage)": "🧠",
    "Hypothyroidism": "🦋", "Hyperthyroidism": "🦋", "Acne": "🧴", "Psoriasis": "🧴", "Impetigo": "🧴",
}


def disease_emoji(name: str) -> str:
    """Decorative emoji for a disease name (case-insensitive)."""
    lowered = {k.lower(): v for k, v in DISEASE_EMOJI.items()}
    return lowered.get(name.strip().lower(), "🩺")
