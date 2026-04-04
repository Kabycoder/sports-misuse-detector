import streamlit as st
import sqlite3
import io
import os
import math
import numpy as np
from PIL import Image
import imagehash
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

# ─────────────────────────────────────────────
#  DATABASE SETUP
# ─────────────────────────────────────────────
DB_PATH = "sports_media_provenance.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS original_assets (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            filename  TEXT    NOT NULL,
            phash_value TEXT  NOT NULL,
            registered_at TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.commit()
    conn.close()

def save_asset(filename: str, phash_value: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO original_assets (filename, phash_value) VALUES (?, ?)",
        (filename, phash_value)
    )
    conn.commit()
    conn.close()

def fetch_all_assets():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, filename, phash_value, registered_at FROM original_assets ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def delete_asset(asset_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM original_assets WHERE id = ?", (asset_id,))
    conn.commit()
    conn.close()

# ─────────────────────────────────────────────
#  IMAGE / HASH UTILITIES
# ─────────────────────────────────────────────
def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

def generate_phash(pil_img: Image.Image) -> str:
    cv_img = pil_to_cv2(pil_img)
    resized = cv2.resize(cv_img, (32, 32))
    gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    pil_gray = Image.fromarray(gray)
    return str(imagehash.phash(pil_gray, hash_size=16))

def hamming_to_similarity(h_dist: int, hash_bits: int = 256) -> float:
    """Non-linear curve: distance 0→100 %, distance hash_bits/2→0 %."""
    max_dist = hash_bits / 2
    if h_dist == 0:
        return 100.0
    ratio = h_dist / max_dist
    sim = 100.0 * math.exp(-2.5 * ratio)
    return round(max(0.0, min(100.0, sim)), 1)

def compare_hashes(hash_str1: str, hash_str2: str) -> tuple[int, float]:
    h1 = imagehash.hex_to_hash(hash_str1)
    h2 = imagehash.hex_to_hash(hash_str2)
    dist = h1 - h2
    sim  = hamming_to_similarity(dist)
    return dist, sim

def find_best_match(suspect_hash: str):
    """Return (best_id, best_filename, best_hash, distance, similarity) or None."""
    rows = fetch_all_assets()
    if not rows:
        return None
    best = None
    best_sim = -1.0
    for row in rows:
        asset_id, filename, phash_value, registered_at = row
        dist, sim = compare_hashes(suspect_hash, phash_value)
        if sim > best_sim:
            best_sim = sim
            best = (asset_id, filename, phash_value, dist, sim)
    return best

# ─────────────────────────────────────────────
#  GAUGE CHART
# ─────────────────────────────────────────────
def draw_gauge(similarity: float) -> plt.Figure:
    if similarity >= 85:
        needle_color = "#800000"
        arc_color    = "#800000"
        label        = "HIGH RISK"
    elif similarity >= 65:
        needle_color = "#FFBF00"
        arc_color    = "#FFBF00"
        label        = "SUSPICIOUS"
    else:
        needle_color = "#6C757D"
        arc_color    = "#6C757D"
        label        = "SAFE"

    fig, ax = plt.subplots(figsize=(4, 2.4), subplot_kw={"projection": "polar"})
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    # Background arc
    theta_bg = np.linspace(np.pi, 0, 300)
    ax.plot(theta_bg, [1] * 300, lw=14, color="#E0E0E0", solid_capstyle="round")

    # Coloured fill arc
    fill_end = np.pi - (similarity / 100.0) * np.pi
    theta_fill = np.linspace(np.pi, fill_end, 300)
    ax.plot(theta_fill, [1] * 300, lw=14, color=arc_color, solid_capstyle="round", alpha=0.85)

    # Needle
    angle = np.pi - (similarity / 100.0) * np.pi
    ax.annotate("", xy=(angle, 0.9), xytext=(angle, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=needle_color, lw=2.5,
                                mutation_scale=15))

    # Centre dot
    ax.plot(0, 0, "o", color=needle_color, markersize=8)

    # Text
    ax.text(np.pi / 2, -0.3, f"{similarity}%", ha="center", va="center",
            fontsize=22, fontweight="bold", color="#343A40",
            fontfamily="serif", transform=ax.transData)
    ax.text(np.pi / 2, -0.58, label, ha="center", va="center",
            fontsize=9, color=needle_color, fontfamily="serif", fontweight="bold",
            transform=ax.transData)

    ax.set_ylim(0, 1.2)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig

# ─────────────────────────────────────────────
#  STREAMLIT PAGE CONFIG & CSS
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sports Media Misuse Detection",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
/* ── Global Font ── */
@import url('https://fonts.googleapis.com/css2?family=IM+Fell+English:ital@0;1&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, .stTextInput,
.stButton, div, span, p, h1, h2, h3, h4, td, th, label, input,
.stDataFrame, .stFileUploader, .stTabs, .block-container {
    font-family: "Times New Roman", "IM Fell English", Times, serif !important;
}

/* ── Background ── */
.stApp { background-color: #F8F9FA; }
.block-container { padding: 2rem 3rem 3rem 3rem; max-width: 1400px; }

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Custom Header Banner ── */
.main-header {
    background: #1a1a1a;
    padding: 1.8rem 2.5rem;
    border-radius: 4px;
    margin-bottom: 2rem;
    border-left: 6px solid #800000;
    display: flex;
    align-items: center;
    gap: 1.2rem;
}
.main-header h1 {
    font-family: "Times New Roman", Times, serif !important;
    color: #F8F9FA;
    font-size: 1.55rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: 0.04em;
    line-height: 1.3;
}
.main-header .sub {
    color: #AAAAAA;
    font-size: 0.82rem;
    margin-top: 0.2rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.header-badge {
    background: #800000;
    color: white;
    padding: 0.35rem 0.8rem;
    border-radius: 3px;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    white-space: nowrap;
    font-weight: bold;
}

/* ── Bento Cards ── */
.bento-card {
    background: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-radius: 6px;
    padding: 1.4rem 1.6rem;
    height: 100%;
    box-shadow: 0 2px 8px rgba(0,0,0,0.055);
}
.bento-card-dark {
    background: #1a1a1a;
    border: 1px solid #333;
    border-radius: 6px;
    padding: 1.4rem 1.6rem;
    height: 100%;
}
.card-label {
    font-family: "Times New Roman", serif !important;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #888;
    font-weight: bold;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid #EFEFEF;
    padding-bottom: 0.4rem;
}
.card-label-light {
    font-family: "Times New Roman", serif !important;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #666;
    font-weight: bold;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid #555;
    padding-bottom: 0.4rem;
}

/* ── Status Banners ── */
.status-high {
    background: #800000;
    color: #FFF5F5;
    padding: 1rem 1.4rem;
    border-radius: 4px;
    font-weight: bold;
    font-size: 1rem;
    letter-spacing: 0.03em;
    border-left: 6px solid #4a0000;
}
.status-mid {
    background: #FFBF00;
    color: #1a1200;
    padding: 1rem 1.4rem;
    border-radius: 4px;
    font-weight: bold;
    font-size: 1rem;
    letter-spacing: 0.03em;
    border-left: 6px solid #b38600;
}
.status-low {
    background: #E9ECEF;
    color: #495057;
    padding: 1rem 1.4rem;
    border-radius: 4px;
    font-weight: bold;
    font-size: 1rem;
    letter-spacing: 0.03em;
    border-left: 6px solid #ADB5BD;
}

/* ── Stat card ── */
.stat-box {
    background: #F8F9FA;
    border: 1px solid #DEE2E6;
    border-radius: 4px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.stat-num {
    font-size: 2rem;
    font-weight: bold;
    color: #343A40;
    line-height: 1;
}
.stat-lbl {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888;
    margin-top: 0.2rem;
}

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    background: #F8F9FA;
    border-bottom: 2px solid #343A40;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: "Times New Roman", serif !important;
    font-size: 0.85rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #666;
    padding: 0.7rem 1.6rem;
    border-radius: 0;
}
.stTabs [aria-selected="true"] {
    background: #343A40 !important;
    color: #FFFFFF !important;
}

/* ── Uploader ── */
[data-testid="stFileUploader"] {
    border: 2px dashed #CCCCCC !important;
    border-radius: 6px !important;
    background: #FAFAFA !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #343A40 !important;
}

/* ── Divider ── */
hr { border: none; border-top: 1px solid #DEE2E6; margin: 1.5rem 0; }

/* ── Button ── */
.stButton > button {
    background: #343A40 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: "Times New Roman", serif !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    padding: 0.5rem 1.4rem !important;
    font-weight: bold !important;
}
.stButton > button:hover {
    background: #800000 !important;
}

/* ── DataFrame ── */
.stDataFrame { border: 1px solid #E0E0E0; border-radius: 4px; }

/* ── Metric ── */
[data-testid="stMetric"] label {
    font-family: "Times New Roman", serif !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #888 !important;
}
[data-testid="stMetricValue"] {
    font-family: "Times New Roman", serif !important;
    font-size: 1.8rem !important;
    color: #343A40 !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] { background: #1a1a1a; }

/* image caption */
.img-cap {
    font-size: 0.72rem;
    color: #888;
    text-align: center;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

.divider-rule {
    border: none;
    border-top: 2px solid #343A40;
    margin: 0.6rem 0 1.2rem 0;
}

.info-pill {
    display: inline-block;
    background: #343A40;
    color: #fff;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  INIT
# ─────────────────────────────────────────────
init_db()

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <div style="flex:1">
    <h1>⚖️ &nbsp;AI-Based Sports Media Misuse Detection &amp; Tracking System</h1>
    <div class="sub">Perceptual Hash · OpenCV · SQLite — Provenance Intelligence Platform</div>
  </div>
  <div class="header-badge">v1.0 · LIVE</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TOP STATS ROW
# ─────────────────────────────────────────────
assets = fetch_all_assets()
total_assets = len(assets)
col_s1, col_s2, col_s3, col_s4 = st.columns(4)
with col_s1:
    st.markdown(f"""
    <div class="bento-card" style="text-align:center">
      <div class="stat-num">{total_assets}</div>
      <div class="stat-lbl">Registered Assets</div>
    </div>""", unsafe_allow_html=True)
with col_s2:
    st.markdown(f"""
    <div class="bento-card" style="text-align:center">
      <div class="stat-num">pHash</div>
      <div class="stat-lbl">Detection Method</div>
    </div>""", unsafe_allow_html=True)
with col_s3:
    st.markdown(f"""
    <div class="bento-card" style="text-align:center">
      <div class="stat-num">256</div>
      <div class="stat-lbl">Hash Bits (16²)</div>
    </div>""", unsafe_allow_html=True)
with col_s4:
    st.markdown(f"""
    <div class="bento-card" style="text-align:center">
      <div class="stat-num" style="color:#800000">85%</div>
      <div class="stat-lbl">Misuse Threshold</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab_analysis, tab_assets = st.tabs(["📊  Analysis Hub", "🗄️  Asset Management"])

# ══════════════════════════════════════════════
#  TAB 1 — ANALYSIS HUB
# ══════════════════════════════════════════════
with tab_analysis:
    st.markdown("<br>", unsafe_allow_html=True)

    if total_assets == 0:
        st.warning(
            "⚠️ No original assets registered yet. "
            "Go to **Asset Management** to register official sports media before running analysis."
        )
    else:
        # ── UPLOAD ROW ──────────────────────────────
        up_col, hint_col = st.columns([2, 1])
        with up_col:
            st.markdown('<div class="card-label">Upload Suspect Media</div>', unsafe_allow_html=True)
            suspect_file = st.file_uploader(
                "Drop or browse a suspect image",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                key="suspect",
                label_visibility="collapsed"
            )
        with hint_col:
            st.markdown("""
            <div class="bento-card" style="height:auto">
              <div class="card-label">How it works</div>
              <ol style="margin:0; padding-left:1.2rem; font-size:0.83rem; color:#555; line-height:1.8">
                <li>Upload a suspect image</li>
                <li>System computes pHash via OpenCV</li>
                <li>Hamming distance against all originals</li>
                <li>Best match → similarity score</li>
                <li>Status: Misuse / Suspicious / Safe</li>
              </ol>
            </div>""", unsafe_allow_html=True)

        # ── RESULTS ─────────────────────────────────
        if suspect_file:
            suspect_img = Image.open(suspect_file)
            suspect_hash = generate_phash(suspect_img)
            best = find_best_match(suspect_hash)

            st.markdown("<hr>", unsafe_allow_html=True)

            if best is None:
                st.error("Database is empty — no assets to compare against.")
            else:
                _, orig_filename, orig_hash, hamming_dist, similarity = best

                # ─ Status banner ─
                if similarity >= 85:
                    st.markdown(f"""
                    <div class="status-high">
                        🔴 &nbsp;UNAUTHORIZED USAGE DETECTED — {similarity}% Similarity Match (High Confidence)<br>
                        <span style="font-weight:normal; font-size:0.85rem; opacity:0.85">
                        Hamming Distance: {hamming_dist} · Matched Original: {orig_filename}
                        </span>
                    </div>""", unsafe_allow_html=True)
                elif similarity >= 65:
                    st.markdown(f"""
                    <div class="status-mid">
                        ⚠️ &nbsp;SUSPICIOUS MATCH — {similarity}% Similarity (Review Required)<br>
                        <span style="font-weight:normal; font-size:0.85rem; opacity:0.75">
                        Hamming Distance: {hamming_dist} · Matched Original: {orig_filename}
                        </span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="status-low">
                        ✅ &nbsp;NO MATCH FOUND — {similarity}% Similarity (Below Threshold)<br>
                        <span style="font-weight:normal; font-size:0.85rem; opacity:0.75">
                        Hamming Distance: {hamming_dist} · Closest Original: {orig_filename}
                        </span>
                    </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ─ Bento Grid: image | gauge | image ─
                img_col, gauge_col, orig_col = st.columns([1.2, 1, 1.2])

                with img_col:
                    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
                    st.markdown('<div class="card-label">Suspect Image</div>', unsafe_allow_html=True)
                    st.image(suspect_img, use_container_width=True)
                    st.markdown(
                        f'<div class="img-cap">Uploaded · pHash: {suspect_hash[:12]}…</div>',
                        unsafe_allow_html=True
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                with gauge_col:
                    st.markdown('<div class="bento-card" style="text-align:center">', unsafe_allow_html=True)
                    st.markdown('<div class="card-label">Similarity Score</div>', unsafe_allow_html=True)
                    fig_gauge = draw_gauge(similarity)
                    st.pyplot(fig_gauge, use_container_width=True)
                    plt.close(fig_gauge)

                    # Extra metrics
                    st.markdown("<hr style='margin:0.6rem 0'>", unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    with m1:
                        st.metric("Hamming Dist.", hamming_dist)
                    with m2:
                        st.metric("Score", f"{similarity}%")
                    st.markdown('</div>', unsafe_allow_html=True)

                with orig_col:
                    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
                    st.markdown('<div class="card-label">Best Matching Original</div>', unsafe_allow_html=True)
                    # Try to retrieve original image from session state cache
                    if f"orig_img_{orig_filename}" in st.session_state:
                        st.image(st.session_state[f"orig_img_{orig_filename}"], use_container_width=True)
                    else:
                        st.info(f"**{orig_filename}**\n\nOriginal image preview not available (re-upload to cache).")
                    st.markdown(
                        f'<div class="img-cap">Original · pHash: {orig_hash[:12]}…</div>',
                        unsafe_allow_html=True
                    )
                    st.markdown('</div>', unsafe_allow_html=True)

                # ─ Hash comparison row ─
                st.markdown("<br>", unsafe_allow_html=True)
                hcol1, hcol2 = st.columns(2)
                with hcol1:
                    st.markdown(f"""
                    <div class="bento-card">
                        <div class="card-label">Suspect pHash (16×16)</div>
                        <code style="font-size:0.78rem; word-break:break-all; color:#343A40">{suspect_hash}</code>
                    </div>""", unsafe_allow_html=True)
                with hcol2:
                    st.markdown(f"""
                    <div class="bento-card">
                        <div class="card-label">Original pHash · {orig_filename}</div>
                        <code style="font-size:0.78rem; word-break:break-all; color:#343A40">{orig_hash}</code>
                    </div>""", unsafe_allow_html=True)

        else:
            # Placeholder when no image uploaded
            st.markdown("""
            <div style="text-align:center; padding:4rem 0; color:#AAA; font-size:1rem;">
                <div style="font-size:3rem; margin-bottom:1rem">🎯</div>
                Upload a suspect image above to begin provenance analysis
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 2 — ASSET MANAGEMENT
# ══════════════════════════════════════════════
with tab_assets:
    st.markdown("<br>", unsafe_allow_html=True)

    reg_col, db_col = st.columns([1, 1.4], gap="large")

    # ── Registration Panel ──
    with reg_col:
        st.markdown("""
        <div class="bento-card">
          <div class="card-label">Register Official Sports Asset</div>
        """, unsafe_allow_html=True)

        orig_file = st.file_uploader(
            "Upload official/original image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="original",
            label_visibility="collapsed"
        )

        if orig_file:
            orig_img = Image.open(orig_file)
            st.image(orig_img, use_container_width=True)
            st.markdown(
                f'<div class="img-cap">{orig_file.name}</div>',
                unsafe_allow_html=True
            )

            if st.button("⬆️  Register in Database", use_container_width=True):
                phash_val = generate_phash(orig_img)
                save_asset(orig_file.name, phash_val)
                # Cache image for preview in analysis tab
                st.session_state[f"orig_img_{orig_file.name}"] = orig_img.copy()
                st.success(f"✅ Registered: **{orig_file.name}**")
                st.caption(f"pHash: `{phash_val[:16]}…`")
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        # Threshold legend
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="bento-card">
          <div class="card-label">Detection Thresholds</div>
          <table style="width:100%; font-size:0.82rem; border-collapse:collapse">
            <tr>
              <td style="padding:0.4rem 0">
                <span style="background:#800000;color:#fff;padding:2px 8px;border-radius:3px;font-size:0.72rem">■</span>
                &nbsp;<b>≥ 85%</b>
              </td>
              <td style="color:#555; padding:0.4rem 0">Unauthorized Usage Detected</td>
            </tr>
            <tr>
              <td style="padding:0.4rem 0">
                <span style="background:#FFBF00;color:#1a1200;padding:2px 8px;border-radius:3px;font-size:0.72rem">■</span>
                &nbsp;<b>65–85%</b>
              </td>
              <td style="color:#555; padding:0.4rem 0">Suspicious — Review Required</td>
            </tr>
            <tr>
              <td style="padding:0.4rem 0">
                <span style="background:#ADB5BD;color:#fff;padding:2px 8px;border-radius:3px;font-size:0.72rem">■</span>
                &nbsp;<b>&lt; 65%</b>
              </td>
              <td style="color:#555; padding:0.4rem 0">No Match / Safe</td>
            </tr>
          </table>
        </div>""", unsafe_allow_html=True)

    # ── Database Panel ──
    with db_col:
        assets = fetch_all_assets()  # refresh
        st.markdown(f"""
        <div class="card-label">
          Registered Assets Database &nbsp;
          <span style="background:#343A40;color:#fff;padding:2px 10px;border-radius:20px;font-size:0.7rem">
            {len(assets)} records
          </span>
        </div>
        <hr class="divider-rule">
        """, unsafe_allow_html=True)

        if assets:
            import pandas as pd
            df = pd.DataFrame(assets, columns=["ID", "Filename", "pHash", "Registered At"])
            df["pHash"] = df["pHash"].apply(lambda x: x[:16] + "…")
            st.dataframe(df, use_container_width=True, hide_index=True, height=320)

            st.markdown("<br>", unsafe_allow_html=True)
            del_col1, del_col2 = st.columns([1, 2])
            with del_col1:
                del_id = st.number_input("Asset ID to remove", min_value=1, step=1, label_visibility="collapsed")
            with del_col2:
                if st.button("🗑️  Remove Asset", use_container_width=True):
                    delete_asset(int(del_id))
                    st.warning(f"Asset ID {del_id} removed.")
                    st.rerun()
        else:
            st.markdown("""
            <div style="text-align:center; padding:3rem 0; color:#AAA; font-size:0.9rem">
                <div style="font-size:2.5rem; margin-bottom:0.8rem">🗄️</div>
                No assets registered yet.<br>Upload official sports images on the left.
            </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="
    border-top: 1px solid #DEE2E6;
    padding: 1rem 0 0.5rem 0;
    text-align: center;
    font-size: 0.72rem;
    color: #AAA;
    letter-spacing: 0.08em;
    text-transform: uppercase;
">
    Sports Media Provenance Intelligence · Powered by pHash + OpenCV + SQLite
    &nbsp;|&nbsp; Unauthorized reproduction of registered assets is subject to legal action.
</div>""", unsafe_allow_html=True)
