# AI-Based Sports Media Misuse Detection & Tracking System

A professional Streamlit application for detecting unauthorized use of sports media assets using perceptual hashing (pHash), OpenCV, and SQLite.

---

## Features

- **Perceptual Hash (pHash)** — detects visually similar images even after cropping, filtering, or minor edits
- **OpenCV preprocessing** — 32×32 grayscale resize pipeline for robust hash generation
- **SQLite database** — lightweight, zero-config storage for all registered originals
- **Bento box UI** — clean, high-end corporate aesthetic with Times New Roman typography
- **Radial gauge chart** — matplotlib-powered similarity score visualizer
- **Three-tier status system:**
  - 🔴 ≥ 85% → Unauthorized Usage Detected
  - 🟡 65–85% → Suspicious Match (Review Required)
  - ⚫ < 65% → No Match Found

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Usage

### Asset Management Tab
1. Upload official/original sports images (JPG, PNG, WEBP, BMP)
2. Click **Register in Database** — the system computes and stores the pHash
3. View all registered assets in the database table

### Analysis Hub Tab
1. Upload a suspect image
2. The system immediately computes its pHash and compares against all registered originals
3. View:
   - Status banner (Misuse / Suspicious / Safe)
   - Side-by-side image comparison
   - Radial gauge with similarity percentage
   - Raw pHash strings for both images

---

## Technical Details

| Component        | Technology                     |
|-----------------|--------------------------------|
| UI Framework    | Streamlit                      |
| Image Hashing   | imagehash (pHash, 16×16 = 256 bits) |
| Preprocessing   | OpenCV (resize to 32×32, grayscale) |
| Similarity      | Hamming distance → exponential decay curve |
| Database        | SQLite (`sports_media_provenance.db`) |
| Charts          | Matplotlib (polar gauge)       |

### Similarity Formula

```
similarity = 100 × exp(−2.5 × (hamming_distance / (hash_bits / 2)))
```

- Distance 0 → 100% (identical)
- Distance ~10 → ~88% (minor modification)
- Distance ~25 → ~70% (moderate change)
- Distance ~50+ → <30% (unrelated image)

---

## File Structure

```
sports_misuse_detector/
├── app.py                        # Main Streamlit application (all-in-one)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── sports_media_provenance.db    # Auto-created SQLite database on first run
```

---

## Color Palette

| Role              | Color                          |
|-------------------|-------------------------------|
| Background        | `#F8F9FA` — Light Gray White  |
| Primary UI        | `#343A40` — Charcoal          |
| Misuse / High     | `#800000` — Burgundy Red      |
| Suspicious / Mid  | `#FFBF00` — Deep Amber        |
| Safe / Low        | `#ADB5BD` — Muted Gray        |
