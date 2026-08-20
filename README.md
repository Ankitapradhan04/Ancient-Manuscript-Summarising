# Ancient Manuscript Summarisation & Translation

A Flask web application for digitizing, reading, translating, and summarising
Sanskrit (Devanāgarī) manuscripts — built entirely with free, open-source tools.

**Pipeline:** OpenCV image preprocessing → **EasyOCR** (deep-learning OCR) →
Sanskrit–English dictionary lookup → readable / non-readable classification →
English translation & summary generation.

---

## What changed from the previous version

### Bug fix: pipeline crashing on real manuscript images
The pipeline worked fine on small synthetic demo pages but **crashed with no
error message on realistic, full-resolution manuscript scans** (e.g.
3000×4200 photos). The cause: EasyOCR running at full resolution on a large
image can exceed available memory, and the OS kills the process outright
(`SIGKILL`) — this is *not* a catchable Python exception, so it looked like
the pipeline simply died with no explanation.

**Fix:** every image is now downscaled (longest side capped at 2000px by
default, configurable via `MAX_IMAGE_DIMENSION` in `config.py`) before any
processing runs, with a second safety cap passed directly to EasyOCR's
detector (`canvas_size`). This was verified by reproducing the crash on a
3000×4200 test image (confirmed OOM-killed), applying the fix, and
re-running the identical test (now completes in ~45 seconds instead of
crashing).

### Extraction, translation, and summary improvements
- **OCR decoding**: switched EasyOCR from its default `greedy` decoder to
  `beamsearch`, which trades a little speed for meaningfully better
  recognition accuracy — worth it for historically valuable, often-degraded
  text.
- **Faint-ink detection**: loosened the detector's `text_threshold` and
  `low_text` thresholds so faded/light manuscript ink is less likely to be
  missed entirely.
- **Dictionary matching bug fix**: added Unicode NFC normalization to every
  token before lookup. Devanagari text can be represented by different
  underlying Unicode code-point sequences for the same visual glyph
  (composed vs. decomposed forms) — without normalizing both the OCR output
  and the dictionary to the same form, visually identical words could
  silently fail to match.
- **OCR noise filtering**: tokens with no Devanagari characters at all
  (stray punctuation/symbols the detector occasionally misreads) are now
  filtered out before they pollute the extracted-word list or summary.
- **Summary readability**: summaries are now grouped and written one
  sentence per manuscript line, instead of one long comma-joined run-on
  sentence for the whole page.

### OCR engine swap (from the version before that)
The OCR engine was swapped from **Tesseract to EasyOCR**. EasyOCR is a
free, open-source, deep-learning OCR library (PyTorch-based, CRAFT text
detector + CRNN recognizer) that:

- explicitly supports the **Devanāgarī script** (via its Hindi `hi` language
  model — Sanskrit and Hindi share the same glyph set, which is what OCR
  actually reads),
- is generally more robust on noisy, degraded, or unevenly-lit scans than
  Tesseract's classical pipeline (this matters a lot for old manuscripts),
- returns genuine **per-region confidence scores** natively, which is
  exactly what the readable/non-readable classification needs,
- does its **own text detection**, so the hand-rolled projection-profile
  word segmentation from the Tesseract version was removed — EasyOCR's
  neural detector does that job more reliably on irregular manuscript
  layouts.

This was tested end-to-end during development: EasyOCR correctly read
clean synthetic manuscript pages with 55–68% average confidence and
correctly flagged heavily degraded pages with confidence as low as 8–34%,
which is exactly the signal separation the readability classifier needs.

## 1. What's included

```
ancient-manuscript-summarisation/
├── app.py                     # Flask app + all routes
├── config.py                  # Paths, thresholds, EasyOCR settings
├── models.py                  # SQLAlchemy models
├── requirements.txt
├── processing/
│   ├── image_processor.py     # OpenCV: denoise, contrast, deskew
│   ├── ocr_engine.py          # EasyOCR wrapper (replaces Tesseract)
│   ├── translator.py          # dictionary lookup + English summary builder
│   └── pipeline.py            # orchestrates the full per-manuscript pipeline
├── scripts/
│   ├── seed_dictionary.py     # imports data/sanskrit_dictionary_seed.csv into the DB
│   ├── batch_process.py       # processes every image in static/uploads/manuscripts/
│   ├── generate_demo_manuscripts.py   # synthetic sample pages (demo/testing only)
│   └── download_archive_org.py        # pulls real public-domain manuscripts
├── data/sanskrit_dictionary_seed.csv  # curated Sanskrit–English lexicon (140 entries)
├── templates/                 # Jinja2 templates, red/brown/cream minimalist theme
├── static/css/style.css
└── static/uploads/manuscripts/        # <- put your manuscript images here
```

## 2. Setup

### Requirements (all free)
- Python 3.10+
- No system-level OCR install needed — EasyOCR's models download automatically
  on first use (from GitHub releases), unlike Tesseract which needed a
  separate OS package + language pack.

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**First run note:** the first time EasyOCR runs (first batch-process or
upload), it downloads its model weights (a few hundred MB) — this needs
an internet connection once. After that it runs fully offline.

**No GPU required.** `config.py` has `EASYOCR_GPU = False` by default, so
it runs on CPU. If you have a CUDA GPU available, set it to `True` for a
significant speed-up on large batches.

### Seed the dictionary
```bash
python scripts/seed_dictionary.py
```

## 3. Loading manuscript images

Either generate synthetic demo pages to see the app working immediately:
```bash
python scripts/generate_demo_manuscripts.py
python scripts/batch_process.py
```

Or pull real public-domain Sanskrit manuscripts from the Internet Archive's
Whish Collection (run on a machine with normal internet access):
```bash
python scripts/download_archive_org.py --count 100
python scripts/batch_process.py
```

## 4. Run the website
```bash
python app.py
```
Visit `http://localhost:5000`. The menu bar has:

- **Home** — landing page with an overview of the pipeline
- **Overview** — dataset/library statistics
- **Dictionary Dataset** — browse/search the Sanskrit–English lexicon
- **Manuscript Database** — grid of every manuscript; click into any one for
  full detail (image, summary, raw OCR text, word-by-word breakdown, and the
  individual review form)
- **Readable / Non-Readable** — pages auto-sorted by classification, with
  human-review overrides taken into account
- **Statistics** — aggregate dashboard: readable/non-readable counts and
  percentages, average OCR confidence, average dictionary match yield,
  manual review counts, breakdown by source
- **Upload & Translate** — upload a new manuscript image and get a live
  English summary
- **Extracted Words** — a global, searchable/filterable table of every word
  OCR'd across every manuscript, with its matched meaning (or unmatched flag)

## 5. How readability is decided

A page is marked **readable** when both are true:
- mean EasyOCR confidence ≥ `READABILITY_CONFIDENCE_THRESHOLD` (default 45)
- fraction of extracted words that matched the dictionary ≥ `READABILITY_MIN_WORD_YIELD` (default 0.15)

Both thresholds live in `config.py`. A human reviewer can always override
the automatic verdict per-manuscript from its detail page; both the
automatic result and the override are kept separately.

## 6. Growing the dictionary

`data/sanskrit_dictionary_seed.csv` ships with ~140 curated, high-frequency
Sanskrit words as a working starting point. Extend it (same CSV columns:
`devanagari,transliteration,english_meaning,part_of_speech,frequency_category`)
and re-run `python scripts/seed_dictionary.py` (safe to re-run — it upserts
by headword). Good free sources for a larger lexicon: the Cologne Digital
Sanskrit Dictionaries, spokensanskrit.org, or the `sanskrit/data` GitHub repo.

## 7. Deployment

Standard Flask + SQLite app — deploys free on Render.com or Railway. No
system package install step needed for OCR (unlike the Tesseract version) —
just make sure the deploy environment has internet access on first boot so
EasyOCR can download its model weights once. Cannot run on GitHub Pages
(static-only, no backend).
