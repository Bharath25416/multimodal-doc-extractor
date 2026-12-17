# Multimodal Invoice, Receipt & Document Extractor

A modular Streamlit application that extracts structured financial data from uploaded images and multi-page PDFs using **Google Gemini (`gemini-3.5-flash-lite`)** via `langchain-google-genai`, enforces **Pydantic v2** structured outputs, runs **deterministic arithmetic and normalization audits**, and persists reviewed records to **SQLite** or **PostgreSQL** with one-click **CSV export**.

Built by **C. Bharath** — [github.com/Bharath25416/multimodal-doc-extractor](https://github.com/Bharath25416/multimodal-doc-extractor)

---

## Key Features

- **Multimodal Document Ingestion (`extractor.py`)**
  - Supports image uploads (`.png`, `.jpg`, `.jpeg`, `.webp`) decoded with Pillow (`ImageOps.exif_transpose` for orientation correction) and `.pdf` documents rendered page-by-page via PyMuPDF (`pymupdf`) with configurable DPI and page limits.
  - Calls `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` with `.with_structured_output(ExtractedDocument)` and inline base64 page images across all rendered pages.
- **Pydantic v2 Structured Schema (`schemas.py`)**
  - `LineItem`: `description`, `quantity`, `unit_price`, `line_total`.
  - `ExtractedDocument`: `document_type`, `vendor_name`, `invoice_or_receipt_number`, `document_date`, `currency`, `subtotal`, `tax_amount`, `total_amount`, `payment_method`, `notes`, and `line_items`.
  - `ValidationIssue` & `ValidationResult`: structured audit issues (`info`, `warning`, `error`), computed sums, and human-readable warning summaries.
- **Deterministic Normalization & Arithmetic Audits (`validator.py`)**
  - **Normalization**: Standardizes currency symbols/codes (`$`, `US$`, `€`, `£`, `₹`, `Rs.`, `¥`, `C$`, `A$`, `S$`, etc.) to uppercase ISO-style codes, parses US/European number formats and parenthesized negatives with `Decimal` (`ROUND_HALF_UP`), standardizes common date formats to `YYYY-MM-DD`, and maps document type aliases (e.g., `"Tax Invoice"` → `"invoice"`, `"Sales Receipt"` → `"receipt"`, `"Credit Memo"` → `"credit_note"`).
  - **Arithmetic Checks** (default tolerance `±0.02`):
    - Line-item consistency: `quantity * unit_price` vs. `line_total` (`LINE_ITEM_MISMATCH`), or infers `line_total` into the sum when missing (`LINE_TOTAL_INFERRED`).
    - Subtotal verification: sum of line items vs. `subtotal` (`SUBTOTAL_MISMATCH`).
    - Grand total verification: `subtotal + tax_amount` vs. `total_amount` (`TOTAL_MISMATCH`), or `line_items_sum + tax_amount` vs. `total_amount` when `subtotal` is absent (`LINE_ITEMS_VS_TOTAL_MISMATCH`).
    - Completeness & sign sanity checks: flags missing vendor (`MISSING_VENDOR`), missing total (`MISSING_TOTAL`), and unexpected negative values (`NEGATIVE_HEADER_AMOUNT`, `NEGATIVE_LINE_VALUE`, exempted for `credit_note`).
- **Database Persistence (`extractor.py`)**
  - SQLAlchemy 2.0 ORM (`DocumentRecord` and `LineItemRecord` with cascade deletion) supporting **SQLite** by default (`sqlite:///data/invoices.db`, auto-creating parent directories) or **PostgreSQL** via `DATABASE_URL` (automatically normalizing `postgres://` to `postgresql://`).
- **Interactive Review UI & CSV Export (`app.py`)**
  - **Extract & Review Tab**: Upload and preview single- or multi-page documents, run Gemini extraction, inspect audit metrics (`Computed Line Sum`, `Subtotal + Tax`, `Extracted Total`) and flagged warnings, edit header fields and line items in a dynamic `st.data_editor` table, re-validate edits live, save/update records in the database, and download a flattened document CSV (`<filename>_extracted.csv`).
  - **Database History Tab**: View saved records and audit KPIs, load any historical record back into the review editor, delete records, or export individual records or full extraction history to CSV.

---

## Architecture Overview

```text
Upload (PNG / JPG / WEBP / PDF)
   │
   ▼
prepare_document_pages()  ──► Pillow (EXIF transpose) / PyMuPDF page rendering
   │
   ▼
extract_document()        ──► ChatGoogleGenerativeAI ("gemini-3.5-flash-lite")
   │                          .with_structured_output(ExtractedDocument)
   ▼
validate_document()       ──► Deterministic normalization & arithmetic audits
   │
   ▼
Streamlit Review UI       ──► Editable header fields & st.data_editor table
   │
   ├──► save_document()   ──► SQLAlchemy (SQLite default / PostgreSQL via DATABASE_URL)
   └──► CSV Download      ──► Per-document or full-history CSV export
```

---

## Project Structure

```text
multimodal-doc-extractor/
├── app.py                  # Streamlit UI (Extract & Review, Database History, CSV export)
├── extractor.py            # Media prep, Gemini structured extraction, SQLAlchemy CRUD
├── validator.py            # Deterministic normalization and arithmetic audit rules
├── schemas.py              # Pydantic v2 models (LineItem, ExtractedDocument, ValidationResult)
├── tests/
│   ├── test_extractor.py   # Media prep, mocked LLM extraction, SQLite CRUD, CSV helper tests
│   └── test_validator.py   # Currency/number/date normalizers and audit rule tests
├── pyproject.toml          # Pytest configuration
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template (API key & DATABASE_URL)
└── .gitignore              # Excludes .venv/, .env, data/, caches
```

---

## Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Bharath25416/multimodal-doc-extractor.git
cd multimodal-doc-extractor
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **PostgreSQL note:** If you plan to connect to PostgreSQL instead of the default SQLite database, install a PostgreSQL driver such as `psycopg2-binary` (or `psycopg`) in your virtual environment.

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY=your_google_api_key_here
DATABASE_URL=sqlite:///data/invoices.db
```

- `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) is required for live extraction; you can also paste it directly into the Streamlit sidebar at runtime.
- `DATABASE_URL` defaults to `sqlite:///data/invoices.db` if omitted. For PostgreSQL, use a standard SQLAlchemy connection string (e.g., `postgresql+psycopg2://user:password@localhost:5432/invoices`).

### 5. Run the Application

```bash
streamlit run app.py
```

---

## Running Tests

The unit and integration test suite covers deterministic normalizers, arithmetic discrepancy detection, image/PDF page preparation, mocked structured extraction, SQLite persistence CRUD, and CSV export helpers (no live Gemini API key required):

```bash
pytest -v
```

---

## Tech Stack

- **LLM & Orchestration:** Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai`
- **Validation & Schemas:** Pydantic v2 (`schemas.py`) + deterministic Python `Decimal` / regex checks (`validator.py`)
- **Document & Image Processing:** PyMuPDF (`pymupdf`) & Pillow (`PIL`)
- **Database Layer:** SQLAlchemy 2.0 (SQLite default / PostgreSQL via `DATABASE_URL`)
- **Frontend & Data Export:** Streamlit (`st.data_editor`, `st.download_button`) & `pandas`
- **Testing:** `pytest`
