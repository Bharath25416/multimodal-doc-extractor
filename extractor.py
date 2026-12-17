"""Multimodal document extraction via Gemini and SQLAlchemy persistence."""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pymupdf
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image, ImageOps
from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    selectinload,
)

from schemas import ExtractedDocument, LineItem, ValidationResult
from validator import validate_document

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DATABASE_URL = "sqlite:///data/invoices.db"

IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
SUPPORTED_EXTENSIONS = set(IMAGE_MIME_TYPES) | {".pdf"}

EXTRACTION_SYSTEM_PROMPT = (
    "You are a precision financial document extraction engine. "
    "Extract header fields and every visible line item from the provided "
    "invoice, receipt, or financial document images.\n"
    "Rules:\n"
    "- Only report values clearly present on the document; use null if absent.\n"
    "- Preserve exact descriptions and numeric values without guessing.\n"
    "- Format document_date as YYYY-MM-DD whenever the date is unambiguous.\n"
    "- Use ISO 4217 3-letter currency codes (e.g., USD, EUR, GBP, INR) when identifiable.\n"
    "- Capture subtotal, tax_amount, and total_amount separately when shown."
)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for persisted documents."""


class DocumentRecord(Base):
    """Persisted invoice, receipt, or document header and audit metadata."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    model_name: Mapped[str] = mapped_column(
        String(100), nullable=False, default=DEFAULT_MODEL
    )
    document_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="other"
    )
    vendor_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    invoice_or_receipt_number: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    document_date: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    currency: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    subtotal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tax_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    payment_method: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_valid: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    line_items: Mapped[list[LineItemRecord]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="LineItemRecord.line_order",
    )


class LineItemRecord(Base):
    """Persisted line item belonging to a DocumentRecord."""

    __tablename__ = "line_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    line_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    unit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    line_total: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    document: Mapped[DocumentRecord] = relationship(back_populates="line_items")


@dataclass
class PreparedPage:
    """A single rendered or decoded document page ready for preview and LLM input."""

    page_number: int
    image: Image.Image
    payload_bytes: bytes
    mime_type: str


@dataclass
class ExtractionOutcome:
    """Combined extraction, validation, and rendered preview pages."""

    raw_document: ExtractedDocument
    validation: ValidationResult
    pages: list[PreparedPage]
    model_name: str


def get_database_url(database_url: Optional[str] = None) -> str:
    """Resolve and normalize the SQLAlchemy database URL."""
    url = (database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL).strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def _ensure_sqlite_directory(database_url: str) -> None:
    """Create parent directories for file-backed SQLite databases."""
    if not database_url.startswith("sqlite:///"):
        return
    db_path = database_url[len("sqlite:///") :]
    if not db_path or db_path == ":memory:":
        return
    Path(db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create a configured SQLAlchemy Engine for SQLite or PostgreSQL."""
    resolved_url = get_database_url(database_url)
    _ensure_sqlite_directory(resolved_url)
    connect_args = {"check_same_thread": False} if resolved_url.startswith("sqlite") else {}
    return create_engine(resolved_url, pool_pre_ping=True, connect_args=connect_args)


def init_db(database_url: Optional[str] = None) -> Engine:
    """Initialize database tables if they do not exist and return the engine."""
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)
    return engine


def _pil_to_bytes(image: Image.Image, mime_type: str) -> tuple[bytes, str]:
    """Encode a PIL Image into bytes matching the target MIME type."""
    buf = io.BytesIO()
    if mime_type == "image/jpeg":
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        rgb.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), "image/jpeg"
    if mime_type == "image/webp":
        target = image.convert("RGBA") if image.mode == "P" else image
        target.save(buf, format="WEBP", quality=92)
        return buf.getvalue(), "image/webp"
    target = image.convert("RGB") if image.mode not in {"RGB", "RGBA", "L"} else image
    target.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def prepare_document_pages(
    file_bytes: bytes,
    filename: str,
    *,
    max_pages: int = 10,
    pdf_dpi: int = 200,
) -> list[PreparedPage]:
    """Decode an uploaded image or render PDF pages into PreparedPage objects."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Supported types: {supported}.")

    if ext in IMAGE_MIME_TYPES:
        with Image.open(io.BytesIO(file_bytes)) as raw_img:
            transposed = ImageOps.exif_transpose(raw_img)
            preview = transposed.copy()
        encoded_bytes, mime_type = _pil_to_bytes(preview, IMAGE_MIME_TYPES[ext])
        return [
            PreparedPage(
                page_number=1,
                image=preview,
                payload_bytes=encoded_bytes,
                mime_type=mime_type,
            )
        ]

    pages: list[PreparedPage] = []
    zoom = pdf_dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf_doc:
        if pdf_doc.page_count == 0:
            raise ValueError("The uploaded PDF contains no pages.")
        limit = min(pdf_doc.page_count, max_pages) if max_pages > 0 else pdf_doc.page_count
        for idx in range(limit):
            page = pdf_doc.load_page(idx)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            png_bytes = pix.tobytes("png")
            with Image.open(io.BytesIO(png_bytes)) as img:
                preview = img.copy()
            pages.append(
                PreparedPage(
                    page_number=idx + 1,
                    image=preview,
                    payload_bytes=png_bytes,
                    mime_type="image/png",
                )
            )
    return pages


def _build_multimodal_messages(pages: list[PreparedPage]) -> list[SystemMessage | HumanMessage]:
    """Build LangChain system and human messages with inline base64 page images."""
    content_blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Extract the structured invoice, receipt, or document data across "
                f"all {len(pages)} page(s) below."
            ),
        }
    ]
    for page in pages:
        b64 = base64.b64encode(page.payload_bytes).decode("ascii")
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{page.mime_type};base64,{b64}"},
            }
        )
    return [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=content_blocks),
    ]


def _resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve Google Gemini API key from argument or environment."""
    resolved = (
        api_key
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    ).strip()
    if not resolved:
        raise ValueError(
            "Google API key is required. Set GOOGLE_API_KEY in .env or enter it in the UI."
        )
    return resolved


def extract_document(
    file_bytes: bytes,
    filename: str,
    *,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_pages: int = 10,
    pdf_dpi: int = 200,
    llm: Optional[Any] = None,
) -> ExtractionOutcome:
    """Extract and deterministically validate an image or PDF document via Gemini."""
    pages = prepare_document_pages(
        file_bytes,
        filename,
        max_pages=max_pages,
        pdf_dpi=pdf_dpi,
    )

    model = llm
    if model is None:
        resolved_key = _resolve_api_key(api_key)
        model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=resolved_key,
            temperature=temperature,
        )

    structured_llm = model.with_structured_output(ExtractedDocument)
    messages = _build_multimodal_messages(pages)
    raw_result = structured_llm.invoke(messages)

    if isinstance(raw_result, ExtractedDocument):
        raw_doc = raw_result
    elif isinstance(raw_result, dict):
        raw_doc = ExtractedDocument.model_validate(raw_result)
    else:
        raise TypeError(f"Unexpected structured output type: {type(raw_result)!r}")

    validation = validate_document(raw_doc)
    return ExtractionOutcome(
        raw_document=raw_doc,
        validation=validation,
        pages=pages,
        model_name=model_name,
    )


def _serialize_record(record: DocumentRecord) -> dict[str, Any]:
    """Convert an ORM DocumentRecord and its line items into a plain dict."""
    try:
        warnings = json.loads(record.warnings_json or "[]")
    except json.JSONDecodeError:
        warnings = []

    return {
        "id": record.id,
        "source_filename": record.source_filename,
        "model_name": record.model_name,
        "document_type": record.document_type,
        "vendor_name": record.vendor_name,
        "invoice_or_receipt_number": record.invoice_or_receipt_number,
        "document_date": record.document_date,
        "currency": record.currency,
        "subtotal": record.subtotal,
        "tax_amount": record.tax_amount,
        "total_amount": record.total_amount,
        "payment_method": record.payment_method,
        "notes": record.notes,
        "is_valid": record.is_valid,
        "warnings": warnings,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "line_items": [
            {
                "description": item.description,
                "quantity": item.quantity,
                "unit_price": item.unit_price,
                "line_total": item.line_total,
            }
            for item in record.line_items
        ],
    }


def save_document(
    validation: ValidationResult,
    *,
    source_filename: str,
    model_name: str = DEFAULT_MODEL,
    database_url: Optional[str] = None,
    record_id: Optional[int] = None,
) -> int:
    """Persist or update a validated document and its line items in the database."""
    engine = init_db(database_url)
    doc = validation.normalized_document
    warnings_json = json.dumps(validation.warnings)

    with Session(engine) as session:
        if record_id is not None:
            record = session.get(DocumentRecord, record_id)
            if record is None:
                raise ValueError(f"Document record {record_id} not found.")
            record.line_items.clear()
        else:
            record = DocumentRecord(
                source_filename=source_filename,
                model_name=model_name,
            )
            session.add(record)

        record.source_filename = source_filename
        record.model_name = model_name
        record.document_type = doc.document_type
        record.vendor_name = doc.vendor_name
        record.invoice_or_receipt_number = doc.invoice_or_receipt_number
        record.document_date = doc.document_date
        record.currency = doc.currency
        record.subtotal = doc.subtotal
        record.tax_amount = doc.tax_amount
        record.total_amount = doc.total_amount
        record.payment_method = doc.payment_method
        record.notes = doc.notes
        record.is_valid = validation.is_valid
        record.warnings_json = warnings_json

        for idx, item in enumerate(doc.line_items):
            record.line_items.append(
                LineItemRecord(
                    line_order=idx,
                    description=item.description,
                    quantity=item.quantity,
                    unit_price=item.unit_price,
                    line_total=item.line_total,
                )
            )

        session.commit()
        session.refresh(record)
        return record.id


def list_documents(
    database_url: Optional[str] = None,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return recent saved documents ordered newest first."""
    engine = init_db(database_url)
    with Session(engine) as session:
        stmt = (
            select(DocumentRecord)
            .options(selectinload(DocumentRecord.line_items))
            .order_by(desc(DocumentRecord.created_at), desc(DocumentRecord.id))
            .limit(limit)
        )
        records = session.scalars(stmt).all()
        return [_serialize_record(record) for record in records]


def get_document(
    record_id: int,
    database_url: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single saved document by ID."""
    engine = init_db(database_url)
    with Session(engine) as session:
        stmt = (
            select(DocumentRecord)
            .options(selectinload(DocumentRecord.line_items))
            .where(DocumentRecord.id == record_id)
        )
        record = session.scalar(stmt)
        return _serialize_record(record) if record is not None else None


def delete_document(
    record_id: int,
    database_url: Optional[str] = None,
) -> bool:
    """Delete a saved document and its line items by ID."""
    engine = init_db(database_url)
    with Session(engine) as session:
        record = session.get(DocumentRecord, record_id)
        if record is None:
            return False
        session.delete(record)
        session.commit()
        return True


def record_to_extracted_document(record: dict[str, Any]) -> ExtractedDocument:
    """Convert a serialized database record dictionary back into ExtractedDocument."""
    return ExtractedDocument(
        document_type=record.get("document_type") or "other",
        vendor_name=record.get("vendor_name"),
        invoice_or_receipt_number=record.get("invoice_or_receipt_number"),
        document_date=record.get("document_date"),
        currency=record.get("currency"),
        subtotal=record.get("subtotal"),
        tax_amount=record.get("tax_amount"),
        total_amount=record.get("total_amount"),
        payment_method=record.get("payment_method"),
        notes=record.get("notes"),
        line_items=[LineItem(**item) for item in record.get("line_items", [])],
    )
