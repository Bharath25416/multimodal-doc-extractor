"""Tests for multimodal extraction, PDF/image handling, persistence, and CSV helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pymupdf
import pandas as pd
import pytest
from PIL import Image

from app import (
    _build_document_csv,
    _build_history_csv,
    _dataframe_to_line_items,
    _line_items_to_dataframe,
)
from extractor import (
    delete_document,
    extract_document,
    get_database_url,
    get_document,
    list_documents,
    prepare_document_pages,
    record_to_extracted_document,
    save_document,
)
from schemas import ExtractedDocument, LineItem


def _make_image_bytes(fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (120, 80), color=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_pdf_bytes(num_pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page(width=300, height=400)
        page.insert_text((36, 60), f"Invoice Page {idx + 1}")
    raw = doc.tobytes()
    doc.close()
    return raw


class _FakeStructuredRunnable:
    def __init__(self, result: ExtractedDocument) -> None:
        self._result = result
        self.received_messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> ExtractedDocument:
        self.received_messages = messages
        return self._result


class _FakeLLM:
    def __init__(self, result: ExtractedDocument) -> None:
        self.result = result
        self.schema_arg: Any = None
        self.runnable = _FakeStructuredRunnable(result)

    def with_structured_output(self, schema: Any) -> _FakeStructuredRunnable:
        self.schema_arg = schema
        return self.runnable


class TestMediaPreparation:
    @pytest.mark.parametrize(
        ("filename", "fmt"),
        [("receipt.png", "PNG"), ("photo.jpg", "JPEG"), ("scan.webp", "WEBP")],
    )
    def test_prepare_supported_images(self, filename: str, fmt: str) -> None:
        pages = prepare_document_pages(_make_image_bytes(fmt), filename)
        assert len(pages) == 1
        assert pages[0].page_number == 1
        assert pages[0].image.size == (120, 80)
        assert len(pages[0].payload_bytes) > 0

    def test_prepare_pdf_renders_pages_and_respects_max_pages(self) -> None:
        pdf_bytes = _make_pdf_bytes(num_pages=3)
        pages = prepare_document_pages(pdf_bytes, "invoice.pdf", max_pages=2, pdf_dpi=150)
        assert len(pages) == 2
        assert [p.page_number for p in pages] == [1, 2]
        assert all(p.mime_type == "image/png" for p in pages)

    def test_rejects_empty_and_unsupported_files(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            prepare_document_pages(b"", "empty.png")
        with pytest.raises(ValueError, match="Unsupported"):
            prepare_document_pages(b"hello", "notes.txt")


class TestExtractionAndPersistence:
    def test_extract_document_with_fake_llm_and_pdf(self) -> None:
        sample = ExtractedDocument(
            document_type="Tax Invoice",
            vendor_name="Northwind Traders",
            invoice_or_receipt_number="NW-42",
            document_date="Dec 01, 2026",
            currency="$",
            subtotal=200.00,
            tax_amount=20.00,
            total_amount=220.00,
            payment_method="Wire Transfer",
            line_items=[
                LineItem(
                    description="Cloud Hosting",
                    quantity=2,
                    unit_price=100.00,
                    line_total=200.00,
                )
            ],
        )
        fake_llm = _FakeLLM(sample)
        outcome = extract_document(
            _make_pdf_bytes(num_pages=2),
            "northwind.pdf",
            llm=fake_llm,
        )

        assert fake_llm.schema_arg is ExtractedDocument
        assert len(outcome.pages) == 2
        human_msg = fake_llm.runnable.received_messages[1]
        image_blocks = [b for b in human_msg.content if b.get("type") == "image_url"]
        assert len(image_blocks) == 2
        assert outcome.validation.is_valid is True
        assert outcome.validation.normalized_document.currency == "USD"
        assert outcome.validation.normalized_document.document_date == "2026-12-01"

    def test_sqlite_crud_roundtrip(self, tmp_path: Path) -> None:
        db_file = tmp_path / "nested" / "test_invoices.db"
        db_url = f"sqlite:///{db_file.as_posix()}"

        sample = ExtractedDocument(
            document_type="receipt",
            vendor_name="Bean Roasters",
            invoice_or_receipt_number="R-99",
            document_date="2026-11-10",
            currency="USD",
            subtotal=10.00,
            tax_amount=1.00,
            total_amount=11.00,
            line_items=[
                LineItem(description="Espresso", quantity=2, unit_price=5.00, line_total=10.00)
            ],
        )
        validation = extract_document(
            _make_image_bytes("PNG"),
            "coffee.png",
            llm=_FakeLLM(sample),
        ).validation

        rec_id = save_document(
            validation,
            source_filename="coffee.png",
            database_url=db_url,
        )
        assert db_file.exists()

        fetched = get_document(rec_id, database_url=db_url)
        assert fetched is not None
        assert fetched["vendor_name"] == "Bean Roasters"
        assert len(fetched["line_items"]) == 1

        # Update existing record
        updated_doc = record_to_extracted_document(fetched)
        updated_doc.notes = "Verified by finance"
        from validator import validate_document

        save_document(
            validate_document(updated_doc),
            source_filename="coffee.png",
            database_url=db_url,
            record_id=rec_id,
        )
        refetched = get_document(rec_id, database_url=db_url)
        assert refetched is not None
        assert refetched["notes"] == "Verified by finance"

        all_docs = list_documents(database_url=db_url)
        assert len(all_docs) == 1

        # CSV helpers smoke check
        doc_csv = _build_document_csv(validate_document(updated_doc), "coffee.png").decode("utf-8")
        assert "Bean Roasters" in doc_csv
        assert "Espresso" in doc_csv
        hist_csv = _build_history_csv(all_docs).decode("utf-8")
        assert "coffee.png" in hist_csv

        assert delete_document(rec_id, database_url=db_url) is True
        assert list_documents(database_url=db_url) == []

    def test_get_database_url_normalizes_postgres_scheme(self) -> None:
        assert (
            get_database_url("postgres://user:pass@host:5432/db")
            == "postgresql://user:pass@host:5432/db"
        )

    def test_line_item_dataframe_roundtrip(self) -> None:
        items = [
            LineItem(description="Item A", quantity=2, unit_price=12.5, line_total=25.0)
        ]
        df = _line_items_to_dataframe(items)
        assert list(df.columns) == ["description", "quantity", "unit_price", "line_total"]
        parsed = _dataframe_to_line_items(df)
        assert parsed == items

        empty_df = _line_items_to_dataframe([])
        assert isinstance(empty_df, pd.DataFrame)
        assert _dataframe_to_line_items(empty_df) == []
