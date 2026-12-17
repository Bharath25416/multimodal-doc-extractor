"""Deterministic unit tests for schemas and validator modules."""

from __future__ import annotations

import math

import pytest

from schemas import ExtractedDocument, LineItem
from validator import (
    normalize_currency,
    normalize_date,
    normalize_document_type,
    normalize_number,
    validate_document,
)


class TestNormalizers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("$", "USD"),
            ("US$", "USD"),
            ("€", "EUR"),
            ("£", "GBP"),
            ("₹", "INR"),
            ("Rs.", "INR"),
            ("  usd ", "USD"),
            ("eur", "EUR"),
            ("C$", "CAD"),
            (None, None),
            ("   ", None),
        ],
    )
    def test_normalize_currency(self, raw: str | None, expected: str | None) -> None:
        assert normalize_currency(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (12.345, 12.35),
            (10, 10.0),
            ("$1,234.50", 1234.5),
            ("1.234,56", 1234.56),
            ("45,67", 45.67),
            ("(45.00)", -45.0),
            ("USD 99.95", 99.95),
            ("", None),
            (None, None),
            (True, None),
            (math.nan, None),
            (math.inf, None),
        ],
    )
    def test_normalize_number(self, raw: object, expected: float | None) -> None:
        assert normalize_number(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2025-12-31", "2025-12-31"),
            ("12/31/2025", "2025-12-31"),
            ("31 Dec 2025", "2025-12-31"),
            ("1st Jan 2026", "2026-01-01"),
            ("unparsed-date", "unparsed-date"),
            (None, None),
        ],
    )
    def test_normalize_date(self, raw: str | None, expected: str | None) -> None:
        assert normalize_date(raw) == expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Tax Invoice", "invoice"),
            ("Sales Receipt", "receipt"),
            ("Credit Memo", "credit_note"),
            (None, "other"),
        ],
    )
    def test_normalize_document_type(self, raw: str | None, expected: str) -> None:
        assert normalize_document_type(raw) == expected


class TestValidateDocument:
    def test_valid_invoice_passes_without_warnings(self) -> None:
        doc = ExtractedDocument(
            document_type="Tax Invoice",
            vendor_name="Acme Supplies Inc.",
            invoice_or_receipt_number="INV-1001",
            document_date="Jan 15, 2026",
            currency="$",
            subtotal=125.00,
            tax_amount=10.00,
            total_amount=135.00,
            payment_method="Credit Card",
            line_items=[
                LineItem(
                    description="Widget A",
                    quantity=2,
                    unit_price=50.00,
                    line_total=100.00,
                ),
                LineItem(
                    description="Widget B",
                    quantity=1,
                    unit_price=25.00,
                    line_total=25.00,
                ),
            ],
        )

        result = validate_document(doc)
        assert result.is_valid is True
        assert result.warnings == []
        assert result.computed_line_items_sum == 125.00
        assert result.computed_subtotal_plus_tax == 135.00
        assert result.normalized_document.currency == "USD"
        assert result.normalized_document.document_date == "2026-01-15"
        assert result.normalized_document.document_type == "invoice"

    def test_flags_line_item_and_total_discrepancies(self) -> None:
        doc = ExtractedDocument(
            document_type="invoice",
            vendor_name="Bad Math Co.",
            currency="EUR",
            subtotal=100.00,
            tax_amount=10.00,
            total_amount=120.00,
            line_items=[
                LineItem(
                    description="Item 1",
                    quantity=3,
                    unit_price=30.00,
                    line_total=95.00,
                )
            ],
        )

        result = validate_document(doc)
        assert result.is_valid is False
        codes = {issue.code for issue in result.issues}
        assert "LINE_ITEM_MISMATCH" in codes
        assert "SUBTOTAL_MISMATCH" in codes
        assert "TOTAL_MISMATCH" in codes
        assert len(result.warnings) == 3

    def test_infers_missing_line_total_and_checks_total_when_subtotal_missing(self) -> None:
        doc = ExtractedDocument(
            document_type="receipt",
            vendor_name="Corner Cafe",
            currency="£",
            subtotal=None,
            tax_amount=2.00,
            total_amount=15.00,
            line_items=[
                LineItem(
                    description="Coffee",
                    quantity=2,
                    unit_price=5.00,
                    line_total=None,
                )
            ],
        )

        result = validate_document(doc)
        assert result.is_valid is False
        codes = {issue.code for issue in result.issues}
        assert "LINE_TOTAL_INFERRED" in codes
        assert "LINE_ITEMS_VS_TOTAL_MISMATCH" in codes
        assert result.computed_line_items_sum == 10.00

    def test_credit_note_allows_negative_amounts(self) -> None:
        doc = ExtractedDocument(
            document_type="credit_note",
            vendor_name="Acme Supplies Inc.",
            currency="USD",
            subtotal=-50.00,
            tax_amount=-5.00,
            total_amount=-55.00,
            line_items=[
                LineItem(
                    description="Returned item",
                    quantity=1,
                    unit_price=-50.00,
                    line_total=-50.00,
                )
            ],
        )

        result = validate_document(doc)
        assert result.is_valid is True
        assert result.warnings == []
