"""Deterministic normalization and arithmetic validation for extracted documents."""

from __future__ import annotations

import math
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Optional

from schemas import ExtractedDocument, LineItem, ValidationIssue, ValidationResult

CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "USD$": "USD",
    "U.S.$": "USD",
    "€": "EUR",
    "EURO": "EUR",
    "EUROS": "EUR",
    "£": "GBP",
    "STG": "GBP",
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "INR": "INR",
    "¥": "JPY",
    "JP¥": "JPY",
    "CN¥": "CNY",
    "RMB": "CNY",
    "C$": "CAD",
    "CA$": "CAD",
    "CAD$": "CAD",
    "A$": "AUD",
    "AU$": "AUD",
    "AUD$": "AUD",
    "S$": "SGD",
    "SGD$": "SGD",
    "HK$": "HKD",
    "NZ$": "NZD",
    "CHF": "CHF",
    "KRW": "KRW",
    "₩": "KRW",
    "₫": "VND",
    "฿": "THB",
    "₱": "PHP",
    "R$": "BRL",
    "ZAR": "ZAR",
    "MX$": "MXN",
}

DOCUMENT_TYPE_ALIASES: dict[str, str] = {
    "tax invoice": "invoice",
    "commercial invoice": "invoice",
    "proforma invoice": "invoice",
    "sales invoice": "invoice",
    "bill": "invoice",
    "cash receipt": "receipt",
    "sales receipt": "receipt",
    "payment receipt": "receipt",
    "pos receipt": "receipt",
    "credit memo": "credit_note",
    "credit note": "credit_note",
    "purchase order": "purchase_order",
    "po": "purchase_order",
}

DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%Y.%m.%d",
    "%d.%m.%Y",
)

DEFAULT_TOLERANCE = 0.02


def normalize_currency(value: Optional[str]) -> Optional[str]:
    """Normalize a currency symbol or code to an uppercase ISO-like code."""
    if value is None:
        return None
    cleaned = re.sub(r"\s+", "", str(value)).upper()
    if not cleaned:
        return None
    if cleaned in CURRENCY_SYMBOL_MAP:
        return CURRENCY_SYMBOL_MAP[cleaned]
    alpha_only = re.sub(r"[^A-Z]", "", cleaned)
    if len(alpha_only) == 3:
        return alpha_only
    return cleaned


def normalize_number(value: Any, *, decimals: int = 2) -> Optional[float]:
    """Parse and round numeric values cleanly from floats, ints, or formatted strings."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        quant = Decimal("10") ** -decimals
        return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))

    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        quant = Decimal("10") ** -decimals
        return float(value.quantize(quant, rounding=ROUND_HALF_UP))

    raw = str(value).strip()
    if not raw:
        return None

    negative = False
    if raw.startswith("(") and raw.endswith(")"):
        negative = True
        raw = raw[1:-1].strip()

    # Strip currency symbols, letters, and whitespace while keeping digits, signs, separators.
    cleaned = re.sub(r"[^\d,.\-+]", "", raw)
    if not cleaned or cleaned in {"-", "+", ".", ","}:
        return None

    # Handle European vs US thousands/decimal separators deterministically.
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            # e.g. "1.234,56"
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            # e.g. "1,234.56"
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in {1, 2}:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")

    try:
        parsed = Decimal(cleaned)
    except InvalidOperation:
        return None

    if negative:
        parsed = -abs(parsed)
    quant = Decimal("10") ** -decimals
    return float(parsed.quantize(quant, rounding=ROUND_HALF_UP))


def normalize_document_type(value: Optional[str]) -> str:
    """Normalize document type labels into consistent lowercase categories."""
    if not value:
        return "other"
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    return DOCUMENT_TYPE_ALIASES.get(cleaned, cleaned.replace(" ", "_"))


def normalize_date(value: Optional[str]) -> Optional[str]:
    """Attempt to normalize common date strings to ISO YYYY-MM-DD format."""
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(value).strip())
    if not cleaned:
        return None

    # Strip ordinal suffixes like 1st, 2nd, 3rd, 4th before parsing.
    candidate = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", r"\1", cleaned, flags=re.IGNORECASE)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(candidate, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return cleaned


def normalize_document(doc: ExtractedDocument) -> ExtractedDocument:
    """Return a cleanly normalized copy of an ExtractedDocument."""
    normalized_items = [
        LineItem(
            description=item.description.strip(),
            quantity=normalize_number(item.quantity, decimals=4),
            unit_price=normalize_number(item.unit_price, decimals=2),
            line_total=normalize_number(item.line_total, decimals=2),
        )
        for item in doc.line_items
        if item.description and item.description.strip()
    ]

    return ExtractedDocument(
        document_type=normalize_document_type(doc.document_type),
        vendor_name=doc.vendor_name.strip() if doc.vendor_name else None,
        invoice_or_receipt_number=(
            doc.invoice_or_receipt_number.strip()
            if doc.invoice_or_receipt_number
            else None
        ),
        document_date=normalize_date(doc.document_date),
        currency=normalize_currency(doc.currency),
        subtotal=normalize_number(doc.subtotal, decimals=2),
        tax_amount=normalize_number(doc.tax_amount, decimals=2),
        total_amount=normalize_number(doc.total_amount, decimals=2),
        payment_method=doc.payment_method.strip() if doc.payment_method else None,
        notes=doc.notes.strip() if doc.notes else None,
        line_items=normalized_items,
    )


def _add_mismatch_issue(
    issues: list[ValidationIssue],
    *,
    code: str,
    field: str,
    expected: float,
    actual: float,
    label: str,
    tolerance: float,
) -> None:
    """Compare expected vs actual amounts and append a warning if outside tolerance."""
    diff = round(actual - expected, 2)
    if abs(diff) > tolerance:
        issues.append(
            ValidationIssue(
                severity="warning",
                code=code,
                field=field,
                expected=expected,
                actual=actual,
                difference=diff,
                message=(
                    f"{label}: expected {expected:.2f}, got {actual:.2f} "
                    f"(difference {diff:+.2f})."
                ),
            )
        )


def validate_document(
    doc: ExtractedDocument,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ValidationResult:
    """Normalize an extracted document and run deterministic arithmetic audits."""
    normalized = normalize_document(doc)
    issues: list[ValidationIssue] = []
    is_credit = normalized.document_type == "credit_note"

    if not normalized.vendor_name:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="MISSING_VENDOR",
                field="vendor_name",
                message="Vendor name is missing.",
            )
        )

    if normalized.total_amount is None:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="MISSING_TOTAL",
                field="total_amount",
                message="Total amount could not be extracted.",
            )
        )

    if not is_credit:
        for field_name in ("subtotal", "tax_amount", "total_amount"):
            val = getattr(normalized, field_name)
            if val is not None and val < 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="NEGATIVE_HEADER_AMOUNT",
                        field=field_name,
                        actual=val,
                        message=f"Unexpected negative {field_name.replace('_', ' ')}: {val:.2f}.",
                    )
                )

    effective_line_totals: list[float] = []
    for idx, item in enumerate(normalized.line_items):
        row_num = idx + 1
        if not is_credit:
            for attr in ("quantity", "unit_price", "line_total"):
                val = getattr(item, attr)
                if val is not None and val < 0:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            code="NEGATIVE_LINE_VALUE",
                            field=f"line_items[{idx}].{attr}",
                            actual=val,
                            message=(
                                f"Line {row_num} ({item.description}) has negative "
                                f"{attr.replace('_', ' ')}: {val}."
                            ),
                        )
                    )

        if item.quantity is not None and item.unit_price is not None:
            expected_line = round(item.quantity * item.unit_price, 2)
            if item.line_total is not None:
                _add_mismatch_issue(
                    issues,
                    code="LINE_ITEM_MISMATCH",
                    field=f"line_items[{idx}].line_total",
                    expected=expected_line,
                    actual=item.line_total,
                    label=f"Line {row_num} ({item.description}) qty * unit_price",
                    tolerance=tolerance,
                )
                effective_line_totals.append(item.line_total)
            else:
                effective_line_totals.append(expected_line)
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="LINE_TOTAL_INFERRED",
                        field=f"line_items[{idx}].line_total",
                        expected=expected_line,
                        message=(
                            f"Line {row_num} ({item.description}) missing line_total; "
                            f"used qty * unit_price ({expected_line:.2f}) in sum."
                        ),
                    )
                )
        elif item.line_total is not None:
            effective_line_totals.append(item.line_total)

    computed_line_items_sum = (
        round(sum(effective_line_totals), 2) if effective_line_totals else None
    )

    if computed_line_items_sum is not None and normalized.subtotal is not None:
        _add_mismatch_issue(
            issues,
            code="SUBTOTAL_MISMATCH",
            field="subtotal",
            expected=computed_line_items_sum,
            actual=normalized.subtotal,
            label="Line items sum vs. subtotal",
            tolerance=tolerance,
        )

    computed_subtotal_plus_tax: Optional[float] = None
    if normalized.subtotal is not None:
        tax = normalized.tax_amount if normalized.tax_amount is not None else 0.0
        computed_subtotal_plus_tax = round(normalized.subtotal + tax, 2)
        if normalized.total_amount is not None:
            _add_mismatch_issue(
                issues,
                code="TOTAL_MISMATCH",
                field="total_amount",
                expected=computed_subtotal_plus_tax,
                actual=normalized.total_amount,
                label="Subtotal + tax vs. total amount",
                tolerance=tolerance,
            )
    elif computed_line_items_sum is not None and normalized.total_amount is not None:
        tax = normalized.tax_amount if normalized.tax_amount is not None else 0.0
        expected_total_from_lines = round(computed_line_items_sum + tax, 2)
        _add_mismatch_issue(
            issues,
            code="LINE_ITEMS_VS_TOTAL_MISMATCH",
            field="total_amount",
            expected=expected_total_from_lines,
            actual=normalized.total_amount,
            label="Line items sum + tax vs. total amount",
            tolerance=tolerance,
        )

    has_warnings_or_errors = any(
        issue.severity in {"warning", "error"} for issue in issues
    )
    return ValidationResult(
        normalized_document=normalized,
        is_valid=not has_warnings_or_errors,
        computed_line_items_sum=computed_line_items_sum,
        computed_subtotal_plus_tax=computed_subtotal_plus_tax,
        issues=issues,
    )
