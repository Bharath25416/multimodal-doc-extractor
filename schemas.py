"""Pydantic v2 schemas for multimodal document extraction and validation."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class LineItem(BaseModel):
    """A single line item extracted from an invoice or receipt."""

    model_config = ConfigDict(str_strip_whitespace=True)

    description: str = Field(
        ...,
        description="Description of the product, item, or service.",
    )
    quantity: Optional[float] = Field(
        default=None,
        description="Quantity of units purchased or billed, if shown.",
    )
    unit_price: Optional[float] = Field(
        default=None,
        description="Unit price for a single unit of the item, if shown.",
    )
    line_total: Optional[float] = Field(
        default=None,
        description="Total price for this line item.",
    )


class ExtractedDocument(BaseModel):
    """Structured header and line-item fields extracted from a document."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_type: str = Field(
        default="other",
        description=(
            "Type of document, such as 'invoice', 'receipt', "
            "'credit_note', 'purchase_order', or 'other'."
        ),
    )
    vendor_name: Optional[str] = Field(
        default=None,
        description="Name of the vendor, merchant, or issuing business.",
    )
    invoice_or_receipt_number: Optional[str] = Field(
        default=None,
        description="Invoice number, receipt number, or reference ID.",
    )
    document_date: Optional[str] = Field(
        default=None,
        description="Document date, preferably formatted as YYYY-MM-DD.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Currency code (e.g., USD, EUR, GBP, INR) or symbol.",
    )
    subtotal: Optional[float] = Field(
        default=None,
        description="Subtotal before taxes and shipping/discounts if listed.",
    )
    tax_amount: Optional[float] = Field(
        default=None,
        description="Total tax, VAT, GST, or sales tax amount.",
    )
    total_amount: Optional[float] = Field(
        default=None,
        description="Final grand total amount on the document.",
    )
    payment_method: Optional[str] = Field(
        default=None,
        description="Payment method if indicated (e.g., Card, Cash, Bank Transfer).",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Additional notes, payment terms, discounts, or remarks.",
    )
    line_items: list[LineItem] = Field(
        default_factory=list,
        description="Ordered list of line items present on the document.",
    )


class ValidationIssue(BaseModel):
    """A structured audit finding produced by deterministic validation."""

    severity: Literal["info", "warning", "error"] = "warning"
    code: str
    message: str
    field: Optional[str] = None
    expected: Optional[float] = None
    actual: Optional[float] = None
    difference: Optional[float] = None


class ValidationResult(BaseModel):
    """Complete deterministic normalization and audit result for a document."""

    normalized_document: ExtractedDocument
    is_valid: bool = True
    computed_line_items_sum: Optional[float] = None
    computed_subtotal_plus_tax: Optional[float] = None
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """Return human-readable messages for all warning and error issues."""
        return [
            issue.message
            for issue in self.issues
            if issue.severity in {"warning", "error"}
        ]
