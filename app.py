"""Streamlit UI for the Multimodal Invoice, Receipt & Document Extractor."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from extractor import (
    DEFAULT_MODEL,
    delete_document,
    extract_document,
    get_database_url,
    init_db,
    list_documents,
    prepare_document_pages,
    record_to_extracted_document,
    save_document,
)
from schemas import ExtractedDocument, LineItem, ValidationResult
from validator import validate_document

LINE_ITEM_COLUMNS = ["description", "quantity", "unit_price", "line_total"]


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    defaults: dict[str, Any] = {
        "active_validation": None,
        "active_filename": None,
        "active_record_id": None,
        "active_model": DEFAULT_MODEL,
        "preview_pages": [],
        "preview_cache_key": None,
        "editor_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _line_items_to_dataframe(items: list[LineItem]) -> pd.DataFrame:
    """Convert LineItem list into a typed DataFrame suitable for st.data_editor."""
    if not items:
        return pd.DataFrame(
            {
                "description": pd.Series(dtype="object"),
                "quantity": pd.Series(dtype="float64"),
                "unit_price": pd.Series(dtype="float64"),
                "line_total": pd.Series(dtype="float64"),
            }
        )
    rows = [
        {
            "description": item.description,
            "quantity": item.quantity,
            "unit_price": item.unit_price,
            "line_total": item.line_total,
        }
        for item in items
    ]
    df = pd.DataFrame(rows, columns=LINE_ITEM_COLUMNS)
    for col in ("quantity", "unit_price", "line_total"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _clean_cell(val: Any) -> Any:
    """Convert pandas NA/NaN values into Python None."""
    if val is None or pd.isna(val):
        return None
    return val


def _dataframe_to_line_items(df: pd.DataFrame) -> list[LineItem]:
    """Parse edited DataFrame rows back into LineItem models."""
    items: list[LineItem] = []
    for row in df.to_dict(orient="records"):
        desc = _clean_cell(row.get("description"))
        if desc is None or not str(desc).strip():
            continue
        items.append(
            LineItem(
                description=str(desc).strip(),
                quantity=_clean_cell(row.get("quantity")),
                unit_price=_clean_cell(row.get("unit_price")),
                line_total=_clean_cell(row.get("line_total")),
            )
        )
    return items


def _parse_optional_float(raw: str) -> Optional[float]:
    """Parse a text input numeric string into Optional[float]."""
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return float(stripped.replace(",", ""))
    except ValueError:
        return None


def _build_document_csv(validation: ValidationResult, filename: Optional[str]) -> bytes:
    """Build a flattened CSV containing header metadata and line items."""
    doc = validation.normalized_document
    base_header = {
        "source_filename": filename or "",
        "document_type": doc.document_type,
        "vendor_name": doc.vendor_name or "",
        "invoice_or_receipt_number": doc.invoice_or_receipt_number or "",
        "document_date": doc.document_date or "",
        "currency": doc.currency or "",
        "subtotal": doc.subtotal,
        "tax_amount": doc.tax_amount,
        "total_amount": doc.total_amount,
        "payment_method": doc.payment_method or "",
        "notes": doc.notes or "",
        "is_valid": validation.is_valid,
        "warnings": " | ".join(validation.warnings),
    }
    if doc.line_items:
        rows = [
            {
                **base_header,
                "line_number": idx + 1,
                "item_description": item.description,
                "quantity": item.quantity,
                "unit_price": item.unit_price,
                "line_total": item.line_total,
            }
            for idx, item in enumerate(doc.line_items)
        ]
    else:
        rows = [
            {
                **base_header,
                "line_number": None,
                "item_description": "",
                "quantity": None,
                "unit_price": None,
                "line_total": None,
            }
        ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _build_history_csv(records: list[dict[str, Any]]) -> bytes:
    """Build a summary CSV of all saved documents from the database."""
    rows = [
        {
            "id": r["id"],
            "source_filename": r["source_filename"],
            "document_type": r["document_type"],
            "vendor_name": r["vendor_name"],
            "invoice_or_receipt_number": r["invoice_or_receipt_number"],
            "document_date": r["document_date"],
            "currency": r["currency"],
            "subtotal": r["subtotal"],
            "tax_amount": r["tax_amount"],
            "total_amount": r["total_amount"],
            "payment_method": r["payment_method"],
            "line_item_count": len(r.get("line_items", [])),
            "is_valid": r["is_valid"],
            "warnings": " | ".join(r.get("warnings", [])),
            "notes": r["notes"],
            "created_at": r["created_at"],
        }
        for r in records
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _format_amount(value: Optional[float], currency: Optional[str]) -> str:
    """Format an optional monetary amount with optional currency prefix."""
    if value is None:
        return "—"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{value:,.2f}"


def _render_audit_banner(validation: ValidationResult) -> None:
    """Display deterministic arithmetic audit status and discrepancy details."""
    warnings = [i for i in validation.issues if i.severity in {"warning", "error"}]
    infos = [i for i in validation.issues if i.severity == "info"]

    if validation.is_valid:
        st.success("Arithmetic & field validation passed with no warnings.")
    else:
        st.warning(
            f"Validation flagged {len(warnings)} warning(s). Review the highlighted "
            "values below and edit if needed."
        )
        for issue in warnings:
            st.markdown(f"- **{issue.code}**: {issue.message}")

    for info in infos:
        st.info(f"**{info.code}**: {info.message}")

    doc = validation.normalized_document
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Computed Line Sum",
        _format_amount(validation.computed_line_items_sum, doc.currency),
    )
    c2.metric(
        "Subtotal + Tax",
        _format_amount(validation.computed_subtotal_plus_tax, doc.currency),
    )
    c3.metric(
        "Extracted Total",
        _format_amount(doc.total_amount, doc.currency),
    )


def _render_sidebar() -> tuple[str, str, str, int, int, bool]:
    """Render sidebar configuration controls and return settings."""
    with st.sidebar:
        st.header("Configuration")

        env_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
        api_key = st.text_input(
            "Google API Key",
            value=env_key,
            type="password",
            help="Reads GOOGLE_API_KEY from .env/environment by default.",
        )
        if env_key:
            st.caption("Environment API key detected.")
        else:
            st.caption("Enter your Gemini API key to run extraction.")

        model_name = st.text_input(
            "Gemini Model",
            value=DEFAULT_MODEL,
            help="Default multimodal model: gemini-3.5-flash-lite",
        ).strip() or DEFAULT_MODEL

        database_url = st.text_input(
            "Database URL",
            value=get_database_url(),
            help="SQLite (default sqlite:///data/invoices.db) or PostgreSQL URL.",
        ).strip() or get_database_url()

        st.divider()
        st.subheader("PDF & Save Options")
        max_pages = st.slider("Max PDF pages", min_value=1, max_value=20, value=10)
        pdf_dpi = st.select_slider(
            "PDF render DPI", options=[120, 150, 200, 250, 300], value=200
        )
        auto_save = st.checkbox("Auto-save extracted records to DB", value=True)

    return api_key, model_name, database_url, max_pages, pdf_dpi, auto_save


def _render_extract_tab(
    *,
    api_key: str,
    model_name: str,
    database_url: str,
    max_pages: int,
    pdf_dpi: int,
    auto_save: bool,
) -> None:
    """Render the main upload, preview, extraction, audit, and review workflow."""
    uploaded_file = st.file_uploader(
        "Upload an Invoice, Receipt, or Document (PNG, JPG, WEBP, PDF)",
        type=["png", "jpg", "jpeg", "webp", "pdf"],
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        cache_key = (
            hashlib.sha256(file_bytes).hexdigest(),
            uploaded_file.name,
            max_pages,
            pdf_dpi,
        )
        if st.session_state.preview_cache_key != cache_key:
            try:
                st.session_state.preview_pages = prepare_document_pages(
                    file_bytes,
                    uploaded_file.name,
                    max_pages=max_pages,
                    pdf_dpi=pdf_dpi,
                )
                st.session_state.preview_cache_key = cache_key
            except Exception as exc:
                st.error(f"Could not load document preview: {exc}")
                st.session_state.preview_pages = []
    else:
        file_bytes = b""

    col_preview, col_review = st.columns([1, 1.35], gap="large")

    with col_preview:
        st.subheader("Document Preview")
        if uploaded_file is not None and st.session_state.preview_pages:
            pages = st.session_state.preview_pages
            st.caption(
                f"**{uploaded_file.name}** · {len(file_bytes) / 1024:.1f} KB · "
                f"{len(pages)} page(s)"
            )
            extract_clicked = st.button(
                "Extract & Audit Document",
                type="primary",
                use_container_width=True,
            )
            if extract_clicked:
                with st.spinner(f"Extracting fields with {model_name}..."):
                    try:
                        outcome = extract_document(
                            file_bytes,
                            uploaded_file.name,
                            api_key=api_key,
                            model_name=model_name,
                            max_pages=max_pages,
                            pdf_dpi=pdf_dpi,
                        )
                        st.session_state.active_validation = outcome.validation
                        st.session_state.active_filename = uploaded_file.name
                        st.session_state.active_model = outcome.model_name
                        st.session_state.active_record_id = None
                        st.session_state.editor_version += 1

                        if auto_save:
                            saved_id = save_document(
                                outcome.validation,
                                source_filename=uploaded_file.name,
                                model_name=outcome.model_name,
                                database_url=database_url,
                            )
                            st.session_state.active_record_id = saved_id
                            st.toast(f"Saved extraction #{saved_id} to database.")
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")

            if len(pages) == 1:
                st.image(
                    pages[0].image,
                    caption=f"Page 1 ({pages[0].image.width}x{pages[0].image.height})",
                    use_container_width=True,
                )
            else:
                selected_page = st.selectbox(
                    "Preview page",
                    options=[p.page_number for p in pages],
                    format_func=lambda n: f"Page {n} of {len(pages)}",
                )
                page_obj = pages[selected_page - 1]
                st.image(
                    page_obj.image,
                    caption=f"Page {page_obj.page_number} of {len(pages)}",
                    use_container_width=True,
                )
        else:
            st.info(
                "Upload a PNG, JPG, WEBP image or PDF document to preview it and "
                "run Gemini structured extraction."
            )

    with col_review:
        st.subheader("Extracted Fields, Audit & Review")
        validation: Optional[ValidationResult] = st.session_state.active_validation
        if validation is None:
            st.info(
                "No active extraction yet. Upload a document and click "
                "**Extract & Audit Document**, or load a saved record from the "
                "**Database History** tab."
            )
            return

        doc = validation.normalized_document
        ver = st.session_state.editor_version
        rec_id = st.session_state.active_record_id
        if rec_id is not None:
            st.caption(
                f"Active record: **#{rec_id}** ({st.session_state.active_filename})"
            )
        else:
            st.caption(
                f"Active unsaved extraction: **{st.session_state.active_filename}**"
            )

        _render_audit_banner(validation)
        st.divider()

        st.markdown("#### Header Fields (Editable)")
        h1, h2, h3 = st.columns(3)
        document_type = h1.text_input(
            "Document Type", value=doc.document_type or "", key=f"doc_type_{ver}"
        )
        vendor_name = h2.text_input(
            "Vendor Name", value=doc.vendor_name or "", key=f"vendor_{ver}"
        )
        doc_number = h3.text_input(
            "Invoice / Receipt #",
            value=doc.invoice_or_receipt_number or "",
            key=f"doc_num_{ver}",
        )

        h4, h5, h6 = st.columns(3)
        document_date = h4.text_input(
            "Document Date", value=doc.document_date or "", key=f"doc_date_{ver}"
        )
        currency = h5.text_input(
            "Currency", value=doc.currency or "", key=f"currency_{ver}"
        )
        payment_method = h6.text_input(
            "Payment Method", value=doc.payment_method or "", key=f"pay_{ver}"
        )

        h7, h8, h9 = st.columns(3)
        subtotal_str = h7.text_input(
            "Subtotal",
            value="" if doc.subtotal is None else f"{doc.subtotal:.2f}",
            key=f"subtotal_{ver}",
        )
        tax_str = h8.text_input(
            "Tax Amount",
            value="" if doc.tax_amount is None else f"{doc.tax_amount:.2f}",
            key=f"tax_{ver}",
        )
        total_str = h9.text_input(
            "Total Amount",
            value="" if doc.total_amount is None else f"{doc.total_amount:.2f}",
            key=f"total_{ver}",
        )

        notes = st.text_area(
            "Notes", value=doc.notes or "", height=68, key=f"notes_{ver}"
        )

        st.markdown("#### Line Items (Editable Table)")
        line_df = _line_items_to_dataframe(doc.line_items)
        edited_df = st.data_editor(
            line_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"line_items_editor_{ver}",
            column_config={
                "description": st.column_config.TextColumn(
                    "Description", required=True, width="large"
                ),
                "quantity": st.column_config.NumberColumn(
                    "Quantity", format="%.4f"
                ),
                "unit_price": st.column_config.NumberColumn(
                    "Unit Price", format="%.2f"
                ),
                "line_total": st.column_config.NumberColumn(
                    "Line Total", format="%.2f"
                ),
            },
        )

        def _collect_edited_validation() -> ValidationResult:
            edited_doc = ExtractedDocument(
                document_type=document_type or "other",
                vendor_name=vendor_name or None,
                invoice_or_receipt_number=doc_number or None,
                document_date=document_date or None,
                currency=currency or None,
                subtotal=_parse_optional_float(subtotal_str),
                tax_amount=_parse_optional_float(tax_str),
                total_amount=_parse_optional_float(total_str),
                payment_method=payment_method or None,
                notes=notes or None,
                line_items=_dataframe_to_line_items(edited_df),
            )
            return validate_document(edited_doc)

        b1, b2, b3 = st.columns(3)
        if b1.button("Re-validate Edits", use_container_width=True):
            st.session_state.active_validation = _collect_edited_validation()
            st.session_state.editor_version += 1
            st.rerun()

        save_label = "Update Saved Record" if rec_id is not None else "Save to Database"
        if b2.button(save_label, type="primary", use_container_width=True):
            try:
                updated_validation = _collect_edited_validation()
                saved_id = save_document(
                    updated_validation,
                    source_filename=st.session_state.active_filename or "manual_edit",
                    model_name=st.session_state.active_model or model_name,
                    database_url=database_url,
                    record_id=rec_id,
                )
                st.session_state.active_validation = updated_validation
                st.session_state.active_record_id = saved_id
                st.session_state.editor_version += 1
                st.success(f"Saved record #{saved_id}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to save record: {exc}")

        csv_stem = (
            Path(st.session_state.active_filename).stem
            if st.session_state.active_filename
            else "document"
        )
        current_csv = _build_document_csv(
            _collect_edited_validation(), st.session_state.active_filename
        )
        b3.download_button(
            "Download CSV",
            data=current_csv,
            file_name=f"{csv_stem}_extracted.csv",
            mime="text/csv",
            use_container_width=True,
        )


def _render_history_tab(*, database_url: str) -> None:
    """Render database extraction history, record loader, and bulk CSV download."""
    st.subheader("Extraction History")
    try:
        records = list_documents(database_url=database_url, limit=200)
    except Exception as exc:
        st.error(f"Database query failed: {exc}")
        return

    if not records:
        st.info("No saved documents in the database yet.")
        return

    passed_count = sum(1 for r in records if r["is_valid"])
    flagged_count = len(records) - passed_count
    k1, k2, k3 = st.columns(3)
    k1.metric("Saved Documents", len(records))
    k2.metric("Passed Audit", passed_count)
    k3.metric("With Warnings", flagged_count)

    summary_df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Filename": r["source_filename"],
                "Type": r["document_type"],
                "Vendor": r["vendor_name"] or "—",
                "Doc #": r["invoice_or_receipt_number"] or "—",
                "Date": r["document_date"] or "—",
                "Currency": r["currency"] or "—",
                "Total": r["total_amount"],
                "Items": len(r.get("line_items", [])),
                "Status": "Valid" if r["is_valid"] else f"{len(r['warnings'])} warning(s)",
                "Saved At": r["created_at"],
            }
            for r in records
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download All History (CSV)",
        data=_build_history_csv(records),
        file_name="document_extraction_history.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("#### Inspect or Manage Saved Record")
    record_map = {r["id"]: r for r in records}
    selected_id = st.selectbox(
        "Select a record",
        options=list(record_map.keys()),
        format_func=lambda rid: (
            f"#{rid} · {record_map[rid]['vendor_name'] or 'Unknown Vendor'} · "
            f"{record_map[rid]['source_filename']} "
            f"({record_map[rid]['document_date'] or 'no date'})"
        ),
    )
    selected = record_map[selected_id]

    a1, a2, a3 = st.columns([1, 1, 2])
    if a1.button("Load into Review Tab", use_container_width=True):
        reconstructed = record_to_extracted_document(selected)
        st.session_state.active_validation = validate_document(reconstructed)
        st.session_state.active_filename = selected["source_filename"]
        st.session_state.active_record_id = selected["id"]
        st.session_state.active_model = selected["model_name"]
        st.session_state.editor_version += 1
        st.success(f"Loaded record #{selected['id']} into the Extract & Review tab.")

    if a2.button("Delete Record", type="secondary", use_container_width=True):
        if delete_document(selected["id"], database_url=database_url):
            if st.session_state.active_record_id == selected["id"]:
                st.session_state.active_record_id = None
            st.success(f"Deleted record #{selected['id']}.")
            st.rerun()

    a3.download_button(
        "Download Record CSV",
        data=_build_document_csv(
            validate_document(record_to_extracted_document(selected)),
            selected["source_filename"],
        ),
        file_name=f"record_{selected['id']}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if selected["warnings"]:
        st.warning("Warnings: " + " | ".join(selected["warnings"]))
    if selected["line_items"]:
        st.dataframe(
            pd.DataFrame(selected["line_items"]),
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    """Streamlit application entrypoint."""
    st.set_page_config(
        page_title="Multimodal Invoice & Document Extractor",
        page_icon="🧾",
        layout="wide",
    )
    _init_session_state()

    st.title("Multimodal Invoice, Receipt & Document Extractor")
    st.caption(
        "Powered by Gemini (`gemini-3.5-flash-lite`), Pydantic v2 structured outputs, "
        "deterministic arithmetic audits, and SQLAlchemy persistence."
    )

    api_key, model_name, database_url, max_pages, pdf_dpi, auto_save = _render_sidebar()
    try:
        init_db(database_url)
    except Exception as exc:
        st.error(f"Database initialization error: {exc}")

    tab_extract, tab_history = st.tabs(["Extract & Review", "Database History"])
    with tab_extract:
        _render_extract_tab(
            api_key=api_key,
            model_name=model_name,
            database_url=database_url,
            max_pages=max_pages,
            pdf_dpi=pdf_dpi,
            auto_save=auto_save,
        )
    with tab_history:
        _render_history_tab(database_url=database_url)


if __name__ == "__main__":
    main()
