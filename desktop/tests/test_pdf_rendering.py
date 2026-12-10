"""Regression tests for PDF rendering quality (chat exports + reports).

Reads the generated PDFs back with pymupdf: wrapping tables must not clip
cell text, model-derived markup must render literally, lists must keep their
start number, code lines must wrap, and the Unicode font must round-trip
characters such as the em dash.
"""
import os

import pymupdf
import pytest

from core.reports import chat_export, pdf_report
from core.reports.schema import Finding, SecurityReport


def _text(path):
    doc = pymupdf.open(path)
    try:
        return "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


def test_table_cells_wrap_without_truncation(tmp_path):
    long_cell = (
        "CIS Control 1 (Inventory and Control of Enterprise Assets), CIS Control 2 "
        "(Inventory and Control of Software Assets) — TAILMARKER-CIS-DOMAINS"
    )
    md = (
        "| Function | Objective | CIS domains |\n"
        "| --- | --- | --- |\n"
        f"| Identify (ID) | Understand assets and risk. | {long_cell} |\n"
    )
    out = str(tmp_path / "table.pdf")
    chat_export.render_reply_pdf(md, out, title="ABC — Governance Context")

    text = _text(out)
    assert "TAILMARKER-CIS-DOMAINS" in text
    assert "Control 2" in text


def test_em_dash_round_trips(tmp_path):
    out = str(tmp_path / "dash.pdf")
    chat_export.render_reply_pdf("Hello world.", out, title="ABC — Governance Context")
    assert "—" in _text(out)


def test_markup_renders_literally(tmp_path):
    md = (
        "Line with <script>alert(1)</script> and R&D budget notes.\n\n"
        "| A | B |\n| --- | --- |\n| <b>not bold</b> | x & y |\n"
    )
    out = str(tmp_path / "escape.pdf")
    chat_export.render_reply_pdf(md, out, title="Escape")
    text = _text(out)
    assert "alert(1)" in text
    assert "R&D" in text
    assert "<script>" not in text


def test_ordered_list_keeps_start_number():
    blocks = chat_export.parse_reply_blocks("3. third item\n4. fourth item")
    ordered = [b for b in blocks if b["type"] == "ordered_list"]
    assert ordered and ordered[0]["start"] == 3


def test_code_block_long_line_wraps(tmp_path):
    long_line = "config=" + "A" * 120 + "CODE_TAIL_MARKER_XYZ"
    md = f"```\n{long_line}\n```\n"
    out = str(tmp_path / "code.pdf")
    chat_export.render_reply_pdf(md, out, title="Code")
    assert "CODE_TAIL_MARKER_XYZ" in _text(out)


def _report():
    return SecurityReport(
        title="Assessment of <script>alert(1)</script> and " + "T" * 80 + "TITLE_TAIL_MARKER",
        client_context="Client context with R&D and a <b>tag</b>.",
        scope="Everything.",
        executive_summary="Summary text.",
        findings=[
            Finding(
                title="Finding with <script>alert(2)</script> markup and " + "F" * 70 + "FINDING_TAIL",
                severity="High",
                description="Description with <b>markup</b> and a very long tail " + "D" * 200 + "DESC_TAIL",
                evidence="Evidence with & and <angle brackets>",
                source_file="configs/very-long-source-file-name-that-should-wrap.conf",
                framework="NIST_CSF",
                control_id="PR.PS",
                remediation="Remediate it.",
            )
        ],
        overall_risk_rating="High",
        recommendations_summary=["Recommendation with <tag> markup"],
        diagram=None,
    )


def test_report_pdf_renders_markup_and_long_cells(tmp_path):
    out = str(tmp_path / "report.pdf")
    pdf_report.render_pdf(_report(), out)

    text = _text(out)
    assert "TITLE_TAIL_MARKER" in text
    assert "FINDING_TAIL" in text
    assert "<script>alert(1)</script>" in text
    assert "DESC_TAIL" in text
    assert "very-long-source-file-name" in text
