"""
Invoice Reconciliation Agent
=============================
Extracts structured data from invoice PDFs, validates against an approved vendor
list and contracted rates, then produces a decision payload, reconciliation report,
and audit trail for each invoice.

Architecture:
  1. EXTRACT  – Parse each PDF invoice into a structured dict.
  2. MATCH    – Fuzzy-match vendor name against the Approved Vendors sheet.
  3. RECONCILE – Compare each line item's unit price to the median contracted
                 rate derived from the Extracted_LineItems_100 sheet.
  4. DECIDE   – APPROVE if vendor matched with high confidence AND no line-item
                 variance exceeds the threshold; otherwise FLAG.
  5. REPORT   – Emit JSON payload, human-readable report, and audit trail.

Design Principles:
  • Safety over automation: flag ambiguity, never silently approve.
  • Explainability: every decision is justified in the audit trail.
  • Deterministic: no LLM calls for extraction on these text-based PDFs;
    regex parsing is more auditable. An LLM path could be added for
    scanned/image PDFs via OCR + structured extraction.
"""

import json, re, os, sys
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path

import pandas as pd
from thefuzz import fuzz, process


# Configuration 

VARIANCE_THRESHOLD_PCT = 10.0   # Flag if unit price deviates > 10% from contracted rate
VENDOR_MATCH_THRESHOLD = 75     # Minimum fuzzy-match score to consider a vendor match
VENDOR_HIGH_CONFIDENCE = 90     # Score at or above this is "high confidence"

#  Data Classes 

@dataclass
class LineItem:
    description: str
    quantity: float
    unit_price: float
    line_total: float

@dataclass
class InvoiceData:
    vendor_name: str
    invoice_number: str
    invoice_date: str
    line_items: list  # List[LineItem]
    subtotal: float
    tax: float
    shipping: float
    total: float
    raw_notes: str = ""

@dataclass
class VendorMatchResult:
    matched_vendor: Optional[str]
    confidence: int  # 0-100
    method: str
    notes: str = ""

@dataclass
class LineItemReconciliation:
    description: str
    invoice_qty: float
    invoice_unit_price: float
    invoice_line_total: float
    contracted_rate: Optional[float]
    variance_pct: Optional[float]
    variance_flag: bool
    notes: str = ""

@dataclass
class DecisionPayload:
    invoice_number: str
    vendor_name: str
    status: str  # "APPROVED" or "FLAGGED"
    vendor_match_confidence: int
    variance_detected: bool
    flag_reasons: list = field(default_factory=list)

@dataclass
class AuditEntry:
    timestamp: str
    stage: str
    message: str
    details: dict = field(default_factory=dict)

#  Excel Data Loader 

class CompanyData:
    """Loads and queries the source-of-truth Excel file."""

    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        self.vendors_df = pd.read_excel(excel_path, sheet_name="Approved Vendors")
        self.line_items_df = pd.read_excel(excel_path, sheet_name="Extracted_LineItems_100")

        # Approved vendor names (stripped)
        self.approved_vendors = [
            v.strip() for v in self.vendors_df["vendor_name"].dropna().tolist()
        ]

        # Build contracted-rate lookup: median unit_price per (vendor, description)
        self._build_rate_lookup()

    def _build_rate_lookup(self):
        """Compute median contracted rate per line_item_description across all
        historical extractions. Also build a global rate (across vendors) as fallback."""
        df = self.line_items_df
        # Per-vendor rates
        self.vendor_rates = (
            df.groupby(["vendor_name", "line_item_description"])["unit_price"]
            .median()
            .to_dict()
        )
        # Global rates (across all vendors for a given SKU)
        self.global_rates = (
            df.groupby("line_item_description")["unit_price"]
            .median()
            .to_dict()
        )

    def get_contracted_rate(self, vendor: str, description: str):
        """Return (rate, source) or (None, reason).
        Uses exact match first, then fuzzy match on description names."""
        # Try exact vendor + description first
        rate = self.vendor_rates.get((vendor, description))
        if rate is not None:
            return rate, f"vendor-specific rate for '{vendor}'"

        # Fallback: global median across all vendors (exact desc match)
        rate = self.global_rates.get(description)
        if rate is not None:
            return rate, f"global median rate (no vendor-specific data for '{vendor}')"

        # Fuzzy match on description name
        all_descs = list(self.global_rates.keys())
        if all_descs:
            best = process.extractOne(description, all_descs, scorer=fuzz.token_sort_ratio)
            if best and best[1] >= 70:
                matched_desc = best[0]
                # Try vendor-specific with fuzzy desc
                rate = self.vendor_rates.get((vendor, matched_desc))
                if rate is not None:
                    return rate, (f"vendor-specific rate for '{vendor}' via fuzzy SKU match: "
                                  f"'{description}' → '{matched_desc}' ({best[1]}%)")
                # Global with fuzzy desc
                rate = self.global_rates.get(matched_desc)
                if rate is not None:
                    return rate, (f"global median rate via fuzzy SKU match: "
                                  f"'{description}' → '{matched_desc}' ({best[1]}%)")

        return None, f"no contracted rate found for '{description}'"


# Invoice Parsers

def parse_invoice_clean(text: str) -> InvoiceData:
    """Parse Invoice Type 1: Clean Corporate layout."""
    vendor = _extract(r"Vendor:\s*(.+)", text, "Unknown Vendor")
    inv_no = _extract(r"Invoice\s*#:\s*(\S+)", text, "UNKNOWN")
    inv_date = _extract(r"Date:\s*(\S+)", text, "")

    items = []
    # Match lines: Description  Qty  UnitPrice  LineTotal
    for m in re.finditer(
        r"^(.+?)\s+(\d+)\s+\$?([\d,]+\.\d{2})\s+\$?([\d,]+\.\d{2})\s*$",
        text, re.MULTILINE
    ):
        desc = m.group(1).strip()
        if desc.lower() in ("description",):
            continue
        items.append(LineItem(
            description=desc,
            quantity=float(m.group(2)),
            unit_price=_money(m.group(3)),
            line_total=_money(m.group(4)),
        ))

    subtotal = _extract_money(r"Subtotal:\s*\$?([\d,]+\.\d{2})", text)
    tax = _extract_money(r"Tax:\s*\$?([\d,]+\.\d{2})", text)
    shipping = _extract_money(r"Shipping:\s*\$?([\d,]+\.\d{2})", text)
    total = _extract_money(r"Total:\s*\$?([\d,]+\.\d{2})", text)

    return InvoiceData(
        vendor_name=vendor, invoice_number=inv_no, invoice_date=inv_date,
        line_items=items, subtotal=subtotal, tax=tax, shipping=shipping,
        total=total,
    )


def parse_invoice_messy(text: str) -> InvoiceData:
    """Parse Invoice Type 2: Messy / scanned layout."""
    # Vendor name is on its own line near the top
    # The vendor name line is typically right after the header, before the address
    # Try matching known patterns: "Name LLC/Inc/Ltd" or just grab the first
    # non-header, non-empty line that looks like a business name
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    vendor = "Unknown"
    for line in lines:
        # Skip header lines
        if any(kw in line.lower() for kw in ["invoice", "copy", "scanned", "description", "qty", "subtotal", "tax", "total", "shipping", "note"]):
            continue
        if any(kw in line.lower() for kw in ["inv no", "date issued"]):
            continue
        # A business name line: contains words but not just numbers or prices
        if re.search(r'[A-Za-z]{2,}', line) and not re.match(r'^[\d\$\.\,]+$', line):
            vendor = line.split(" ")[0:4]  # take first few words
            # If it has a business suffix, capture up to that
            m = re.match(r'^(.*?(?:LLC|Inc|Ltd|Co|Corp|Group)\.?)', line)
            if m:
                vendor = m.group(1).strip()
            else:
                vendor = " ".join(vendor).strip()
            break
    vendor = re.sub(r"\s+", " ", vendor).strip()
    inv_no = _extract(r"Inv\s*No:\s*(\S+)", text, "UNKNOWN")
    inv_date = _extract(r"Date\s*Issued:\s*(\S+)", text, "")

    items = []
    for m in re.finditer(
        r"^(.+?)\s+(\d+)\s+\$?([\d,]+\.\d{2})\s+\$?([\d,]+\.\d{2})\s*$",
        text, re.MULTILINE
    ):
        desc = m.group(1).strip()
        if desc.lower() in ("description",):
            continue
        items.append(LineItem(
            description=desc, quantity=float(m.group(2)),
            unit_price=_money(m.group(3)), line_total=_money(m.group(4)),
        ))

    subtotal = _extract_money(r"Subtotal:\s*\$?([\d,]+\.\d{2})", text)
    tax = _extract_money(r"Tax:\s*\$?([\d,]+\.\d{2})", text)
    shipping = _extract_money(r"Shipping:\s*\$?([\d,]+\.\d{2})", text)
    total = _extract_money(r"Total:\s*\$?([\d,]+\.\d{2})", text)

    notes = ""
    note_m = re.search(r"NOTE:\s*(.+)", text, re.IGNORECASE)
    if note_m:
        notes = note_m.group(1).strip()

    return InvoiceData(
        vendor_name=vendor, invoice_number=inv_no, invoice_date=inv_date,
        line_items=items, subtotal=subtotal, tax=tax, shipping=shipping,
        total=total, raw_notes=notes,
    )


def parse_invoice_edge(text: str) -> InvoiceData:
    """Parse Invoice Type 3: Edge-case (Zenith Catering)."""
    vendor = _extract(r"^(ZENITH CATERING GROUP)", text, "Unknown", re.MULTILINE | re.IGNORECASE)
    if vendor == "Unknown":
        vendor = _extract(r"^(Zenith Catering.*?)$", text, "Unknown", re.MULTILINE)
    inv_no = _extract(r"Invoice\s*#:\s*(\S+)", text, "UNKNOWN")
    inv_date = _extract(r"Event\s*Date:\s*(\S+)", text, "")

    items = []
    for m in re.finditer(
        r"^(.+?)\s+(\d+)\s+\$?([\d,]+\.\d{2})\s+\$?([\d,]+\.\d{2})\s*$",
        text, re.MULTILINE
    ):
        desc = m.group(1).strip()
        if desc.lower() in ("description",):
            continue
        items.append(LineItem(
            description=desc, quantity=float(m.group(2)),
            unit_price=_money(m.group(3)), line_total=_money(m.group(4)),
        ))

    subtotal = _extract_money(r"Subtotal:\s*\$?([\d,]+\.\d{2})", text)
    tax = _extract_money(r"Tax:\s*\$?([\d,]+\.\d{2})", text)
    shipping = _extract_money(r"Shipping:\s*\$?([\d,]+\.\d{2})", text)
    total = _extract_money(r"Total:\s*\$?([\d,]+\.\d{2})", text)

    return InvoiceData(
        vendor_name=vendor, invoice_number=inv_no, invoice_date=inv_date,
        line_items=items, subtotal=subtotal, tax=tax, shipping=shipping,
        total=total,
    )


# Helpers 

def _extract(pattern, text, default="", flags=0):
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else default

def _money(s: str) -> float:
    return float(s.replace(",", ""))

def _extract_money(pattern, text) -> float:
    m = re.search(pattern, text)
    return _money(m.group(1)) if m else 0.0


#  Vendor Matching 

def match_vendor(invoice_vendor: str, company_data: CompanyData) -> VendorMatchResult:
    """Fuzzy-match the invoice vendor against approved vendor list."""
    if not invoice_vendor or invoice_vendor == "Unknown":
        return VendorMatchResult(None, 0, "none", "Could not extract vendor name")

    # Exact match first
    for av in company_data.approved_vendors:
        if invoice_vendor.lower().strip() == av.lower().strip():
            return VendorMatchResult(av, 100, "exact", "Exact name match")

    # Fuzzy match
    result = process.extractOne(
        invoice_vendor, company_data.approved_vendors, scorer=fuzz.token_sort_ratio
    )
    if result:
        matched_name, score = result[0], result[1]
        method = "fuzzy (token_sort_ratio)"
        if score >= VENDOR_HIGH_CONFIDENCE:
            note = f"High-confidence fuzzy match: '{invoice_vendor}' → '{matched_name}'"
        elif score >= VENDOR_MATCH_THRESHOLD:
            note = (f"Moderate-confidence fuzzy match: '{invoice_vendor}' → '{matched_name}'. "
                    "Flagging for human verification.")
        else:
            return VendorMatchResult(
                matched_name, score, method,
                f"Low confidence ({score}%): '{invoice_vendor}' ≉ any approved vendor. FLAGGED."
            )
        return VendorMatchResult(matched_name, score, method, note)

    return VendorMatchResult(None, 0, "none", "No match found in approved vendor list")


#  Line-Item Reconciliation 

def reconcile_line_items(
    invoice: InvoiceData, matched_vendor: Optional[str], company_data: CompanyData
) -> list:
    """Compare each invoice line item to contracted rates."""
    results = []
    vendor_for_lookup = matched_vendor or invoice.vendor_name

    for item in invoice.line_items:
        rate, source = company_data.get_contracted_rate(vendor_for_lookup, item.description)

        variance_pct = None
        variance_flag = False
        notes = source

        if rate is not None:
            if rate == 0:
                variance_pct = None
                variance_flag = True
                notes += " | contracted rate is $0 — cannot compute variance, flagging"
            else:
                variance_pct = round(((item.unit_price - rate) / rate) * 100, 2)
                if abs(variance_pct) > VARIANCE_THRESHOLD_PCT:
                    variance_flag = True
                    notes += f" | VARIANCE {variance_pct:+.2f}% exceeds ±{VARIANCE_THRESHOLD_PCT}%"
                else:
                    notes += f" | variance {variance_pct:+.2f}% within threshold"
        else:
            variance_flag = True
            notes += " | NO CONTRACTED RATE — flagging for review"

        # Also verify line_total = qty * unit_price
        expected_total = round(item.quantity * item.unit_price, 2)
        if abs(expected_total - item.line_total) > 0.02:
            variance_flag = True
            notes += (f" | MATH ERROR: qty({item.quantity}) × price(${item.unit_price}) "
                      f"= ${expected_total}, but invoice says ${item.line_total}")

        results.append(LineItemReconciliation(
            description=item.description,
            invoice_qty=item.quantity,
            invoice_unit_price=item.unit_price,
            invoice_line_total=item.line_total,
            contracted_rate=rate,
            variance_pct=variance_pct,
            variance_flag=variance_flag,
            notes=notes,
        ))

    return results


#  Math Verification 
def verify_invoice_math(invoice: InvoiceData) -> list:
    """Check subtotal, tax, shipping, total math."""
    issues = []
    computed_subtotal = round(sum(i.line_total for i in invoice.line_items), 2)
    if abs(computed_subtotal - invoice.subtotal) > 0.02:
        issues.append(
            f"Subtotal mismatch: sum of line items = ${computed_subtotal}, "
            f"invoice says ${invoice.subtotal}"
        )
    computed_total = round(invoice.subtotal + invoice.tax + invoice.shipping, 2)
    if abs(computed_total - invoice.total) > 0.02:
        issues.append(
            f"Total mismatch: subtotal(${invoice.subtotal}) + tax(${invoice.tax}) "
            f"+ shipping(${invoice.shipping}) = ${computed_total}, "
            f"invoice says ${invoice.total}"
        )
    return issues


# Decision Engine

def make_decision(
    invoice: InvoiceData,
    vendor_result: VendorMatchResult,
    reconciliations: list,
    math_issues: list,
) -> DecisionPayload:
    """Decide APPROVED or FLAGGED based on all checks."""
    flag_reasons = []

    # Vendor checks
    if vendor_result.confidence < VENDOR_MATCH_THRESHOLD:
        flag_reasons.append(f"Vendor not matched (confidence: {vendor_result.confidence}%)")
    elif vendor_result.confidence < VENDOR_HIGH_CONFIDENCE:
        flag_reasons.append(
            f"Vendor match moderate confidence ({vendor_result.confidence}%): "
            f"'{invoice.vendor_name}' → '{vendor_result.matched_vendor}'"
        )

    # Line-item variance checks
    any_variance = False
    for r in reconciliations:
        if r.variance_flag:
            any_variance = True
            flag_reasons.append(f"Line item '{r.description}': {r.notes}")

    # Math checks
    for issue in math_issues:
        flag_reasons.append(f"Math verification: {issue}")

    # Notes/ambiguity
    if invoice.raw_notes:
        flag_reasons.append(f"Invoice contains note: '{invoice.raw_notes}' — may indicate adjustments")

    status = "APPROVED" if len(flag_reasons) == 0 else "FLAGGED"

    return DecisionPayload(
        invoice_number=invoice.invoice_number,
        vendor_name=invoice.vendor_name,
        status=status,
        vendor_match_confidence=vendor_result.confidence,
        variance_detected=any_variance,
        flag_reasons=flag_reasons,
    )


# Clarifying Questions 

def generate_clarifying_questions(
    invoice: InvoiceData, vendor_result: VendorMatchResult,
    reconciliations: list, math_issues: list
) -> list:
    """Generate 1-3 clarifying questions when ambiguity is detected."""
    questions = []

    if VENDOR_MATCH_THRESHOLD <= vendor_result.confidence < VENDOR_HIGH_CONFIDENCE:
        questions.append(
            f"The invoice vendor '{invoice.vendor_name}' partially matches "
            f"'{vendor_result.matched_vendor}' ({vendor_result.confidence}% confidence). "
            f"Is this the same vendor?"
        )

    no_rate_items = [r for r in reconciliations if r.contracted_rate is None]
    if no_rate_items:
        descs = ", ".join(f"'{r.description}'" for r in no_rate_items[:3])
        questions.append(
            f"No contracted rates found for: {descs}. "
            f"Are these new SKUs or should they be matched to existing items?"
        )

    if invoice.raw_notes:
        questions.append(
            f"The invoice includes a note: '{invoice.raw_notes}'. "
            f"Should bundled services or adjustments be handled differently?"
        )

    return questions[:3]


# Main Processing Pipeline 

def process_invoice(invoice_text: str, invoice_type: str, company_data: CompanyData) -> dict:
    """Full pipeline for one invoice. Returns all outputs as a dict."""
    audit = []

    def log(stage, message, details=None):
        audit.append(AuditEntry(
            timestamp=datetime.now().isoformat(),
            stage=stage,
            message=message,
            details=details or {},
        ))

    # 1. EXTRACT
    log("EXTRACT", f"Starting extraction for invoice type: {invoice_type}")
    if invoice_type == "clean":
        invoice = parse_invoice_clean(invoice_text)
    elif invoice_type == "messy":
        invoice = parse_invoice_messy(invoice_text)
    elif invoice_type == "edge":
        invoice = parse_invoice_edge(invoice_text)
    else:
        invoice = parse_invoice_clean(invoice_text)  # default

    log("EXTRACT", f"Extracted {len(invoice.line_items)} line items from {invoice.vendor_name}",
        {"vendor": invoice.vendor_name, "invoice_number": invoice.invoice_number,
         "line_item_count": len(invoice.line_items), "total": invoice.total})

    if invoice.raw_notes:
        log("EXTRACT", f"Invoice contains note: {invoice.raw_notes}",
            {"assumption": "Notes may indicate bundled services or adjustments"})

    # 2. VENDOR MATCH
    log("MATCH", f"Matching vendor '{invoice.vendor_name}' against approved list")
    vendor_result = match_vendor(invoice.vendor_name, company_data)
    log("MATCH", vendor_result.notes,
        {"matched_vendor": vendor_result.matched_vendor,
         "confidence": vendor_result.confidence,
         "method": vendor_result.method})

    # 3. RECONCILE
    log("RECONCILE", "Comparing line items against contracted rates")
    reconciliations = reconcile_line_items(invoice, vendor_result.matched_vendor, company_data)
    for r in reconciliations:
        log("RECONCILE", f"Item '{r.description}': {r.notes}",
            {"invoice_price": r.invoice_unit_price,
             "contracted_rate": r.contracted_rate,
             "variance_pct": r.variance_pct,
             "flagged": r.variance_flag})

    # 4. MATH VERIFICATION
    math_issues = verify_invoice_math(invoice)
    for issue in math_issues:
        log("VERIFY", issue)
    if not math_issues:
        log("VERIFY", "Invoice arithmetic verified — no discrepancies found")

    # 5. DECIDE
    decision = make_decision(invoice, vendor_result, reconciliations, math_issues)
    log("DECIDE", f"Decision: {decision.status}",
        {"flag_reasons": decision.flag_reasons})

    # 6. CLARIFYING QUESTIONS
    questions = generate_clarifying_questions(invoice, vendor_result, reconciliations, math_issues)
    if questions:
        log("CLARIFY", f"Generated {len(questions)} clarifying question(s)",
            {"questions": questions})

    return {
        "invoice": asdict(invoice),
        "vendor_match": asdict(vendor_result),
        "reconciliations": [asdict(r) for r in reconciliations],
        "math_issues": math_issues,
        "decision": asdict(decision),
        "clarifying_questions": questions,
        "audit_trail": [asdict(a) for a in audit],
    }


#  CLI Entry Point 

INVOICE_TEXTS = {
    "clean": """INVOICE
Vendor: Acme Supplies Inc.
123 Market Street
San Francisco, CA
Invoice #: INV-1001
Date: 2025-11-02
Terms: Net 30
Description Qty Unit Price Line Total
A4 Paper Box 20 $25.00 $500.00
Printer Toner Model X 5 $120.00 $600.00
Staples Pack 10 $8.00 $80.00
Subtotal: $1180.00
Tax: $97.35
Shipping: $25.00
Total: $1302.35""",

    "messy": """Invoice Copy (Scanned)
Bright Office LLC 45 Industrial Rd Suite 200 Austin TX
Inv No: BO-8872 Date Issued: 11/15/2025
Description Qty Unit Price Line Total
Standing Desk Rental - Nov 1 $150.00 $150.00
Ergonomic Chair Rental-Nov 2 $90.00 $180.00
Cable Mgmt Kit 3 $22.50 $67.50
Subtotal: $397.50
Tax: $32.81
Shipping: $0.00
Total: $430.31
NOTE: Some line items may include bundled services. Totals may include adjustments.""",

    "edge": """ZENITH CATERING GROUP
Zenith Catering Group
Events Division
Los Angeles, CA
Invoice #: ZCG-5541
Event Date: 10/28/2025
Description Qty Unit Price Line Total
Corporate Lunch Buffet (45 ppl) 45 $18.00 $810.00
Beverage Package 45 $5.00 $225.00
Vegetarian Add-on 12 $4.50 $54.00
Subtotal: $1089.00
Tax: $0.00
Shipping: $60.00
Total: $1149.00""",
}


def main():
    excel_path = sys.argv[1] if len(sys.argv) > 1 else "Stackbirds_Assignment_Invoice_Extract_100_Rows.xlsx"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "output"
    os.makedirs(output_dir, exist_ok=True)

    company_data = CompanyData(excel_path)
    all_results = {}

    for inv_type, text in INVOICE_TEXTS.items():
        print(f"\n{'='*60}")
        print(f"Processing: {inv_type.upper()} invoice")
        print(f"{'='*60}")
        result = process_invoice(text, inv_type, company_data)
        all_results[inv_type] = result

        # Save individual JSON
        out_path = os.path.join(output_dir, f"result_{inv_type}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  → Saved: {out_path}")

        # Print summary
        d = result["decision"]
        print(f"  Status:     {d['status']}")
        print(f"  Vendor:     {d['vendor_name']} (confidence: {d['vendor_match_confidence']}%)")
        print(f"  Variance:   {d['variance_detected']}")
        if d["flag_reasons"]:
            print(f"  Flags ({len(d['flag_reasons'])}):")
            for r in d["flag_reasons"]:
                print(f"    • {r}")
        if result["clarifying_questions"]:
            print(f"  Clarifying Questions:")
            for q in result["clarifying_questions"]:
                print(f"    ? {q}")

    # Save combined output
    combined_path = os.path.join(output_dir, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined results saved to {combined_path}")


if __name__ == "__main__":
    main()
