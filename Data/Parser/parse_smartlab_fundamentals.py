#!/usr/bin/env python3
"""Collect Smart-Lab's annual bank metrics, dates and source links.

Smart-Lab is a secondary source, not a standardized or complete IFRS dataset.
Its net_income row may mix group profit and profit attributable to shareholders;
values are retained as published, not relabelled as audited group profit.
"""

import math
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

from lxml import html as lxml_html
import pandas as pd
import requests

SMARTLAB_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal" / "smartlab"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

TARGET_BANKS = ["SBER", "VTBR", "T", "SVCB", "CBOM", "BSPB"]

METRIC_MAP = {
    "Чистая прибыль": "net_profit_bln",
    "Чист. проц. доходы": "net_interest_income_bln",
    "Чист. комисс. доход": "net_fee_income_bln",
    "Активы банка": "assets_bln",
    "Капитал": "equity_bln",
    "Кредитный портфель": "loan_portfolio_bln",
    "Депозиты": "deposits_bln",
    "ROE": "roe_pct",
    "ROA": "roa_pct",
    "Чистая процентная маржа": "nim_pct",
    "P/E": "pe_ratio",
    "P/B": "pb_ratio",
    "Дивиденд": "dividend_rub",
    "Див доход, ао": "div_yield_pct",
    "Стоимость риска": "cor_pct",
    "Дост.осн капитала": "tier1_capital_ratio_pct"
}

def clean_val(value):
    """Keep unavailable numeric values missing, including empty helper cells."""
    if pd.isna(value):
        return float("nan")
    text = re.sub(r"\s+", "", str(value)).replace("%", "").replace(",", ".")
    text = text.replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    try:
        number = float(text)
        return number if math.isfinite(number) else float("nan")
    except ValueError:
        return float("nan")


# Use the site's row identifiers rather than fuzzy substrings (e.g. Капитализация
# is not Капитал). Labels remain a fallback for older/plain HTML tables.
FIELD_MAP = {
    "net_income": "net_profit_bln",
    "net_interest_income": "net_interest_income_bln",
    "commission_income": "net_fee_income_bln",
    "bank_assets": "assets_bln",
    "capital": "equity_bln",
    "loan_portfolio": "loan_portfolio_bln",
    "deposits": "deposits_bln",
    "roe": "roe_pct",
    "roa": "roa_pct",
    "net_intertest_margin": "nim_pct",
    "p_e": "pe_ratio",
    "p_b": "pb_ratio",
    "dividend": "dividend_rub",
    "div_yield": "div_yield_pct",
    "cost_of_risk_ratio": "cor_pct",
    "core_capital_adequacy_ratio": "tier1_capital_ratio_pct",
}


def _text(cell):
    return " ".join(" ".join(cell.itertext()).split())


def _label(cell):
    # Remove units, not the share class in labels such as "Див доход, ао, %".
    return re.sub(r",\s*(?:млрд|млн|тыс|руб|%|чел).*$", "", _text(cell), flags=re.I).strip().casefold()


def _expanded_cells(row):
    # Smart-Lab's header has one th colspan=2; data rows have two separate th.
    cells = []
    for cell in row.xpath("./th | ./td"):
        cells.extend([cell] * max(1, int(cell.get("colspan", "1"))))
    return cells


def _report_date(text):
    for date_format in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return pd.Timestamp(datetime.strptime(text, date_format))
        except ValueError:
            pass
    return pd.NaT


def parse_fundamentals_html(ticker, html, *, as_of=None):
    """Parse explicit, completed annual periods without inferring years from dates.

    Publication dates have no intraday time: availability starts the next calendar
    day. Unknown dates stay NaT and use April 1 of Y+1 as an explicit assumption.
    ``as_of`` bounds completed periods/publications; it does not recreate historical
    Smart-Lab vintages or undo later restatements of currently published metrics.
    """
    source_url = f"https://smart-lab.ru/q/{ticker}/f/y/"
    today = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    root = lxml_html.fromstring(html)
    labels = {name.casefold(): field for name, field in METRIC_MAP.items()}
    tables = root.xpath("self::table | .//table")
    tables.sort(key=lambda table: "financials" not in table.get("class", "").split())
    for table in tables:
        rows = table.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
        grid = [(row, _expanded_cells(row)) for row in rows]
        # Avoid unrelated layout tables containing years.
        if not any(cells and (row.get("field") in FIELD_MAP or _label(cells[0]) in labels)
                   for row, cells in grid):
            continue
        header = None
        for row, cells in grid:
            if not cells:
                continue
            if row.get("field") or _label(cells[0]) in labels or _label(cells[0]) == "дата отчета":
                break
            explicit_header = (
                "header_row" in row.get("class", "").split()
                or row.getparent().tag == "thead"
                or any(cell.tag == "th" for cell in cells[1:])
                or _text(cells[0]).casefold() == ticker.casefold()
            )
            if not explicit_header:
                continue
            periods = [(index, int(_text(cell))) for index, cell in enumerate(cells)
                       if re.fullmatch(r"(?:19|20)\d{2}", _text(cell))]
            if periods:
                header = periods
                break
        if header is None:
            continue

        metric_rows = {}
        date_cells = []
        report_cells = []
        for row, cells in grid:
            if not cells:
                continue
            field = row.get("field")
            name = _label(cells[0])
            if field == "date" or name == "дата отчета":
                date_cells = cells
            elif field == "report_url" or name == "финансовый отчет":
                report_cells = cells
            metric = FIELD_MAP.get(field) if field else labels.get(name)
            if metric and metric not in metric_rows:
                metric_rows[metric] = cells

        records = {}
        for index, year in header:
            if year >= today.year or year in records:
                continue
            report_date = _report_date(_text(date_cells[index])) if index < len(date_cells) else pd.NaT
            if pd.notna(report_date):
                # An annual statement cannot have been published before year end.
                if report_date <= pd.Timestamp(year=year, month=12, day=31) or report_date > today:
                    continue
                available_from = report_date + pd.Timedelta(days=1)
                availability_basis = "reported_date_next_day"
            else:
                available_from = pd.Timestamp(year=year + 1, month=4, day=1)
                availability_basis = "assumed_april_1"
            report_url = None
            if index < len(report_cells):
                for href in report_cells[index].xpath(".//a/@href"):
                    if href.strip() and href.strip() not in ("-", "#"):
                        candidate = urljoin(source_url, href.strip())
                        if urlparse(candidate).scheme in ("https", "http"):
                            report_url = candidate
                            break
            record = {
                "ticker": ticker, "year": year, "report_date": report_date,
                "available_from": available_from, "availability_basis": availability_basis,
                "source_url": source_url, "report_url": report_url,
                "net_profit_definition": "smartlab_net_income_scope_not_standardized",
            }
            for metric in METRIC_MAP.values():
                cells = metric_rows.get(metric, [])
                record[metric] = clean_val(_text(cells[index])) if index < len(cells) else float("nan")
            records[year] = record
        return [records[year] for year in sorted(records)]
    return []


def parse_bank_fundamentals(ticker, *, as_of=None, session=None):
    """Fetch annual reports; transport/schema failures must reach the updater."""
    url = f"https://smart-lab.ru/q/{ticker}/f/y/"
    client = requests if session is None else session
    response = client.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    records = parse_fundamentals_html(ticker, response.text, as_of=as_of)
    if not records:
        raise ValueError(f"No valid annual-report table returned for {ticker}: {url}")
    return records

def main(dataset_dir=None, until=None):
    """Refresh the same revision-aware source used by the hourly updater."""
    from dataset_io import normalize_msk
    from restore_dataset_inputs import refresh_fundamentals
    destination = SMARTLAB_DIR if dataset_dir is None else Path(dataset_dir) / "smartlab"
    frame = refresh_fundamentals(destination, normalize_msk(until))
    print(f"Saved {len(frame)} current annual-report records to {destination}", flush=True)
    return frame


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--until")
    args = parser.parse_args()
    main(args.dataset_dir, args.until)
