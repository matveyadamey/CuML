from types import SimpleNamespace

import pandas as pd
import pytest

import parse_smartlab_fundamentals as parser


@pytest.fixture
def reports(monkeypatch):
    html = """<table>
    <tr><td>VTBR</td><td></td><td></td><td>2023</td><td>2024</td><td>LTM</td></tr>
    <tr><td>Дата отчета</td><td></td><td></td><td>20.02.2024</td><td>25.02.2025</td><td>30.10.2026</td></tr>
    <tr><td>Валюта отчета</td><td></td><td></td><td>RUB</td><td>RUB</td><td>RUB</td></tr>
    <tr><td>Чистая прибыль, млрд руб</td><td></td><td></td><td>432.2</td><td>535.3</td><td>505.4</td></tr>
    </table>"""
    response = SimpleNamespace(status_code=200, text=html, raise_for_status=lambda: None)
    monkeypatch.setattr(parser.requests, "get", lambda *args, **kwargs: response)
    return parser.parse_bank_fundamentals("VTBR")


def test_ltm_date_is_not_misread_as_a_completed_report_year(reports):
    assert {r["year"] for r in reports} == {2023, 2024}


def test_actual_report_date_controls_availability(reports):
    report = next(r for r in reports if r["year"] == 2024)
    assert pd.Timestamp(report["report_date"]) == pd.Timestamp("2025-02-25")
    assert pd.Timestamp(report["available_from"]) == pd.Timestamp("2025-02-26")
    assert report["net_profit_bln"] == 535.3


def test_real_header_colspan_and_helper_columns_preserve_metric_alignment():
    html = """<table><tr><td>unrelated</td><td>2020</td></tr></table>
    <table class="financials">
    <tr><td colspan="8"><h1>VTBR annual results</h1></td></tr>
    <tr class="header_row"><th colspan="2">VTBR<span>smart-lab.ru</span></th>
      <td class="chartrow"></td><td><strong>2009</strong></td>
      <td><strong>2024</strong></td><td class="ltm_spc"></td><td><strong>LTM</strong>?</td></tr>
    <tr field="date"><th>Дата отчета</th><th></th><td></td><td></td>
      <td>25.02.2025</td><td></td><td>30.10.2026</td></tr>
    <tr field="net_income"><th>Чистая прибыль, <span>млрд руб</span></th>
      <th>?</th><td></td><td>−1 234,5</td><td>535.3</td><td></td><td>505.4</td></tr>
    <tr field="report_url"><th>Финансовый отчет</th><th></th><td></td>
      <td><a href="-"></a></td><td><a href="/reports/2024.pdf"></a></td><td></td><td></td></tr>
    </table>"""
    records = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")
    assert [r["year"] for r in records] == [2009, 2024]
    assert records[0]["net_profit_bln"] == -1234.5
    assert records[1]["net_profit_bln"] == 535.3
    assert records[1]["source_url"] == "https://smart-lab.ru/q/VTBR/f/y/"
    assert records[1]["report_url"] == "https://smart-lab.ru/reports/2024.pdf"
    assert records[0]["report_url"] is None


@pytest.mark.parametrize("date_text", ["", "—", "31.02.2025"])
def test_unknown_publication_date_uses_april_first_without_fabricating_report_date(date_text):
    html = f"""<table><tr><th>Bank</th><th>2024</th></tr>
    <tr><th>Дата отчета</th><td>{date_text}</td></tr>
    <tr><th>Чистая прибыль, млрд руб</th><td>1</td></tr></table>"""
    report = parser.parse_fundamentals_html("SBER", html, as_of="2026-11-28")[0]
    assert pd.isna(report["report_date"])
    assert report["available_from"] == pd.Timestamp("2025-04-01")
    assert report["availability_basis"] == "assumed_april_1"


def test_missing_numeric_metrics_remain_nan_and_zero_is_not_missing():
    html = """<table><thead><tr><th>Bank</th><th>2023</th><th>2024</th></tr></thead>
    <tbody><tr><th>Дата отчета</th><td>2024-02-20</td><td>2025-02-25</td></tr>
    <tr><th>Чистая прибыль, млрд руб</th><td>—</td><td>0</td></tr>
    <tr><th>Капитализация, млрд руб</th><td>900</td><td>1000</td></tr>
    <tr><th>Дост.осн капитала, %</th><td>8,3%</td><td></td></tr></tbody></table>"""
    first, second = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")
    assert pd.isna(first["net_profit_bln"])
    assert second["net_profit_bln"] == 0.0
    assert pd.isna(first["equity_bln"])
    assert pd.isna(second["roe_pct"])
    assert first["tier1_capital_ratio_pct"] == 8.3
    assert first["available_from"] == pd.Timestamp("2024-02-21")


def test_current_future_partial_and_forecast_periods_are_not_annual_observations():
    html = """<table><tr class="header_row"><th>Bank</th><th>2024</th>
    <th>2025</th><th>2026</th><th>2027</th><th>9M 2025</th><th>2025E</th><th>LTM</th></tr>
    <tr field="date"><th>Дата отчета</th><td>25.02.2025</td><td>25.02.2026</td>
    <td>30.10.2026</td><td></td><td>30.10.2025</td><td></td><td>30.10.2026</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>1</td><td>2</td>
    <td>3</td><td>4</td><td>5</td><td>6</td><td>7</td></tr></table>"""
    reports = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")
    assert [r["year"] for r in reports] == [2024, 2025]


def test_future_publications_are_excluded_even_when_reporting_year_has_ended():
    html = """<table><tr class="header_row"><th>Bank</th><th>2024</th><th>2025</th></tr>
    <tr field="date"><th>Дата отчета</th><td>25.02.2025</td><td>25.02.2026</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>1</td><td>2</td></tr></table>"""
    reports = parser.parse_fundamentals_html("VTBR", html, as_of="2026-02-01")
    assert [r["year"] for r in reports] == [2024]


def test_numeric_metric_cells_cannot_be_promoted_to_year_headers():
    html = """<table><tr field="date"><th>Дата отчета</th><td>25.02.2025</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>2024</td></tr></table>"""
    assert parser.parse_fundamentals_html("SBER", html, as_of="2026-11-28") == []


def test_smartlab_dividend_label_does_not_match_preference_or_payout_rows():
    html = """<table><tr class="header_row"><th>Bank</th><th>2024</th></tr>
    <tr field="dividend_payout"><th>Див.выплата, млрд руб</th><td>137.4</td></tr>
    <tr field="dividend_pr"><th>Дивиденд ап, руб/акцию</th><td>999</td></tr>
    <tr field="dividend"><th>Дивиденд, руб/акцию</th><td>25,58</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>535,3</td></tr></table>"""
    report = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")[0]
    assert report["dividend_rub"] == 25.58
    assert report["net_profit_definition"] == "smartlab_net_income_scope_not_standardized"


def test_label_fallback_preserves_common_share_dividend_yield():
    html = """<table><tr><th>Bank</th><th>2024</th></tr>
    <tr><th>Чистая прибыль, млрд руб</th><td>535.3</td></tr>
    <tr><th>Див доход, ап, %</th><td>999%</td></tr>
    <tr><th>Див доход, ао, %</th><td>32,0%</td></tr></table>"""
    report = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")[0]
    assert report["div_yield_pct"] == 32.0


def test_standalone_year_in_intro_is_not_a_period_header():
    html = """<table class="financials">
    <tr><td>Updated in year</td><td>2026</td></tr>
    <tr class="header_row"><th>Bank</th><th>2024</th><th>LTM</th></tr>
    <tr field="date"><th>Дата отчета</th><td>25.02.2025</td><td>30.10.2026</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>535.3</td><td>505.4</td></tr>
    </table>"""
    reports = parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28")
    assert [r["year"] for r in reports] == [2024]


def test_annual_header_with_in_year_report_date_is_not_a_completed_period():
    html = """<table><tr class="header_row"><th>Bank</th><th>2024</th></tr>
    <tr field="date"><th>Дата отчета</th><td>30.10.2024</td></tr>
    <tr field="net_income"><th>Чистая прибыль, млрд руб</th><td>100</td></tr></table>"""
    assert parser.parse_fundamentals_html("VTBR", html, as_of="2026-11-28") == []
