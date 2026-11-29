#!/usr/bin/env python3
"""Print the Markdown data card to an A4 PDF using headless Microsoft Edge.

Data/Data description.md is the only source of document facts. The HTML wrapper
contains presentation rules only; update the Markdown before generating a PDF.
"""

import argparse
from html import escape
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import markdown


DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = DATA_DIR / "Data description.md"
DEFAULT_OUTPUT = (
    DATA_DIR / "DatasetLocal" / "feature_store_v2"
    / "DATA_CARD_MOEX_BANKING_FEATURE_STORE_V2.pdf"
)

PRINT_CSS = """
@page { size: A4; margin: 14mm; }
* { box-sizing: border-box; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
body {
    margin: 0;
    font-family: "Segoe UI", Arial, sans-serif;
    color: #1e293b;
    font-size: 9.5pt;
    line-height: 1.45;
    overflow-wrap: anywhere;
}
h1, h2, h3, h4 { color: #0f172a; break-after: avoid-page; }
h1 { font-size: 20pt; margin: 0 0 12pt; }
h2 { font-size: 13pt; margin: 16pt 0 8pt; border-bottom: 1pt solid #cbd5e1; }
h3 { font-size: 11pt; margin: 12pt 0 6pt; }
p, ul, ol { margin: 0 0 8pt; orphans: 3; widows: 3; }
li { margin-bottom: 3pt; }
a { color: #1d4ed8; text-decoration: underline; }
table {
    width: 100%;
    table-layout: fixed;
    border-collapse: collapse;
    margin: 8pt 0 12pt;
    font-size: 8pt;
}
thead { display: table-header-group; }
tr { break-inside: avoid-page; }
th, td {
    border: 0.5pt solid #cbd5e1;
    padding: 4pt 5pt;
    vertical-align: top;
    overflow-wrap: anywhere;
}
th { background: #e2e8f0; text-align: left; }
tr:nth-child(even) td { background: #f8fafc; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8pt; }
:not(pre) > code { background: #f1f5f9; padding: 1pt 2pt; }
pre {
    margin: 8pt 0 12pt;
    padding: 8pt;
    border: 0.5pt solid #cbd5e1;
    background: #f8fafc;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    tab-size: 4;
}
pre code { white-space: inherit; }
blockquote { margin: 8pt 0; padding-left: 10pt; border-left: 2pt solid #94a3b8; }
img { max-width: 100%; height: auto; }
hr { border: 0; border-top: 0.5pt solid #cbd5e1; margin: 12pt 0; }
"""


def render_markdown(source: Path) -> str:
    """Render UTF-8 Markdown, retaining tables, fenced code and Cyrillic text."""
    source = source.resolve()
    body = markdown.markdown(
        source.read_text(encoding="utf-8-sig"),
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html",
    )
    # Resolve relative links/images against the passport, not the temporary HTML.
    base_url = escape(source.parent.as_uri() + "/", quote=True)
    return (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n'
        '<meta charset="utf-8">\n'
        f'<base href="{base_url}">\n'
        f"<title>{escape(source.stem)}</title>\n"
        f"<style>{PRINT_CSS}</style>\n</head>\n<body>\n"
        f"{body}\n</body>\n</html>\n"
    )


def find_edge(edge_path: Path | None = None) -> Path:
    """Find Edge on PATH or in machine/per-user Windows installations."""
    if edge_path is not None:
        candidate = edge_path.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Edge executable not found: {candidate}")
        return candidate

    candidates = []
    for command in ("msedge", "msedge.exe", "microsoft-edge", "microsoft-edge-stable"):
        executable = shutil.which(command)
        if executable:
            candidates.append(Path(executable))
    for variable, default in (
        ("PROGRAMFILES", r"C:\Program Files"),
        ("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
        ("LOCALAPPDATA", None),
    ):
        root = os.environ.get(variable, default)
        if root:
            candidates.append(Path(root) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Microsoft Edge was not found. Supply --edge-path with its executable path."
    )


def generate_pdf(
    source: Path = DEFAULT_SOURCE,
    output: Path = DEFAULT_OUTPUT,
    edge_path: Path | None = None,
) -> Path:
    """Print a fresh PDF; remove temporary HTML/profile even if printing fails."""
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if source == output:
        raise ValueError("The PDF output must not overwrite the Markdown source.")
    html = render_markdown(source)
    edge = find_edge(edge_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Keep the candidate PDF beside its destination so replacement is atomic.
    # An existing PDF cannot be mistaken for a successful new browser export.
    with TemporaryDirectory(prefix="datacard-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        html_file = temporary / "datacard.html"
        pdf_file = temporary / "datacard.pdf"
        html_file.write_text(html, encoding="utf-8")
        command = [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-pdf-header-footer",
            f"--user-data-dir={temporary / 'edge-profile'}",
            f"--print-to-pdf={pdf_file}",
            html_file.as_uri(),
        ]
        subprocess.run(
            command, check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120, shell=False,
        )
        if not pdf_file.is_file() or pdf_file.stat().st_size == 0:
            raise RuntimeError("Edge exited without creating a nonempty PDF.")
        with pdf_file.open("rb") as exported:
            if exported.read(5) != b"%PDF-":
                raise RuntimeError("Edge output is not a PDF document.")
        pdf_file.replace(output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DEFAULT_SOURCE,
        help="Markdown passport path (default: Data/Data description.md)",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="PDF destination (default: Data/DatasetLocal/feature_store_v2/)",
    )
    parser.add_argument(
        "--edge-path", type=Path,
        help="Edge executable; otherwise search PATH and Windows installations",
    )
    args = parser.parse_args(argv)
    try:
        output = generate_pdf(args.source, args.output, args.edge_path)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Edge PDF export failed: {error.stderr or error}\n")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"PDF generation failed: {error}\n")
    print(f"PDF created from {args.source.resolve()}: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
