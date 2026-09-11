"""Executive brief — written as HTML and as PDF, both from the certified marts.

The content lives in `app/brief.py` so the Streamlit app can serve the identical PDF
from a download button. This script is the command-line entry point the RUNBOOK and
the pipeline call; it composes the brief once and hands it to both renderers, so the
two files cannot disagree.

    python docs/build_one_pager.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import brief as B
from config import CFG

OUT_HTML = Path(__file__).resolve().parent / "one_pager.html"
OUT_PDF = Path(__file__).resolve().parent / "one_pager.pdf"


def main() -> None:
    b = B.load_brief(CFG.marts_path)
    OUT_HTML.write_text(B.render_html(b))
    OUT_PDF.write_bytes(B.render_pdf(b))
    for p in (OUT_HTML, OUT_PDF):
        print(f"Wrote {p.relative_to(Path.cwd()) if p.is_relative_to(Path.cwd()) else p} "
              f"({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
