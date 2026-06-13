from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


def markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    materialized = [list(row) for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    if not materialized:
        materialized = [["无"] + [""] * (len(headers) - 1)]
    for row in materialized:
        cells = []
        for cell in row:
            text = "" if cell is None else str(cell)
            cells.append(text.replace("\n", " ").replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
