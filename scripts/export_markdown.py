#!/usr/bin/env python3
"""Export the entire TPU Notes site (index.qmd + all notebooks) into one Markdown file.

Usage:
    python3 scripts/export_markdown.py                  # writes tpu_notes.md
    python3 scripts/export_markdown.py -o out.md        # custom output path
    python3 scripts/export_markdown.py --no-outputs     # omit captured terminal outputs
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def discover_sources(root: Path) -> list[Path]:
    """Read page order from _quarto.yml (index.qmd + sidebar items, deduplicated)."""
    quarto_yml = root / "_quarto.yml"
    if quarto_yml.exists():
        text = quarto_yml.read_text(encoding="utf-8")
        # Extract `href: ...` from sidebar section first (if present), prepending index.qmd
        sidebar_idx = text.find("\n  sidebar:")
        sidebar_text = text[sidebar_idx:] if sidebar_idx != -1 else text
        hrefs = re.findall(r"^\s+href:\s+(\S+\.(?:qmd|ipynb))\s*$", sidebar_text, flags=re.MULTILINE)
        ordered = ["index.qmd", *hrefs]
        seen: set[Path] = set()
        paths: list[Path] = []
        for h in ordered:
            p = root / h
            if p.exists() and p not in seen:
                seen.add(p)
                paths.append(p)
        if paths:
            return paths
    paths = []
    if (root / "index.qmd").exists():
        paths.append(root / "index.qmd")
    paths.extend(sorted((root / "notebooks").glob("*.ipynb")))
    return paths


def render_qmd(path: Path) -> str:
    """Convert a .qmd file to clean Markdown (turning YAML title/subtitle into headings)."""
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n*", text, flags=re.DOTALL)
    header_lines: list[str] = []
    body = text
    if m:
        fm = m.group(1)
        body = text[m.end():]
        title_m = re.search(r'^title:\s*"?(.+?)"?\s*$', fm, flags=re.MULTILINE)
        sub_m = re.search(r'^subtitle:\s*"?(.+?)"?\s*$', fm, flags=re.MULTILINE)
        if title_m:
            header_lines.append(f"# {title_m.group(1)}")
        if sub_m:
            header_lines.append(f"\n_{sub_m.group(1)}_")
    prefix = "\n".join(header_lines).strip()
    return f"{prefix}\n\n{body.strip()}" if prefix else body.strip()


def find_plot_png(nb_path: Path) -> str | None:
    """Find the companion PNG saved next to a notebook (e.g. 02_..._v5e1.png)."""
    matches = sorted(nb_path.parent.glob(f"{nb_path.stem}_*.png"))
    if matches:
        return matches[0].relative_to(ROOT).as_posix()
    return None


def render_ipynb(path: Path, include_outputs: bool = True) -> str:
    """Convert a .ipynb notebook (markdown, code, stdout outputs, plot links) to Markdown."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    plot_png = find_plot_png(path)
    plot_linked = False

    for cell in nb.get("cells", []):
        cell_type = cell.get("cell_type")
        src = "".join(cell.get("source", "")).strip()
        if not src:
            continue

        if cell_type == "markdown":
            parts.append(src)
        elif cell_type == "code":
            parts.append(f"```python\n{src}\n```")

            if include_outputs:
                stdout_chunks: list[str] = []
                has_image = False
                for out in cell.get("outputs", []):
                    otype = out.get("output_type")
                    if otype == "stream":
                        stdout_chunks.append("".join(out.get("text", "")))
                    elif otype in ("display_data", "execute_result"):
                        data = out.get("data", {})
                        if "image/png" in data:
                            has_image = True
                        elif "text/plain" in data:
                            txt = "".join(data["text/plain"]).strip()
                            if txt and not txt.startswith("<Figure size"):
                                stdout_chunks.append(txt + "\n")

                stdout_text = "".join(stdout_chunks).strip()
                if stdout_text:
                    parts.append(f"**Output:**\n\n```text\n{stdout_text}\n```")
                if has_image and plot_png and not plot_linked:
                    parts.append(f"![{path.stem} plot]({plot_png})")
                    plot_linked = True

    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TPU Notes site to a single Markdown file.")
    parser.add_argument("-o", "--output", default=str(ROOT / "tpu_notes.md"), help="Output Markdown path")
    parser.add_argument("--no-outputs", action="store_true", help="Exclude captured terminal outputs")
    args = parser.parse_args()

    sources = discover_sources(ROOT)
    sections: list[str] = []
    for src in sources:
        if src.suffix == ".qmd":
            sections.append(render_qmd(src))
        elif src.suffix == ".ipynb":
            sections.append(render_ipynb(src, include_outputs=not args.no_outputs))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined = "\n\n---\n\n".join(sections) + "\n"
    out_path.write_text(combined, encoding="utf-8")

    n_lines = combined.count("\n")
    size_kb = out_path.stat().st_size / 1024
    print(f"Exported {len(sources)} pages -> {out_path} ({n_lines:,} lines, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
