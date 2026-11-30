"""Vista compacta de un notebook Jupyter: código/markdown sin outputs pesados.

Uso:
  python nb_peek.py NB.ipynb --list
  python nb_peek.py NB.ipynb --cells 3-7,10
  python nb_peek.py NB.ipynb --grep "Xception|load_weights"
  python nb_peek.py NB.ipynb --cells 22 --outputs --max-out 20
"""
import argparse
import json
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_ranges(spec, n):
    idx = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            idx.update(range(int(a), min(int(b), n - 1) + 1))
        else:
            idx.add(int(part))
    return sorted(i for i in idx if 0 <= i < n)


def text_outputs(cell, max_lines):
    lines = []
    for o in cell.get("outputs", []):
        if "text" in o:
            t = "".join(o["text"])
        elif "data" in o and "text/plain" in o["data"]:
            t = "".join(o["data"]["text/plain"])
        elif o.get("output_type") == "error":
            t = f"{o.get('ename')}: {o.get('evalue')}"
        else:
            continue
        lines.extend(t.splitlines())
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} líneas más)"]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cells")
    ap.add_argument("--grep")
    ap.add_argument("--outputs", action="store_true")
    ap.add_argument("--max-out", type=int, default=15)
    a = ap.parse_args()

    with open(a.notebook, encoding="utf-8") as f:
        nb = json.load(f)
    cells = nb["cells"]

    if a.list or not (a.cells or a.grep):
        for i, c in enumerate(cells):
            src = "".join(c["source"]).strip().splitlines()
            first = src[0][:90] if src else ""
            n_out = len(c.get("outputs", []))
            tag = "md " if c["cell_type"] == "markdown" else "py "
            print(f"[{i:>3}] {tag} {len(src):>4}L out={n_out:<2} {first}")
        return

    sel = parse_ranges(a.cells, len(cells)) if a.cells else range(len(cells))
    rx = re.compile(a.grep) if a.grep else None
    for i in sel:
        c = cells[i]
        src = "".join(c["source"])
        if rx and not rx.search(src):
            continue
        print(f"--- [{i}] {c['cell_type']}")
        print(src.rstrip())
        if a.outputs and c["cell_type"] == "code":
            out = text_outputs(c, a.max_out)
            if out:
                print(">>> output")
                print("\n".join(out))


if __name__ == "__main__":
    main()
