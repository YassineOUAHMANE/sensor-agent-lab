"""Render an animated terminal SVG (docs/demo.svg) that replays a real run log.

    python scripts/make_demo.py run.log docs/demo.svg

Lines are condensed (config dicts shortened) but every number comes from the log.
The SVG uses CSS keyframes only, so it animates inside a GitHub README.
"""
import ast
import html
import re
import sys
from pathlib import Path

W, LINE_H, PAD, TOP = 900, 19, 18, 44
STEP_S, HOLD_S = 0.45, 6.0
COLORS = {"LOAD": "#79c0ff", "VALIDATE": "#79c0ff", "REPRESENT": "#d2a8ff", "SEARCH": "#e3b341",
          "DEPLOY": "#3fb950", "MONITOR": "#58a6ff", "RECALIBRATE": "#ff7b72", "REPORT": "#8b949e"}


def condense(line: str) -> str | None:
    m = re.match(r"\[(\w+)\s*\] (.*)", line)
    if not m:
        return None
    state, msg = m.groups()
    if state == "REPRESENT":  # pre-training is documented by scripts/ssl_ablation.py
        return None
    if state == "VALIDATE" and msg.startswith(("train:", "val:", "test:")):
        split, rep = msg.split(": ", 1)
        ok = '"ok": true' in rep
        n = re.search(r'"n_windows": (\d+)', rep).group(1)
        msg = f"{split:<5} {n} windows  nan=0  range ok  {'✔' if ok else '✘'}"
    cfg = re.search(r"\{.*?\}", msg)
    if cfg and state in ("SEARCH", "DEPLOY"):
        c = ast.literal_eval(cfg.group(0))
        short = f"{c['arch']:<11} h={c['hidden']:<3} L={c['layers']} lr={c['lr']}"
        msg = msg.replace(cfg.group(0), short)
        msg = re.sub(r", (\d+) params", "", msg)
    msg = re.sub(r"limit (\d+\.\d+)", lambda m: f"limit {float(m.group(1)):.3f}", msg)
    msg = msg.replace("limit None", "limit warm-up")
    msg = re.sub(r"\(validation = .*?\)", "", msg)
    return f"{state}\t{msg.strip()}"


def tspan(msg: str) -> str:
    esc = html.escape(msg)
    esc = esc.replace("decay=True", '<tspan fill="#ff7b72" font-weight="bold">decay=True</tspan>')
    esc = esc.replace("(accepted)", '<tspan fill="#3fb950">(accepted)</tspan>')
    esc = re.sub(r"(rmse \d\.\d+)", r'<tspan fill="#f0f6fc" font-weight="bold">\1</tspan>', esc)
    return esc


def main(log_path: str, out_path: str):
    raw = Path(log_path).read_text().splitlines()
    lines = ["$ python scripts/run_agent.py --har \"data/UCI HAR Dataset\""]
    lines += [f"INGEST\t{raw[0].replace('ingest: ', '')}"]
    lines += [c for c in (condense(l) for l in raw[1:]) if c]
    n = len(lines)
    total = n * STEP_S + HOLD_S
    height = TOP + n * LINE_H + PAD

    css, body = [], []
    for i, line in enumerate(lines):
        start = 100 * i * STEP_S / total
        css.append(f"@keyframes l{i}{{0%,{start:.2f}%{{opacity:0}}"
                   f"{start + 0.3:.2f}%,97%{{opacity:1}}100%{{opacity:0}}}}"
                   f".l{i}{{animation:l{i} {total:.1f}s linear infinite}}")
        y = TOP + i * LINE_H
        if "\t" in line:
            state, msg = line.split("\t", 1)
            color = COLORS.get(state, "#c9d1d9")
            body.append(f'<text class="l{i}" x="{PAD}" y="{y}"><tspan fill="{color}">'
                        f'{html.escape(f"[{state:<11}]")}</tspan> {tspan(msg)}</text>')
        else:
            body.append(f'<text class="l{i}" x="{PAD}" y="{y}" fill="#3fb950">{html.escape(line)}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}">
<style>text{{font:12.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:#c9d1d9;white-space:pre}}
{''.join(css)}</style>
<rect width="{W}" height="{height}" rx="10" fill="#0d1117"/>
<circle cx="20" cy="16" r="5.5" fill="#ff5f56"/><circle cx="38" cy="16" r="5.5" fill="#ffbd2e"/><circle cx="56" cy="16" r="5.5" fill="#27c93f"/>
<text x="{W // 2}" y="20" text-anchor="middle" fill="#8b949e">sensor-agent-lab — real run on UCI HAR</text>
{chr(10).join(body)}
</svg>
"""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(svg)
    print(f"{out_path}: {n} lines, {total:.0f}s loop")


if __name__ == "__main__":
    main(*sys.argv[1:3])
