"""16. Tables. Each recipe returns LaTeX; write it to tables/<name>.tex and
\\input it. Preamble: \\usepackage{booktabs,amssymb,graphicx}
\\usepackage[table]{xcolor}."""
from pathlib import Path

import numpy as np

import paperplots as pp
from _registry import recipe

ROWS = ["Base-A", "Base-B", "Base-C", "Ours"]
COLS = ["MMLU", "GSM8K", "HumanEval", "ECE"]
MEAN = np.array([[69.4, 58.1, 60.3, 7.2], [66.0, 61.7, 51.9, 5.8],
                 [63.2, 52.4, 47.1, 9.1], [72.1, 64.3, 58.2, 4.9]])
STD = np.array([[0.4, 1.1, 0.9, 0.3], [0.6, 0.8, 1.2, 0.4],
                [0.5, 1.3, 1.0, 0.5], [0.3, 0.7, 0.8, 0.2]])
HB = [True, True, True, False]


@recipe("Booktabs results table (best bold, 2nd underlined)", kind="table")
def booktabs():
    return pp.booktabs_table(ROWS, COLS, MEAN, higher_better=HB, highlight_row="Ours",
                             caption="Results. Best in bold, second underlined.")


@recipe("Table with mean ± std over seeds", kind="table")
def mean_std():
    return pp.booktabs_table(ROWS, COLS, MEAN, std=STD, higher_better=HB,
                             highlight_row="Ours",
                             caption="Mean $\\pm$ std over 5 seeds.")


@recipe("Heat-coloured table (cell shade = rank in column)", kind="table")
def heat_table():
    return pp.booktabs_table(ROWS, COLS, MEAN, higher_better=HB, cell_cmap="Blues",
                             caption="Darker = better within each column.")


@recipe("Table with sparklines and mini bars", kind="table")
def sparkline_table(outdir=Path(__file__).resolve().parent / "out"):
    outdir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Final accuracy, training curve and share of wins.}",
             r"\begin{tabular}{lrcl}", r"\toprule",
             r"Method & Acc. & Curve & Wins \\", r"\midrule"]
    for k, (name, acc, wins) in enumerate(zip(ROWS, MEAN[:, 0], [12, 18, 6, 64])):
        curve = acc - 25 * np.exp(-np.arange(30) / (6 + k)) + rng.normal(0, 0.4, 30)
        spark = pp.sparkline(curve, outdir / f"spark_{k}")
        bar = rf"\textcolor[HTML]{{{pp.FOCAL[1:]}}}{{\rule{{{wins / 100 * 3:.2f}em}}{{1.2ex}}}} {wins}\%"
        cell = rf"\textbf{{{acc:.1f}}}" if acc == MEAN[:, 0].max() else f"{acc:.1f}"
        lines.append(f"{name} & {cell} & {spark} & {bar} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


@recipe("Ablation table (check marks per component)", kind="table")
def ablation():
    comps = ["Aug.", "EMA", "Warmup"]
    on = [[1, 1, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]]
    scores = [[72.1, 64.3], [70.9, 61.4], [71.6, 63.0], [71.2, 62.8], [68.0, 57.9]]
    return pp.ablation_table(comps, on, ["MMLU", "GSM8K"], scores,
                             caption="Removing any component hurts.")
