"""Run each eval case in a fresh headless Claude Code session, with and
without the paperplots plugin, then grade the transcripts and outputs.

    python evals/run_evals.py run   --out /tmp/pp-evals            # all cases, both variants
    python evals/run_evals.py run   --out /tmp/pp-evals --cases benchmark-bars --variants with
    python evals/run_evals.py grade --out /tmp/pp-evals            # prints a table, writes grades.json

"without" is whatever the user's normal setup is (other skills included),
so the comparison answers: does adding this plugin make figures better?
Each run costs real usage (about $1 per run).
"""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SKILL = REPO / "skills" / "paperplots"
sys.path.insert(0, str(HERE))
import make_data  # noqa: E402

CASES = json.loads((HERE / "cases.json").read_text())
TOOLS = "Bash Read Write Edit Skill Glob Grep"


def run_one(out: Path, case: dict, variant: str) -> str:
    ws = out / f"{case['id']}__{variant}"
    if (ws / "run.jsonl").exists():
        return f"skip {ws.name} (already run)"
    ws.mkdir(parents=True, exist_ok=True)
    make_data.make(case["data"], ws)
    cmd = ["claude", "-p", case["prompt"], "--output-format", "stream-json",
           "--verbose", "--permission-mode", "acceptEdits", "--allowedTools", TOOLS]
    if variant == "with":
        cmd += ["--plugin-dir", str(REPO), "--add-dir", str(SKILL)]
    with open(ws / "run.jsonl", "w") as f, open(ws / "run.err", "w") as e:
        code = subprocess.run(cmd, cwd=ws, stdout=f, stderr=e).returncode
    return f"done {ws.name} (exit {code})"


def _pdf_facts(pdf: Path) -> dict:
    b = pdf.read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", b)
    width = (float(box.group(3)) - float(box.group(1))) / 72 if box else None
    fonts = sorted({f.decode().split("+")[-1] for f in re.findall(rb"/BaseFont\s*/([^\s/>\]]+)", b)})
    return {"file": pdf.name, "width_in": round(width, 2) if width else None,
            "type3": b"/Type3" in b, "fonts": fonts}


def grade_one(ws: Path, case: dict) -> dict:
    skills, recipes, turns, cost, final, error = [], set(), None, None, "", True
    for line in (ws / "run.jsonl").read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for c in ev["message"].get("content", []):
                if c.get("type") == "tool_use" and c["name"] == "Skill":
                    skills.append(c["input"].get("skill", ""))
                if c.get("type") == "tool_use":
                    recipes |= set(re.findall(r"recipes/(s\d\d_\w+)\.py", json.dumps(c["input"])))
        elif ev.get("type") == "result":
            turns, cost = ev.get("num_turns"), ev.get("total_cost_usd")
            final, error = ev.get("result", ""), ev.get("is_error", True)
    pdfs = [_pdf_facts(p) for p in sorted(ws.rglob("*.pdf"))
            if "paperplots" not in p.parts]
    used = any("paperplots" in s for s in skills)
    w = case["width_in"]
    width_ok = None if w is None else any(
        p["width_in"] and abs(p["width_in"] - w) / w <= 0.03 for p in pdfs)
    return {"case": case["id"], "variant": ws.name.split("__")[1],
            "skills": skills, "used_paperplots": used, "recipes": sorted(recipes),
            # only meaningful when the plugin was loaded
            "trigger_ok": used == case["expect_skill"] if ws.name.endswith("__with") else None,
            "width_ok": width_ok, "type3": any(p["type3"] for p in pdfs),
            "latex_snippet": "\\includegraphics" in final,
            "tables": [p.name for p in sorted(ws.rglob("*.tex"))
                       if "paperplots" not in p.parts and "\\bottomrule" in p.read_text()],
            "pdfs": pdfs, "pngs": [str(p) for p in sorted(ws.rglob("*.png"))],
            "turns": turns, "cost_usd": round(cost or 0, 2), "error": error,
            "review": case["review"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "grade"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--variants", nargs="*", default=["with", "without"])
    ap.add_argument("--parallel", type=int, default=5)
    a = ap.parse_args()
    cases = [c for c in CASES if not a.cases or c["id"] in a.cases]
    if a.cmd == "run":
        jobs = [(c, v) for c in cases for v in a.variants]
        with ThreadPoolExecutor(a.parallel) as ex:
            for msg in ex.map(lambda cv: run_one(a.out, *cv), jobs):
                print(msg, flush=True)
        return
    grades = []
    for c in cases:
        for v in a.variants:
            ws = a.out / f"{c['id']}__{v}"
            if (ws / "run.jsonl").exists():
                grades.append(grade_one(ws, c))
    (a.out / "grades.json").write_text(json.dumps(grades, indent=2))
    fmt = "{:22} {:8} {:9} {:8} {:6} {:6} {:6} {:>5} {:>6}  {}"
    print(fmt.format("case", "variant", "trigger", "width", "type3", "latex", "error", "turns", "cost",
                     "recipes read / tables"))
    for g in grades:
        trig = {True: "ok", False: "WRONG", None: "-"}[g["trigger_ok"]]
        print(fmt.format(g["case"], g["variant"], trig,
                         str(g["width_ok"]), str(g["type3"]), str(g["latex_snippet"]),
                         str(g["error"]), str(g["turns"]), f"${g['cost_usd']}",
                         " ".join(g["recipes"] + g["tables"])))


if __name__ == "__main__":
    main()
