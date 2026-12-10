#!/usr/bin/env python3
"""


Loop:  Define -> Plan -> Act -> Monitor -> Adapt
  - Programmer LLM writes / revises the code                       (Act)
  - Real tests are executed in a subprocess                        (Monitor - objective)
  - An independent Reviewer LLM critiques the code per goal        (Monitor - opinion)
  - goals_met(): one-word True/False verdict from the critique     (stop signal)
  - Stop when tests pass AND judge says True, else feed back       (Adapt)
    failing tests + critique, up to --max-iter iterations.
Every iteration is logged to kpi_runs.json, then dashboard.html is generated.


"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# ----------------------------------------------------------------- 01 DEFINE
USE_CASE = (
    "Write a Python function binary_gap(n) that returns the BinaryGap of a given "
    "positive integer: the longest sequence of consecutive zeros surrounded by ones "
    "in the binary representation of n (0 if there is none)."
)
GOALS = {
    "simple": "Simple to understand (max 40 lines of code, max 100 characters per line)",
    "correct": "Functionally correct",
    "edge_cases": "Handles comprehensive edge cases",
    "positive_only": "Positive integer input only (raise ValueError/TypeError otherwise)",
    "prints_examples": "Prints results with a few examples when run as a script",
}
GOALS_TEXT = "\n".join(f"- {v}" for v in GOALS.values())

# ------------------------------------------------- 04 MONITOR: real tests
TEST_RUNNER = r'''
import json, sys, importlib.util

def ref(n):
    return max(len(g) for g in bin(n)[2:].strip("0").split("1"))

results = []
def check(goal, name, fn):
    try:
        results.append({"goal": goal, "name": name, "passed": bool(fn())})
    except Exception as e:
        results.append({"goal": goal, "name": name, "passed": False, "error": repr(e)[:120]})

try:
    spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = mod.binary_gap
except Exception as e:
    print(json.dumps({"load_error": repr(e)[:200]}))
    sys.exit(0)

for n in (9, 529, 20, 15, 32, 1041):
    check("correct", f"binary_gap({n})", lambda n=n: f(n) == ref(n))
for n in (1, 2, 5, 6, 2**31 - 1, 2**30, 1376796946, 561892):
    check("edge_cases", f"binary_gap({n})", lambda n=n: f(n) == ref(n))

def raises(x):
    try:
        f(x)
    except (ValueError, TypeError):
        return True
    return False
for x in (0, -5, 3.5, "12", None):
    check("positive_only", f"rejects {x!r}", lambda x=x: raises(x))
print(json.dumps({"results": results}))
'''


def run_tests(code: str) -> dict:
    """Execute the candidate code for real and return a per-goal report."""
    results = []
    with tempfile.TemporaryDirectory() as d:
        cand = Path(d, "candidate.py")
        cand.write_text(code, encoding="utf-8")
        runner = Path(d, "runner.py")
        runner.write_text(TEST_RUNNER, encoding="utf-8")

        try:
            p = subprocess.run([sys.executable, str(runner), str(cand)],
                               capture_output=True, text=True, timeout=15)
            last = (p.stdout.strip().splitlines() or ["{}"])[-1]
            data = json.loads(last)
            if "results" not in data and "load_error" not in data:
                data = {"load_error": (p.stderr or "no output")[-200:]}
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            data = {"load_error": repr(e)[:200]}

        if "load_error" in data:
            for g in ("correct", "edge_cases", "positive_only"):
                results.append({"goal": g, "name": "module loads", "passed": False,
                                "error": data["load_error"]})
        else:
            results += data["results"]

        name = "script prints >= 2 example lines"
        try:
            # UTF-8: on Windows, printing e.g. an arrow into a pipe would otherwise crash
            p = subprocess.run([sys.executable, str(cand)], capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=15,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            lines = [l for l in p.stdout.splitlines() if l.strip()]
            results.append({"goal": "prints_examples", "name": name,
                            "passed": p.returncode == 0 and len(lines) >= 2,
                            "error": p.stderr[-200:]})
        except subprocess.TimeoutExpired:
            results.append({"goal": "prints_examples", "name": name,
                            "passed": False, "error": "timeout"})

    # "simple" can't be unit-tested: use a static proxy
    loc = [l for l in code.splitlines() if l.strip() and not l.strip().startswith("#")]
    results.append({"goal": "simple", "name": "<= 40 lines of code", "passed": len(loc) <= 40})
    results.append({"goal": "simple", "name": "no line > 100 chars",
                    "passed": all(len(l) <= 100 for l in code.splitlines())})

    by_goal = {g: all(r["passed"] for r in results if r["goal"] == g) for g in GOALS}
    passed = sum(r["passed"] for r in results)
    return {"results": results, "passed": passed, "total": len(results),
            "by_goal": by_goal, "all_pass": passed == len(results)}


# ------------------------------------------------------------ LLM roles
def generate_prompt(prev_code: str, feedback: str) -> str:
    p = f"""You are a Python programmer.
Use case: {USE_CASE}
Goals:
{GOALS_TEXT}
Return ONLY the complete Python file in a single ```python block."""
    if prev_code:
        p += f"""

Your previous version:
```python
{prev_code}
```
Feedback to address:
{feedback}
Revise the code so that every goal is met."""
    return p


def review_prompt(code: str) -> str:
    return f"""You are an independent code reviewer. You did NOT write this code.
Goals:
{GOALS_TEXT}
Code:
```python
{code}
```
For each goal write one line: PASS or FAIL, then a short reason. Be strict."""


def judge_prompt(feedback: str) -> str:  # same idea as the goals_met() slide
    return f"""You are an AI reviewer.
Here are the goals: {GOALS_TEXT}
Here is the feedback: {feedback}
Have the goals been met?
Respond with only one word: True or False."""


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip() + "\n"


def make_llm(provider: str, model: str | None, temperature: float):
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model or "openai/gpt-oss-120b", temperature=temperature,
                        max_retries=8)  # free tier: wait and retry on 429
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or "gemini-2.5-flash", temperature=temperature)
    raise ValueError(f"unknown provider {provider}")


def call(llm, prompt: str) -> tuple[str, int]:
    r = llm.invoke(prompt)
    content = r.content
    if isinstance(content, list):  # some providers return content parts
        content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    usage = getattr(r, "usage_metadata", None) or {}
    return content, int(usage.get("total_tokens", 0) or 0)


class LLMRoles:
    """Programmer and Reviewer are two separate LLM instances (can be two models)."""

    def __init__(self, provider, model, reviewer_model):
        self.programmer = make_llm(provider, model, temperature=0.3)
        self.reviewer = make_llm(provider, reviewer_model or model, temperature=0.0)

    def new_run(self):
        pass

    def write(self, prev_code, feedback):
        text, tok = call(self.programmer, generate_prompt(prev_code, feedback))
        return extract_code(text), tok

    def review(self, code):
        return call(self.reviewer, review_prompt(code))

    def judge(self, critique):
        text, tok = call(self.reviewer, judge_prompt(critique))
        return text.strip().lower().strip(".") == "true", tok

    def extra_latency(self):
        return 0.0


# ------------------------------------------------------- --simulate mode
SIM_VERSIONS = [
    # v0: buggy (counts trailing zeros), no validation, no examples
    '''# sim-version: 0
def binary_gap(n):
    b = bin(n)[2:]
    return max((len(z) for z in b.split("1")), default=0)
''',
    # v1: correct, prints examples, but accepts 0 / negatives
    '''# sim-version: 1
def binary_gap(n):
    gaps = bin(n)[2:].strip("0").split("1")
    return max(len(g) for g in gaps)


if __name__ == "__main__":
    for n in (9, 529, 20, 15, 32):
        print(n, "->", binary_gap(n))
''',
    # v2: meets every goal
    '''# sim-version: 2
def binary_gap(n):
    """Longest run of zeros surrounded by ones in the binary form of n."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int")
    if n <= 0:
        raise ValueError("n must be a positive integer")
    gaps = bin(n)[2:].strip("0").split("1")
    return max(len(g) for g in gaps)


if __name__ == "__main__":
    for n in (9, 529, 20, 15, 32, 1041):
        print(f"binary_gap({n}) = {binary_gap(n)}  ({bin(n)[2:]})")
''',
]


class SimRoles:
    """Fake LLMs (canned code + noisy judge). The tests still run for real."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.v = None

    def new_run(self):
        self.v = None

    def write(self, prev_code, feedback):
        if self.v is None:
            self.v = self.rng.choices([0, 1, 2], weights=[0.5, 0.35, 0.15])[0]
        elif self.v < 2 and self.rng.random() < 0.75:
            self.v += 1
        return SIM_VERSIONS[self.v], self.rng.randint(350, 750)

    def review(self, code):
        good = "sim-version: 2" in code
        lines = []
        for g in GOALS.values():
            ok = self.rng.random() < (0.92 if good else 0.55)
            lines.append(f"{'PASS' if ok else 'FAIL'} - {g}")
        return "\n".join(lines), self.rng.randint(250, 500)

    def judge(self, critique):
        # the judge is an *opinion*: it sometimes approves broken code and vice versa
        good = critique.count("FAIL") == 0
        p_true = 0.85 if good else 0.25
        return self.rng.random() < p_true, self.rng.randint(60, 120)

    def extra_latency(self):
        return round(self.rng.uniform(2.0, 7.0), 2)


# ------------------------------------------- 02 PLAN + 03 ACT + 05 ADAPT loop
def run_agent(run_id: int, roles, max_iter: int):
    roles.new_run()
    records, code, feedback, done = [], "", "", False
    for it in range(1, max_iter + 1):
        t0 = time.time()
        code, tok_p = roles.write(code, feedback)          # Act
        tests = run_tests(code)                            # Monitor (objective)
        critique, tok_r = roles.review(code)               # Monitor (independent reviewer)
        verdict, tok_j = roles.judge(critique)             # stop signal
        secs = round(time.time() - t0 + roles.extra_latency(), 2)
        done = tests["all_pass"] and verdict

        records.append({
            "run_id": run_id,
            "iteration": it,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "judge_verdict": verdict,
            "tests_passed": tests["passed"],
            "tests_total": tests["total"],
            "tests_all_pass": tests["all_pass"],
            "goals": tests["by_goal"],
            "tokens": tok_p + tok_r + tok_j,
            "seconds": secs,
            "goal_met": done,
            "failed_tests": [f"{r['name']} {r.get('error', '')}".strip()
                             for r in tests["results"] if not r["passed"]],
            "final": False,
        })
        print(f"[run {run_id:02d}] iter {it}: tests {tests['passed']}/{tests['total']} "
              f"| judge {verdict!s:5} | {'DONE' if done else 'retry'}")
        if done:
            break

        failed = [f"- [{r['goal']}] {r['name']}" for r in tests["results"] if not r["passed"]]
        feedback = critique + (
            "\n\nFailing tests:\n" + "\n".join(failed) if failed
            else "\n\nAll tests pass, but the reviewer is not satisfied yet."
        )                                                  # Adapt
    records[-1]["final"] = True
    return records, code, done


# ---------------------------------------------------------------- KPIs
def compute_kpis(records: list[dict]) -> dict:
    finals = [r for r in records if r["final"]]
    n_runs = len(finals)
    succ = [r for r in finals if r["goal_met"]]
    agree = sum(r["judge_verdict"] == r["tests_all_pass"] for r in records)
    conf = {
        "true_pass": sum(r["judge_verdict"] and r["tests_all_pass"] for r in records),
        "true_fail": sum(r["judge_verdict"] and not r["tests_all_pass"] for r in records),
        "false_pass": sum(not r["judge_verdict"] and r["tests_all_pass"] for r in records),
        "false_fail": sum(not r["judge_verdict"] and not r["tests_all_pass"] for r in records),
    }
    max_it = max((r["iteration"] for r in records), default=0)
    pass_by_iter = []
    for k in range(1, max_it + 1):
        rows = [r for r in records if r["iteration"] == k]
        pass_by_iter.append(round(100 * sum(r["tests_passed"] for r in rows)
                                  / max(1, sum(r["tests_total"] for r in rows)), 1))
    return {
        "runs": n_runs,
        "iterations_total": len(records),
        "goal_attainment": round(100 * len(succ) / max(1, n_runs), 1),
        "iterations_to_success": round(sum(r["iteration"] for r in succ) / max(1, len(succ)), 2),
        "test_pass_rate": round(100 * sum(r["tests_passed"] for r in records)
                                / max(1, sum(r["tests_total"] for r in records)), 1),
        "judge_test_agreement": round(100 * agree / max(1, len(records)), 1),
        "confusion": conf,
        "goal_attainment_per_goal": {
            g: round(100 * sum(r["goals"][g] for r in finals) / max(1, n_runs), 1) for g in GOALS
        },
        "pass_rate_by_iteration": pass_by_iter,
        "avg_tokens_per_run": round(sum(r["tokens"] for r in records) / max(1, n_runs)),
        "avg_seconds_per_run": round(sum(r["seconds"] for r in records) / max(1, n_runs), 1),
    }


# ------------------------------------------------------------ dashboard
DASHBOARD = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent KPI Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#f6f5fb;--card:#fff;--ink:#110e1c;--muted:#5d5a6b;--line:#e6e3f0;--accent:#7b5cc4;--accent2:#c4b2ee;--ok:#2f9e6e;--bad:#d1495b;--dark:#110e1c}
@media (prefers-color-scheme: dark){:root{--bg:#0d0b16;--card:#17142a;--ink:#f1eefb;--muted:#a6a1bb;--line:#2a2540;--dark:#211c3a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 16px 56px}
.eyebrow{letter-spacing:.18em;text-transform:uppercase;font-size:12px;color:var(--muted)}
h1{font-size:clamp(26px,4vw,40px);margin:6px 0 4px;letter-spacing:-.02em}
.sub{color:var(--muted);margin:0 0 24px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;background:var(--dark);border-radius:14px;padding:22px}
.tile .n{font-size:34px;font-weight:700;color:#d9cdf7}.tile .k{letter-spacing:.12em;text-transform:uppercase;font-size:11px;color:#bdb6d6}
.tile .d{color:#e9e5f5;font-size:13px;margin-top:4px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
.card h2{font-size:16px;margin:0 0 12px}.chart{position:relative;height:260px}
.conf{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;font-size:14px}
.conf div{padding:12px;border-radius:8px;text-align:center}.conf .h{color:var(--muted);background:none;padding:6px}
.agree{background:color-mix(in srgb,var(--ok) 18%,transparent)}.dis{background:color-mix(in srgb,var(--bad) 18%,transparent)}
.conf b{display:block;font-size:24px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:600}.pill{padding:2px 8px;border-radius:99px;font-size:12px;font-weight:600}
.y{background:color-mix(in srgb,var(--ok) 20%,transparent);color:var(--ok)}.n_{background:color-mix(in srgb,var(--bad) 20%,transparent);color:var(--bad)}
.foot{color:var(--muted);font-size:13px;margin-top:14px}.scroll{overflow-x:auto}
@media (max-width:800px){.tiles{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}}
</style></head><body><main>
<div class="eyebrow">Goal setting &amp; monitoring · KPI dashboard</div>
<h1>Is the loop actually working?</h1>
<p class="sub" id="meta"></p>
<section class="tiles" id="tiles"></section>
<section class="grid">
  <div class="card"><h2>Attainment per goal (final iteration)</h2><div class="chart"><canvas id="cGoals"></canvas></div></div>
  <div class="card"><h2>Iterations per run</h2><div class="chart"><canvas id="cIters"></canvas></div></div>
  <div class="card"><h2>Test pass rate by iteration</h2><div class="chart"><canvas id="cPass"></canvas></div></div>
  <div class="card"><h2>Judge vs tests (all iterations)</h2><div class="conf" id="conf"></div>
    <p class="foot">Green = the LLM judge agrees with the executable tests. Red, top-right = the judge approved code that fails tests (the "grades its own homework" risk).</p></div>
</section>
<section class="card" style="margin-top:16px"><h2>Runs</h2><div class="scroll"><table id="runs"></table></div></section>
</main>
<script>
const DATA = __DATA__;
const K = DATA.kpis, R = DATA.records, GOALS = DATA.goals;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
document.getElementById('meta').textContent =
  `${DATA.meta.mode} · ${K.runs} runs · ${K.iterations_total} iterations · max ${DATA.meta.max_iter} iterations/run · generated ${DATA.meta.generated}`;
const tiles = [
  ['01','Goal attainment',K.goal_attainment+'%','runs meeting every goal within the cap'],
  ['02','Iterations to success',K.iterations_to_success,'average loops for successful runs'],
  ['03','Test pass rate',K.test_pass_rate+'%','executable tests passed (objective)'],
  ['04','Judge–test agreement',K.judge_test_agreement+'%','LLM True/False matches the tests']];
document.getElementById('tiles').innerHTML = tiles.map(t=>`<div class="tile"><div class="k">${t[0]} · ${t[1]}</div><div class="n">${t[2]}</div><div class="d">${t[3]}</div></div>`).join('');
const c = K.confusion;
document.getElementById('conf').innerHTML = `
  <div class="h"></div><div class="h">Tests pass</div><div class="h">Tests fail</div>
  <div class="h">Judge True</div><div class="agree"><b>${c.true_pass}</b>agree</div><div class="dis"><b>${c.true_fail}</b>false approval</div>
  <div class="h">Judge False</div><div class="dis"><b>${c.false_pass}</b>missed success</div><div class="agree"><b>${c.false_fail}</b>agree</div>`;
const finals = R.filter(r=>r.final);
document.getElementById('runs').innerHTML = '<tr><th>Run</th><th>Iterations</th><th>Goal met</th><th>Tests (final)</th><th>Judge (final)</th><th>Tokens</th><th>Seconds</th></tr>' +
  finals.map(f=>{const rr=R.filter(r=>r.run_id===f.run_id);
    return `<tr><td>#${f.run_id}</td><td>${f.iteration}</td><td><span class="pill ${f.goal_met?'y':'n_'}">${f.goal_met?'yes':'no'}</span></td><td>${f.tests_passed}/${f.tests_total}</td><td>${f.judge_verdict}</td><td>${rr.reduce((a,r)=>a+r.tokens,0)}</td><td>${rr.reduce((a,r)=>a+r.seconds,0).toFixed(1)}</td></tr>`}).join('');
if (window.Chart) {
  Chart.defaults.color = css('--muted'); Chart.defaults.borderColor = css('--line');
  new Chart(cGoals,{type:'bar',data:{labels:Object.values(GOALS),datasets:[{data:Object.keys(GOALS).map(g=>K.goal_attainment_per_goal[g]),backgroundColor:css('--accent'),borderRadius:6}]},
    options:{indexAxis:'y',maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{min:0,max:100,ticks:{callback:v=>v+'%'}}}}});
  const maxIt = DATA.meta.max_iter, labs=[...Array(maxIt).keys()].map(i=>String(i+1));
  const cnt = ok => labs.map(l=>finals.filter(f=>f.iteration==l && f.goal_met===ok).length);
  new Chart(cIters,{type:'bar',data:{labels:labs,datasets:[{label:'goal met',data:cnt(true),backgroundColor:css('--accent'),borderRadius:4},{label:'stopped at cap',data:cnt(false),backgroundColor:css('--accent2'),borderRadius:4}]},
    options:{maintainAspectRatio:false,scales:{x:{stacked:true,title:{display:true,text:'iterations used'}},y:{stacked:true,ticks:{precision:0},title:{display:true,text:'runs'}}}}});
  new Chart(cPass,{type:'line',data:{labels:K.pass_rate_by_iteration.map((_,i)=>'iter '+(i+1)),datasets:[{data:K.pass_rate_by_iteration,borderColor:css('--accent'),backgroundColor:css('--accent'),tension:.3,pointRadius:4}]},
    options:{maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{y:{min:0,max:100,ticks:{callback:v=>v+'%'}}}}});
} else {
  document.querySelectorAll('.chart').forEach(e=>e.innerHTML='<p class="foot">Charts need an internet connection (Chart.js CDN).</p>');
}
</script></body></html>
'''


def build_dashboard(path: Path, payload: dict):
    path.write_text(DASHBOARD.replace("__DATA__", json.dumps(payload)), encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Goal setting & monitoring code agent")
    ap.add_argument("--simulate", action="store_true", help="offline mode, no API key")
    ap.add_argument("--provider", default="groq", choices=["openai", "groq", "gemini"])
    ap.add_argument("--model", help="programmer model (provider default otherwise)")
    ap.add_argument("--reviewer-model", help="reviewer/judge model (defaults to --model)")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=".", help="output folder")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "solutions").mkdir(parents=True, exist_ok=True)
    roles = SimRoles(random.Random(args.seed)) if args.simulate else \
        LLMRoles(args.provider, args.model, args.reviewer_model)

    records = []
    for run_id in range(1, args.runs + 1):
        recs, code, done = run_agent(run_id, roles, args.max_iter)
        records += recs
        if done:  # 05: goals met -> save the .py file
            (out / "solutions" / f"binary_gap_run{run_id:02d}.py").write_text(code, encoding="utf-8")

        kpis = compute_kpis(records)
        payload = {
            "meta": {"mode": "simulated" if args.simulate else f"{args.provider} ({args.model or 'default model'})",
                     "max_iter": args.max_iter, "use_case": USE_CASE,
                     "generated": datetime.now().strftime("%Y-%m-%d %H:%M")},
            "goals": GOALS, "kpis": kpis, "records": records,
        }
        (out / "kpi_runs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        build_dashboard(out / "dashboard.html", payload)

    print("\n=== KPIs ===")
    print(f"Goal attainment       : {kpis['goal_attainment']}%")
    print(f"Iterations to success : {kpis['iterations_to_success']}")
    print(f"Test pass rate        : {kpis['test_pass_rate']}%")
    print(f"Judge-test agreement  : {kpis['judge_test_agreement']}%")
    print(f"-> {out / 'kpi_runs.json'} , {out / 'dashboard.html'}")


if __name__ == "__main__":
    main()