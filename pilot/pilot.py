# Original M2 pilot (Dec 6, 2026). One line CALC/ANSWER protocol with no free text
# reasoning, 30 GSM8K problems, Llama 3.1 8B, 40% fault rate. Kept for provenance;
# the final study uses experiment.py. See the report, Section 3.5.
import os, re, random, ast, operator, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from openai import OpenAI

MODEL = "meta-llama/llama-3.1-8b-instruct"
N = 30; RATE = 0.4; SEED = 0; MAX_STEPS = 10; WORKERS = 16
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
       ast.USub: operator.neg, ast.UAdd: operator.pos}
def safe_eval(expr):
    expr = expr.replace(",", "").replace("$", "").replace("^", "**").replace("x", "*").split("=")[0].strip()
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
        raise ValueError("bad expression")
    return ev(ast.parse(expr, mode="eval"))

def fmt(v):
    v = round(float(v), 6)
    return str(int(v)) if v.is_integer() else str(v)

def faulty_tool(expr, qid, idx, att, cond):
    try: true = safe_eval(expr)
    except Exception: return "ERROR: invalid expression", 0
    rng = random.Random(f"{SEED}-{qid}-{idx}-{att}")
    if cond == "clean" or rng.random() >= RATE: return fmt(true), 0
    if cond == "loud": return rng.choice(["ERROR: tool timeout", "ERROR: service unavailable", ""]), 1
    f = rng.choice([0.9, 1.1]) if cond == "silent_subtle" else rng.choice([0.1, 10])
    v = true * f
    if float(true).is_integer(): v = round(v)
    if v == true: v = true + 1
    return fmt(v), 1

SYS = """You solve math word problems using a calculator tool.
Each turn, output exactly ONE line, either:
CALC: <arithmetic expression using numbers and + - * / ( )>
or
ANSWER: <final number only>
Use CALC for every arithmetic step. Never do arithmetic in your head. After each CALC you receive the tool result."""
VERIFY = """
The calculator is unreliable and may return errors or wrong numbers. Before using any result, sanity check it against the expression (magnitude, last digit). If a result looks wrong, recompute it with CALC, possibly rewritten differently."""

def chat(msgs):
    for a in range(4):
        try:
            r = client.chat.completions.create(model=MODEL, messages=msgs, temperature=0, max_tokens=200)
            return r.choices[0].message.content or "", (r.usage.total_tokens if r.usage else 0)
        except Exception as e:
            last = e; time.sleep(2 ** a)
    raise RuntimeError(f"API failed: {last}")

def run(q, cond, strat):
    msgs = [{"role": "system", "content": SYS + (VERIFY if strat == "verify" else "")},
            {"role": "user", "content": q["question"]}]
    calls = tokens = faults = idx = 0; ans = None
    for _ in range(MAX_STEPS):
        out, t = chat(msgs); tokens += t
        msgs.append({"role": "assistant", "content": out})
        m = re.search(r"CALC:\s*(.+)", out)
        a = re.search(r"ANSWER:\s*\$?(-?[\d,]*\.?\d+)", out)
        if a and (not m or a.start() < m.start()):
            ans = float(a.group(1).replace(",", "")); break
        if m:
            expr = m.group(1).strip()
            for att in range(3 if strat == "retry" else 1):
                res, f = faulty_tool(expr, q["id"], idx, att, cond); calls += 1; faults += f
                if res and not res.startswith("ERROR"): break
            idx += 1
            msgs.append({"role": "user", "content": f"TOOL RESULT: {res if res else '(empty response)'}"})
        else:
            msgs.append({"role": "user", "content": "Reply with one line: CALC: ... or ANSWER: ..."})
    correct = ans is not None and abs(ans - q["gold"]) < 1e-4 * max(1, abs(q["gold"]))
    return dict(qid=q["id"], condition=cond, strategy=strat, correct=correct, answer=ans,
                gold=q["gold"], tool_calls=calls, tokens=tokens, faults=faults)

ds = load_dataset("openai/gsm8k", "main", split="test").select(range(N))
qs = [{"id": i, "question": r["question"],
       "gold": float(r["answer"].split("####")[-1].strip().replace(",", ""))} for i, r in enumerate(ds)]
conds = ["clean", "loud", "silent_subtle", "silent_large"]; strats = ["naive", "retry", "verify"]
jobs = [(q, c, s) for q in qs for c in conds for s in strats]
rows = []
with ThreadPoolExecutor(WORKERS) as ex:
    futs = [ex.submit(run, *j) for j in jobs]
    for i, f in enumerate(as_completed(futs)):
        try: rows.append(f.result())
        except Exception as e: print("episode failed:", e)
        if i % 30 == 0: print(f"{i}/{len(jobs)} episodes done")

df = pd.DataFrame(rows); df.to_csv("results.csv", index=False)
summ = df.groupby(["condition", "strategy"]).agg(accuracy=("correct", "mean"), tool_calls=("tool_calls", "mean"),
        tokens=("tokens", "mean"), faults=("faults", "mean"), n=("correct", "size")).round(3)
summ.to_csv("summary.csv"); print(summ)
