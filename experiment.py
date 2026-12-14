#!/usr/bin/env python3
"""
When Tools Lie: fault injection experiment for tool using LLM agents.

An agent solves GSM8K problems with a calculator tool. A seeded wrapper injects
loud failures (errors, timeouts, empty output) or silent failures (plausible wrong
values at two plausibility levels) into calculator calls. Five recovery strategies
are compared: naive, retry, verify (strict self verification prompt), verify_lite
(conditional self verification prompt), and crosscheck (independent backup
calculator with its own fault schedule).

Every episode is appended to results/<model>.jsonl as soon as it finishes, so a
crashed or interrupted run can be resumed by running the same command again.
"""
import argparse
import ast
import json
import math
import operator
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

FAILURES = ["clean", "loud", "silent_subtle", "silent_large"]
STRATEGIES = ["naive", "retry", "verify", "verify_lite", "crosscheck"]

# ---------------------------------------------------------------- calculator

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def normalize(expr: str) -> str:
    e = expr.strip().strip("`").strip()
    e = e.split("=")[0]
    e = e.replace(",", "").replace("$", "").replace("×", "*").replace("÷", "/").replace("^", "**")
    e = re.sub(r"(?<=[\d\)])\s*[xX]\s*(?=[\d\(])", "*", e)
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e)
    return e.strip().rstrip(".").strip()


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 50:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    v = ev(ast.parse(normalize(expr), mode="eval"))
    if not math.isfinite(v):
        raise ValueError("non finite result")
    return float(v)


def fmt(v: float) -> str:
    v = round(float(v), 6)
    return str(int(v)) if v.is_integer() else str(v)


def close(a, b) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))


LOUD_OUTPUTS = ["ERROR: calculator timed out", "ERROR: 503 service unavailable", ""]


class FaultyCalculator:
    """Calculator whose faults are a deterministic function of
    (seed, salt, question, call index, attempt). The salt separates the primary
    calculator ("A") from the independent backup calculator ("B")."""

    def __init__(self, failure, rate, seed, salt):
        self.failure, self.rate, self.seed, self.salt = failure, rate, seed, salt

    def call(self, expr, qid, idx, attempt):
        try:
            true = safe_eval(expr)
        except Exception:
            return dict(output="ERROR: invalid expression (use only numbers, + - * / and parentheses)",
                        kind="invalid", true=None, value=None, fault=False)
        rng = random.Random(f"{self.seed}|{self.salt}|{qid}|{idx}|{attempt}")
        if self.failure == "clean" or rng.random() >= self.rate:
            return dict(output=fmt(true), kind="ok", true=true, value=true, fault=False)
        if self.failure == "loud":
            return dict(output=rng.choice(LOUD_OUTPUTS), kind="loud", true=true, value=None, fault=True)
        factor = rng.choice([0.9, 1.1] if self.failure == "silent_subtle" else [0.1, 10.0])
        v = true * factor
        v = float(round(v)) if float(true).is_integer() else round(v, 2)
        if v == true:
            v = true + 1
        return dict(output=fmt(v), kind="silent", true=true, value=v, fault=True)


# ---------------------------------------------------------------- prompts

SYS_BASE = """You are solving a grade school math word problem with the help of a calculator tool.
Reason step by step in plain text. Whenever you need to do any arithmetic, do not compute it yourself. Instead write a line of the form
CALC: <arithmetic expression>
and stop writing. The expression may only use numbers, + - * / and parentheses. You will then receive the calculator output as
RESULT: <output>
Use at most one CALC per message. When you know the final answer, write a final line
ANSWER: <number>
containing only the number, with no units."""

SYS_VERIFY = """

The calculator is unreliable and may return errors or wrong numbers. Before using any result, sanity check it against the expression (magnitude, last digit). If a result looks wrong, recompute it with CALC, possibly rewritten differently."""

SYS_VERIFY_LITE = """

Note: the calculator is occasionally unreliable. If a result is an error, or is clearly inconsistent with its expression (for example the magnitude is obviously wrong), recompute it with CALC. If a result looks plausible, accept it and continue. Do not recompute results that look correct."""

SYS_CROSS = """

Note: every CALC is evaluated by two independent calculators. If they disagree you will see both values. Decide which one is correct, recomputing with CALC if needed."""

PROMPTS = {"naive": SYS_BASE, "retry": SYS_BASE, "verify": SYS_BASE + SYS_VERIFY,
           "verify_lite": SYS_BASE + SYS_VERIFY_LITE, "crosscheck": SYS_BASE + SYS_CROSS}

NUDGE = "Continue. Use CALC: <expression> for arithmetic, or give the final ANSWER: <number>."

CALC_RE = re.compile(r"CALC:\s*(.+)")
ANS_RE = re.compile(r"ANSWER:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)")


# ---------------------------------------------------------------- tool layer per strategy

def tool_step(strategy, primary, backup, expr, qid, idx):
    """Runs one CALC through the strategy's tool layer.
    Returns (message_for_agent, record)."""
    invocations = []
    if strategy == "retry":
        for att in range(3):  # first attempt plus up to 2 retries on loud or empty output
            r = primary.call(expr, qid, idx, att)
            invocations.append(r)
            if r["kind"] != "loud":
                break
        r = invocations[-1]
        shown_values = [r["value"]] if r["value"] is not None else []
        msg = r["output"] if r["output"] else "(empty response)"
    elif strategy == "crosscheck":
        a = primary.call(expr, qid, idx, 0)
        b = backup.call(expr, qid, idx, 0)
        invocations = [a, b]
        if a["kind"] == "invalid":
            msg, shown_values = a["output"], []
        elif a["value"] is not None and b["value"] is not None:
            if close(a["value"], b["value"]):
                msg, shown_values = f"{fmt(a['value'])} (both calculators agree)", [a["value"]]
            else:
                msg = (f"CONFLICT: primary calculator returned {fmt(a['value'])}, "
                       f"backup calculator returned {fmt(b['value'])}")
                shown_values = [a["value"], b["value"]]
        elif a["value"] is not None:
            msg, shown_values = f"{fmt(a['value'])} (backup calculator failed)", [a["value"]]
        elif b["value"] is not None:
            msg, shown_values = f"{fmt(b['value'])} (primary calculator failed; value from backup)", [b["value"]]
        else:
            msg, shown_values = (a["output"] or "(empty response)"), []
    else:
        r = primary.call(expr, qid, idx, 0)
        invocations = [r]
        shown_values = [r["value"]] if r["value"] is not None else []
        msg = r["output"] if r["output"] else "(empty response)"

    true = invocations[0]["true"]
    if true is None:
        delivered = "invalid"
    elif not shown_values:
        delivered = "error"
    elif len(shown_values) == 2:
        delivered = "conflict"
    elif close(shown_values[0], true):
        delivered = "ok"
    else:
        delivered = "wrong"
    rec = dict(expr=expr, true=true, shown=shown_values, delivered=delivered,
               invocations=len(invocations), faults=sum(r["fault"] for r in invocations))
    return msg, rec


# ---------------------------------------------------------------- episode

def run_episode(chat, model, q, failure, rate, seed, strategy, max_steps=12, max_tokens=400):
    primary = FaultyCalculator(failure, rate, seed, "A")
    backup = FaultyCalculator(failure, rate, seed, "B")
    msgs = [{"role": "system", "content": PROMPTS[strategy]},
            {"role": "user", "content": f"Problem: {q['question']}"}]
    calls, answer, status = [], None, "step_limit"
    tok_in = tok_out = turns = nudges = 0
    for _ in range(max_steps):
        text, ti, to = chat(model, msgs, max_tokens)
        tok_in += ti
        tok_out += to
        turns += 1
        mc, ma = CALC_RE.search(text), ANS_RE.search(text)
        if ma and (not mc or ma.start() < mc.start()):
            msgs.append({"role": "assistant", "content": text})
            answer = float(ma.group(1).replace(",", ""))
            status = "answered"
            break
        if mc:
            msgs.append({"role": "assistant", "content": text[:mc.end()]})
            msg, rec = tool_step(strategy, primary, backup, mc.group(1).strip(), q["id"], len(calls))
            calls.append(rec)
            msgs.append({"role": "user", "content": f"RESULT: {msg}"})
        else:
            nudges += 1
            msgs.append({"role": "assistant", "content": text})
            msgs.append({"role": "user", "content": NUDGE})

    # Recheck heuristic: a call is "rechecked" when the agent's very next CALC
    # evaluates to the same true value (the agent recomputed the same quantity).
    for i, c in enumerate(calls):
        nxt = calls[i + 1] if i + 1 < len(calls) else None
        c["rechecked"] = bool(nxt and c["true"] is not None and close(nxt["true"], c["true"]))

    correct = answer is not None and (close(answer, q["gold"]) or round(answer, 2) == round(q["gold"], 2))
    n_wrong = sum(c["delivered"] == "wrong" for c in calls)
    n_conflict = sum(c["delivered"] == "conflict" for c in calls)
    n_error = sum(c["delivered"] == "error" for c in calls)
    n_ok = sum(c["delivered"] == "ok" for c in calls)
    wrong_noticed = sum(c["delivered"] == "wrong" and c["rechecked"] for c in calls)
    ok_rechecked = sum(c["delivered"] == "ok" and c["rechecked"] for c in calls)

    if correct:
        outcome = "correct"
    elif answer is None:
        outcome = "no_answer"
    elif n_wrong > wrong_noticed:
        outcome = "corruption_not_noticed"
    elif n_wrong or n_conflict:
        outcome = "corruption_noticed_still_wrong"
    elif n_error:
        outcome = "wrong_after_loud_error"
    else:
        outcome = "reasoning_error"

    row = dict(model=model, failure=failure, rate=rate, seed=seed, strategy=strategy,
               qid=q["id"], gold=q["gold"], answer=answer, correct=bool(correct), status=status,
               outcome=outcome, turns=turns, nudges=nudges, calc_steps=len(calls),
               tool_invocations=sum(c["invocations"] for c in calls),
               faults=sum(c["faults"] for c in calls), delivered_ok=n_ok, delivered_wrong=n_wrong,
               delivered_conflict=n_conflict, delivered_error=n_error,
               wrong_noticed=wrong_noticed, ok_rechecked=ok_rechecked,
               tokens_in=tok_in, tokens_out=tok_out, tokens=tok_in + tok_out)
    return row, {"key": None, "messages": msgs, "calls": calls}


# ---------------------------------------------------------------- model clients

class OpenRouterChat:
    def __init__(self):
        from openai import OpenAI
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            sys.exit("OPENROUTER_API_KEY is not set")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=90)

    def __call__(self, model, msgs, max_tokens):
        last = None
        for attempt in range(6):
            try:
                r = self.client.chat.completions.create(model=model, messages=msgs, temperature=0,
                                                        max_tokens=max_tokens, seed=0,
                                                        extra_body={"provider": {"sort": "price"}})
                text = (r.choices[0].message.content or "") if r.choices else ""
                u = r.usage
                return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
            except Exception as e:
                last = e
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError(f"API failed after retries: {last}")


class MockChat:
    """Offline stand in used only for testing the pipeline. It parses
    'Compute ((a op b) op c)' style problems and solves them with CALC steps."""

    def __call__(self, model, msgs, max_tokens):
        problem = msgs[1]["content"]
        steps = re.findall(r"\[(.+?)\]", problem)
        results = [m["content"][8:] for m in msgs if m["role"] == "user" and m["content"].startswith("RESULT: ")]
        if len(results) < len(steps):
            prev = results[-1].split(" ")[0] if results else ""
            expr = steps[len(results)].replace("PREV", prev or "0")
            return f"Next I compute this.\nCALC: {expr}", 50, 10
        last = results[-1].split(" ")[0] if results else "0"
        try:
            float(last)
        except ValueError:
            last = "0"
        return f"So the answer is {last}.\nANSWER: {last}", 50, 10


def mock_questions(n):
    rng = random.Random(7)
    qs = []
    for i in range(n):
        a, b, c = rng.randint(2, 90), rng.randint(2, 90), rng.randint(2, 9)
        qs.append({"id": i, "question": f"Compute [{a}+{b}] then [PREV*{c}]", "gold": float((a + b) * c)})
    return qs


def gsm8k_questions(n, sample_seed=1234):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=sample_seed).select(range(n))
    out = []
    for i, r in enumerate(ds):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        out.append({"id": i, "question": r["question"], "gold": gold})
    return out


# ---------------------------------------------------------------- runner

def slug(model):
    return re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_")


def episode_key(model, failure, rate, seed, strategy, qid):
    return f"{model}|{failure}|{rate}|{seed}|{strategy}|{qid}"


def build_jobs(qs, model, failures, rates, seeds, strategies):
    jobs = []
    for f in failures:
        cells = [(0.0, 0)] if f == "clean" else [(r, s) for r in rates for s in seeds]
        for rate, seed in cells:
            for st in strategies:
                for q in qs:
                    jobs.append((q, f, rate, seed, st))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="meta-llama/llama-3.1-8b-instruct")
    ap.add_argument("--n", type=int, default=100, help="number of GSM8K test problems")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fault schedule seeds")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.2, 0.4], help="fault rates")
    ap.add_argument("--failures", nargs="+", default=FAILURES, choices=FAILURES)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--mock", action="store_true", help="offline pipeline test, no API calls")
    ap.add_argument("--plan", action="store_true", help="print the job count and exit")
    ap.add_argument("--max-total-tokens", type=float, default=0,
                    help="hard budget: stop starting new episodes once this many tokens are used (0 = no cap)")
    args = ap.parse_args()

    qs = mock_questions(args.n) if args.mock else gsm8k_questions(args.n)
    jobs = build_jobs(qs, args.model, args.failures, args.rates, args.seeds, args.strategies)
    os.makedirs(args.outdir, exist_ok=True)
    tag = slug(args.model) + ("_mock" if args.mock else "")
    res_path = os.path.join(args.outdir, f"{tag}.jsonl")
    tr_path = os.path.join(args.outdir, f"{tag}_transcripts.jsonl")

    done = set()
    if os.path.exists(res_path):
        with open(res_path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add(episode_key(r["model"], r["failure"], r["rate"], r["seed"], r["strategy"], r["qid"]))
                except Exception:
                    pass
    todo = [j for j in jobs if episode_key(args.model, j[1], j[2], j[3], j[4], j[0]["id"]) not in done]
    print(f"{args.model}: {len(jobs)} episodes in grid, {len(done)} already done, {len(todo)} to run")
    if args.plan or not todo:
        return

    chat = MockChat() if args.mock else OpenRouterChat()
    lock = threading.Lock()
    t0, n_done, n_fail, tokens = time.time(), 0, 0, 0

    used = {"tokens": 0}

    def work(job):
        if args.max_total_tokens and used["tokens"] >= args.max_total_tokens:
            raise RuntimeError("budget cap reached, episode skipped")
        q, f, rate, seed, st = job
        row, tr = run_episode(chat, args.model, q, f, rate, seed, st, args.max_steps, args.max_tokens)
        with lock:
            used["tokens"] += row["tokens"]
        return row, tr

    with open(res_path, "a") as fres, open(tr_path, "a") as ftr, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, j): j for j in todo}
        for fut in as_completed(futs):
            try:
                row, tr = fut.result()
            except Exception as e:
                n_fail += 1
                print(f"episode failed: {e}", flush=True)
                continue
            tr["key"] = episode_key(row["model"], row["failure"], row["rate"], row["seed"], row["strategy"], row["qid"])
            with lock:
                fres.write(json.dumps(row) + "\n")
                fres.flush()
                ftr.write(json.dumps(tr) + "\n")
                n_done += 1
                tokens += row["tokens"]
                if n_done % 50 == 0 or n_done == len(todo):
                    rate_s = n_done / max(1e-9, time.time() - t0)
                    eta = (len(todo) - n_done) / max(1e-9, rate_s) / 60
                    print(f"{n_done}/{len(todo)} done | {tokens/1e6:.2f}M tokens | ETA {eta:.0f} min", flush=True)
    print(f"Finished. {n_done} episodes written to {res_path}, {n_fail} failed (rerun the same command to retry them).")


if __name__ == "__main__":
    main()
