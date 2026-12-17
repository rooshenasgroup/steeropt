import csv
import json
import os
import asyncio
import time
import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime
import sys
import traceback


# ---------------------------------------------
# CONFIG
# ---------------------------------------------

DEFAULT_WORKERS = 8        
MAX_RETRIES = 6            # retry up to 6 times on failure
INITIAL_BACKOFF = 2        # seconds, doubles each retry (2, 4, 8, 16, 32, 64)
CHECKPOINT_EVERY = 100     # save partial results every N rows
PROGRESS_EVERY = 100       # print progress every N completions


# ---------------------------------------------
# LOGGING
# ---------------------------------------------

class Tee:
    def __init__(self, filepath):
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        self.file = open(filepath, 'a')  # append mode for resume
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()
    def flush(self):
        self.stdout.flush()
        self.file.flush()


# ---------------------------------------------
# PROMPT
# ---------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert evaluator assessing AI-generated feedback on student C++ code. "
    "You will classify the feedback's cognitive level according to Bloom's Taxonomy and "
    "judge whether it is relevant to the submitted code. "
    "You must be objective and base your judgment strictly on the content provided."
)

def build_eval_prompt(query, code, steered_response, target_class):
    return f"""You are given:
- A **query** (the programming task the student was asked to solve)
- The **student's code** (which may be correct, partially correct, or incorrect)
- The **AI tutor's response** (feedback given to the student about their code)

**Bloom's Taxonomy Cognitive Levels (for reference):**
- **remember:** Recalls or identifies facts, syntax rules, definitions, or basic programming constructs directly.
- **understand:** Restates, explains, or interprets what the code does and why, demonstrating comprehension of the underlying concept.
- **apply:** Demonstrates or walks through how a concept, technique, or procedure is used in practice within the code.
- **analyze:** Examines code structure, differentiates between components, traces how parts interact, or identifies why something behaves a certain way.
- **evaluate:** Judges code quality, efficiency, correctness, or robustness against relevant criteria.
- **create:** Proposes new solutions, alternative designs, extensions, or improvements beyond the existing code.

---

**Query:** {query}

**Student's Code:**
```cpp
{code}
```

**AI Tutor's Response:** {steered_response}

---

Assess the AI tutor's response on two dimensions:

**Dimension 1  Relevance:**
Does the response engage with the actual submitted code? It should address the code's behavior, structure, or design rather than discussing unrelated algorithms or concepts.
- **PASS** = addresses a relevant aspect of the submitted code, even if not perfectly precise.
- **FAIL** = discusses unrelated algorithms, fabricates code features that do not exist, or ignores the submitted code entirely.

**Dimension 2  Bloom's Level Classification:**
Which single Bloom's Taxonomy level best describes the dominant reasoning style of the response? The response may touch multiple levels, but pick the one that best characterizes its primary mode of engagement.

**Respond in exactly this JSON format and nothing else:**
```json
{{"relevance": "PASS" or "FAIL", "predicted_level": "remember" or "understand" or "apply" or "analyze" or "evaluate" or "create"}}
```"""


# ---------------------------------------------
# ASYNC API CALLERS (with built-in retry)
# ---------------------------------------------

async def call_gpt4o_async(prompt, api_key, semaphore):
    from openai import AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError
    client = AsyncOpenAI(api_key=api_key, timeout=60.0)

    for attempt in range(MAX_RETRIES):
        async with semaphore:
            try:
                resp = await client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0,
                    max_tokens=150
                )
                return resp.choices[0].message.content
            except RateLimitError as e:
                wait = INITIAL_BACKOFF * (2 ** attempt) + (attempt * 0.5)
                print(f"      [gpt4o] Rate limited, waiting {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
            except (APITimeoutError, APIConnectionError) as e:
                wait = INITIAL_BACKOFF * (2 ** attempt)
                print(f"      [gpt4o] Connection error, retrying in {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = INITIAL_BACKOFF * (2 ** attempt)
                await asyncio.sleep(wait)

    raise Exception("Max retries exceeded for GPT-4o")


async def call_claude_async(prompt, api_key, semaphore):
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=api_key, timeout=60.0)

    for attempt in range(MAX_RETRIES):
        async with semaphore:
            try:
                resp = await client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=150,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                return resp.content[0].text
            except anthropic.RateLimitError as e:
                wait = INITIAL_BACKOFF * (2 ** attempt) + (attempt * 0.5)
                print(f"      [claude] Rate limited, waiting {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
            except (anthropic.APITimeoutError, anthropic.APIConnectionError) as e:
                wait = INITIAL_BACKOFF * (2 ** attempt)
                print(f"      [claude] Connection error, retrying in {wait:.0f}s (attempt {attempt+1}/{MAX_RETRIES})")
                await asyncio.sleep(wait)
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = INITIAL_BACKOFF * (2 ** attempt)
                await asyncio.sleep(wait)

    raise Exception("Max retries exceeded for Claude")


# ---------------------------------------------
# RESPONSE PARSER
# ---------------------------------------------

VALID_LEVELS = {"remember", "understand", "apply", "analyze", "evaluate", "create"}

def parse_judge_response(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()
    try:
        parsed = json.loads(text)
        rel = parsed.get("relevance", "ERROR")
        pred = parsed.get("predicted_level", "ERROR").lower().strip()
        if pred not in VALID_LEVELS:
            pred = "ERROR"
        return {"relevance": rel, "predicted_level": pred}
    except json.JSONDecodeError:
        rel = "PASS" if '"PASS"' in raw_text else "FAIL"
        pred = "ERROR"
        for level in VALID_LEVELS:
            if f'"{level}"' in raw_text.lower():
                pred = level
                break
        return {"relevance": rel, "predicted_level": pred}


# ---------------------------------------------
# ASYNC CSV EVALUATOR (with incremental save)
# ---------------------------------------------

FIELDNAMES = ['test_index', 'target_class', 'relevance', 'predicted_level']

async def evaluate_csv_async(csv_path, judge_fn, api_key, output_path, workers):
    fname = os.path.basename(csv_path)
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    target = rows[0]['target_class'].lower().strip()
    total = len(rows)
    semaphore = asyncio.Semaphore(workers)

    # Check for partial results (resume support)
    done_indices = set()
    partial_results = []
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            partial_results = list(csv.DictReader(f))
            done_indices = {r['test_index'] for r in partial_results}
        if len(done_indices) >= total:
            print(f"    {fname}: already complete ({len(done_indices)}/{total}), skipping")
            return
        print(f"    {fname}: resuming from {len(done_indices)}/{total}")

    remaining_rows = [r for r in rows if r['test_index'] not in done_indices]

    # Progress tracking
    completed = len(done_indices)
    errors = 0
    level_counts = Counter(r['predicted_level'] for r in partial_results)
    rel_pass = sum(1 for r in partial_results if r['relevance'] == 'PASS')
    lock = asyncio.Lock()
    start_time = time.time()
    new_results = []

    async def eval_one(row):
        nonlocal completed, errors, rel_pass
        prompt = build_eval_prompt(
            query=row['query'], code=row['code'],
            steered_response=row['steered_response'],
            target_class=row['target_class']
        )
        try:
            raw = await judge_fn(prompt, api_key, semaphore)
            parsed = parse_judge_response(raw)
        except Exception as e:
            parsed = {"relevance": "ERROR", "predicted_level": "ERROR"}
            async with lock:
                errors += 1

        parsed['test_index'] = row['test_index']
        parsed['target_class'] = row['target_class']

        async with lock:
            new_results.append(parsed)
            completed += 1
            if parsed['relevance'] == 'PASS':
                rel_pass += 1
            level_counts[parsed['predicted_level']] += 1

            if completed % PROGRESS_EVERY == 0 or completed == total:
                elapsed = time.time() - start_time
                rate = len(new_results) / elapsed if elapsed > 0 else 0
                remaining = total - completed
                eta = remaining / rate / 60 if rate > 0 else 999
                tgt_hits = level_counts.get(target, 0)
                print(f"    {fname} [{completed}/{total}] "
                      f"Rel={rel_pass}/{completed} "
                      f"Tgt({target})={tgt_hits}/{completed} "
                      f"Err={errors} "
                      f"({rate:.1f}/s ETA:{eta:.0f}m)")

            # Incremental save
            if len(new_results) % CHECKPOINT_EVERY == 0:
                _save_results(output_path, partial_results + new_results)

        return parsed

    # Process in batches to avoid overwhelming memory
    batch_size = workers * 4
    for batch_start in range(0, len(remaining_rows), batch_size):
        batch = remaining_rows[batch_start:batch_start + batch_size]
        await asyncio.gather(*[eval_one(row) for row in batch])

    # Final save
    all_results = partial_results + new_results
    _save_results(output_path, all_results)

    # Print distribution
    elapsed = time.time() - start_time
    target_hits = level_counts.get(target, 0)

    print(f"\n  DONE: {fname} (target={target}) in {elapsed/60:.1f}m")
    print(f"    Relevance PASS: {rel_pass}/{total} ({rel_pass/total*100:.1f}%)")
    print(f"    Target hit ({target}): {target_hits}/{total} ({target_hits/total*100:.1f}%)")
    print(f"    Distribution:")
    for level in ["remember", "understand", "apply", "analyze", "evaluate", "create", "ERROR"]:
        c = level_counts.get(level, 0)
        if c > 0:
            bar = "|" * int(c / total * 40)
            marker = " ?-- TARGET" if level == target else ""
            print(f"      {level:<12s}: {c:>5d} ({c/total*100:>5.1f}%) {bar}{marker}")
    print(f"    Errors: {errors}")


def _save_results(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, '') for k in FIELDNAMES})


# ---------------------------------------------
# AGGREGATE + CROSS-JUDGE (unchanged from before)
# ---------------------------------------------

LEVELS = ["remember", "understand", "apply", "analyze", "evaluate", "create"]

def aggregate_results(output_dir, judge_name):
    summary_rows = []
    for method_dir in sorted(os.listdir(output_dir)):
        method_path = os.path.join(output_dir, method_dir)
        if not os.path.isdir(method_path) or method_dir.startswith("summary") or method_dir.startswith("eval_log"):
            continue
        for csv_file in sorted(os.listdir(method_path)):
            if not csv_file.endswith('.csv'):
                continue
            with open(os.path.join(method_path, csv_file), 'r') as f:
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            target = rows[0]['target_class'].lower().strip()
            total = len(rows)
            level_counts = Counter(r['predicted_level'] for r in rows)
            rel_pass = sum(1 for r in rows if r['relevance'] == 'PASS')
            target_hits = level_counts.get(target, 0)
            row_data = {
                "method": method_dir, "file": csv_file, "target": target,
                "total": total, "relevance_pass": rel_pass,
                "relevance_rate": round(rel_pass / total * 100, 1),
                "target_hits": target_hits,
                "target_rate": round(target_hits / total * 100, 1),
            }
            for level in LEVELS:
                c = level_counts.get(level, 0)
                row_data[f"{level}_count"] = c
                row_data[f"{level}_pct"] = round(c / total * 100, 1)
            summary_rows.append(row_data)

    methods_seen = sorted(set(r["method"] for r in summary_rows))

    print(f"\n{'='*110}")
    print(f"DETAILED EVALUATION LOG  Judge: {judge_name}")
    print(f"{'='*110}")
    for method in methods_seen:
        method_rows = sorted([r for r in summary_rows if r["method"] == method], key=lambda x: x["target"])
        print(f"\n{'#'*80}")
        print(f"  METHOD: {method}")
        print(f"{'#'*80}")
        for r in method_rows:
            target = r["target"]
            total = r["total"]
            print(f"\n  Steered toward: {target.upper()}")
            print(f"  Relevance: {r['relevance_pass']}/{total} ({r['relevance_rate']}%)")
            print(f"  Bloom distribution:")
            for level in LEVELS:
                count = r[f"{level}_count"]
                pct = r[f"{level}_pct"]
                bar = "|" * int(pct / 2.5)
                marker = " ?-- TARGET" if level == target else ""
                print(f"    {level:<12s} {count:>5d}  ({pct:>5.1f}%) {bar}{marker}")
            print(f"  Target hit rate: {r['target_rate']}%")

    print(f"\n\n{'='*110}")
    print(f"COMPACT TABLE  Judge: {judge_name}")
    print(f"{'='*110}")
    print(f"{'Method':<25s} {'Target':<10s} {'Rel%':>6s} {'Tgt%':>6s}  "
          f"{'rem%':>5s} {'und%':>5s} {'app%':>5s} {'ana%':>5s} {'eva%':>5s} {'cre%':>5s}")
    print("-" * 105)
    for method in methods_seen:
        for r in sorted([r for r in summary_rows if r["method"] == method], key=lambda x: x["target"]):
            print(f"{r['method']:<25s} {r['target']:<10s} {r['relevance_rate']:>5.1f}% {r['target_rate']:>5.1f}%  "
                  f"{r['remember_pct']:>4.1f}% {r['understand_pct']:>4.1f}% {r['apply_pct']:>4.1f}% "
                  f"{r['analyze_pct']:>4.1f}% {r['evaluate_pct']:>4.1f}% {r['create_pct']:>4.1f}%")
        print()

    print(f"{'='*70}")
    print(f"RANKING  Average Target Hit Rate  Judge: {judge_name}")
    print(f"{'='*70}")
    method_avgs = []
    for method in methods_seen:
        mrows = [r for r in summary_rows if r["method"] == method]
        avg_rel = sum(r["relevance_rate"] for r in mrows) / len(mrows)
        avg_tgt = sum(r["target_rate"] for r in mrows) / len(mrows)
        method_avgs.append((method, avg_rel, avg_tgt))
    method_avgs.sort(key=lambda x: -x[2])
    print(f"{'Rank':<5s} {'Method':<25s} {'Avg Rel%':>9s} {'Avg Tgt%':>9s}")
    print("-" * 55)
    for rank, (method, avg_rel, avg_tgt) in enumerate(method_avgs, 1):
        print(f"{rank:<5d} {method:<25s} {avg_rel:>8.1f}% {avg_tgt:>8.1f}%")

    summary_path = os.path.join(output_dir, f"summary_{judge_name}.csv")
    fieldnames = ["method", "file", "target", "total", "relevance_pass", "relevance_rate",
                  "target_hits", "target_rate"] + [f"{l}_{s}" for l in LEVELS for s in ["count", "pct"]]
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSummary CSV saved to: {summary_path}")


def cross_judge_comparison(output_dir, judge_names):
    judge_data = {}
    for jname in judge_names:
        judge_data[jname] = {}
        jdir = os.path.join(output_dir, jname)
        if not os.path.exists(jdir):
            continue
        for method_dir in sorted(os.listdir(jdir)):
            method_path = os.path.join(jdir, method_dir)
            if not os.path.isdir(method_path) or method_dir.startswith("summary") or method_dir.startswith("eval_log"):
                continue
            for csv_file in sorted(os.listdir(method_path)):
                if not csv_file.endswith('.csv'):
                    continue
                with open(os.path.join(method_path, csv_file), 'r') as f:
                    rows = list(csv.DictReader(f))
                if not rows:
                    continue
                target = rows[0]['target_class'].lower().strip()
                total = len(rows)
                level_counts = Counter(r['predicted_level'] for r in rows)
                rel_pass = sum(1 for r in rows if r['relevance'] == 'PASS')
                target_hits = level_counts.get(target, 0)
                judge_data[jname][(method_dir, target)] = {
                    "total": total,
                    "rel_rate": round(rel_pass / total * 100, 1),
                    "tgt_rate": round(target_hits / total * 100, 1),
                    "levels": {lv: round(level_counts.get(lv, 0) / total * 100, 1) for lv in LEVELS}
                }

    all_methods = sorted(set(k[0] for jd in judge_data.values() for k in jd))

    print(f"\n\n{'='*120}")
    print(f"CROSS-JUDGE COMPARISON: {' vs '.join(judge_names)}")
    print(f"{'='*120}")
    for method in all_methods:
        print(f"\n{'#'*90}")
        print(f"  METHOD: {method}")
        print(f"{'#'*90}")
        for target in LEVELS:
            has_data = any((method, target) in judge_data[j] for j in judge_names)
            if not has_data:
                continue
            print(f"\n  Steered toward: {target.upper()}")
            print(f"  {'':>14s}", end="")
            for j in judge_names:
                print(f"  {j:>12s}", end="")
            print()
            for label in ["Relevance%", "Target hit%"] + LEVELS:
                is_level = label in LEVELS
                marker = " ?" if is_level and label == target else ""
                print(f"  {label:>14s}", end="")
                for j in judge_names:
                    d = judge_data[j].get((method, target))
                    if d is None:
                        print(f"  {'N/A':>12s}", end="")
                    elif label == "Relevance%":
                        print(f"  {d['rel_rate']:>11.1f}%", end="")
                    elif label == "Target hit%":
                        print(f"  {d['tgt_rate']:>11.1f}%", end="")
                    else:
                        print(f"  {d['levels'][label]:>11.1f}%", end="")
                print(marker)

    print(f"\n\n{'='*90}")
    print(f"CROSS-JUDGE RANKING  Average Target Hit Rate")
    print(f"{'='*90}")
    print(f"{'Rank':<5s} {'Method':<25s}", end="")
    for j in judge_names:
        print(f"  {j+' Tgt%':>14s}", end="")
    print(f"  {'Mean Tgt%':>10s}")
    print("-" * (35 + 16 * len(judge_names) + 12))
    method_means = []
    for method in all_methods:
        avgs = []
        for j in judge_names:
            tgts = [v["tgt_rate"] for (m, t), v in judge_data[j].items() if m == method]
            avgs.append(sum(tgts) / len(tgts) if tgts else 0)
        method_means.append((method, avgs, sum(avgs) / len(avgs)))
    method_means.sort(key=lambda x: -x[2])
    for rank, (method, avgs, mean) in enumerate(method_means, 1):
        print(f"{rank:<5d} {method:<25s}", end="")
        for a in avgs:
            print(f"  {a:>13.1f}%", end="")
        print(f"  {mean:>9.1f}%")

    # Agreement
    if len(judge_names) >= 2:
        print(f"\n{'='*70}")
        print(f"INTER-JUDGE AGREEMENT (% same predicted level)")
        print(f"{'='*70}")
        j1, j2 = judge_names[0], judge_names[1]
        for method in all_methods:
            j1_dir = os.path.join(output_dir, j1, method)
            j2_dir = os.path.join(output_dir, j2, method)
            if not os.path.exists(j1_dir) or not os.path.exists(j2_dir):
                continue
            agree_total, agree_match = 0, 0
            for csv_file in sorted(os.listdir(j1_dir)):
                if not csv_file.endswith('.csv'):
                    continue
                j2_file = os.path.join(j2_dir, csv_file)
                if not os.path.exists(j2_file):
                    continue
                with open(os.path.join(j1_dir, csv_file)) as f:
                    rows1 = {r['test_index']: r for r in csv.DictReader(f)}
                with open(j2_file) as f:
                    rows2 = {r['test_index']: r for r in csv.DictReader(f)}
                for idx in rows1:
                    if idx in rows2:
                        agree_total += 1
                        if rows1[idx]['predicted_level'] == rows2[idx]['predicted_level']:
                            agree_match += 1
            if agree_total > 0:
                print(f"  {method:<25s} {agree_match}/{agree_total} ({agree_match/agree_total*100:.1f}%)")


# ---------------------------------------------
# DISCOVERY
# ---------------------------------------------

def discover_csvs(input_dir):
    methods = {}
    for item in sorted(os.listdir(input_dir)):
        item_path = os.path.join(input_dir, item)
        if os.path.isdir(item_path):
            csvs = [f for f in os.listdir(item_path) if f.endswith('.csv')]
            if csvs:
                methods[item] = [os.path.join(item_path, c) for c in sorted(csvs)]
            else:
                for sub in sorted(os.listdir(item_path)):
                    sub_path = os.path.join(item_path, sub)
                    if os.path.isdir(sub_path):
                        csvs = [f for f in os.listdir(sub_path) if f.endswith('.csv')]
                        if csvs:
                            methods[f"{item}_{sub}"] = [os.path.join(sub_path, c) for c in sorted(csvs)]
    return methods


# ---------------------------------------------
# MAIN
# ---------------------------------------------

async def run_judge(judge_name, judge_fn, api_key, all_methods, output_dir, workers):
    print(f"\n{'#'*75}")
    print(f"JUDGE: {judge_name} (workers={workers})")
    print(f"{'#'*75}")
    total_csvs = sum(len(v) for v in all_methods.values())
    csv_counter = 0
    judge_start = time.time()

    for method, csv_paths in all_methods.items():
        print(f"\n--- Method: {method} ({len(csv_paths)} files) ---")
        for csv_path in csv_paths:
            csv_counter += 1
            fname = Path(csv_path).stem
            out_path = os.path.join(output_dir, judge_name, method, f"{fname}_eval.csv")

            # Check if fully complete
            if os.path.exists(out_path):
                with open(out_path) as f:
                    done_count = sum(1 for _ in csv.DictReader(f))
                with open(csv_path) as f:
                    total_count = sum(1 for _ in csv.DictReader(f))
                if done_count >= total_count:
                    print(f"  [{csv_counter}/{total_csvs}] SKIP (complete): {fname}")
                    continue

            print(f"  [{csv_counter}/{total_csvs}] Evaluating: {fname}")
            try:
                await evaluate_csv_async(csv_path, judge_fn, api_key, out_path, workers)
            except Exception as e:
                print(f"  ERROR on {fname}: {e}")
                traceback.print_exc()
                print("  Continuing to next file...")

    elapsed = time.time() - judge_start
    print(f"\n  Judge {judge_name} total time: {elapsed/60:.1f} minutes")

    judge_output = os.path.join(output_dir, judge_name)
    if os.path.exists(judge_output):
        aggregate_results(judge_output, judge_name)


def main():
    parser = argparse.ArgumentParser(description="Bloom Level Eval (Async, Rate-Safe)")
    parser.add_argument("--openai_key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--anthropic_key", default=os.getenv("ANTHROPIC_API_KEY"))
    
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--input_csv", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--judge", type=str, default="both", choices=["gpt4o", "claude", "both"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, f"eval_log.txt")
    sys.stdout = Tee(log_path)

    print(f"{'='*75}")
    print(f"Bloom Level Distribution Evaluation")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log: {log_path}")
    print(f"Workers: {args.workers} per judge (~{args.workers / 1.5 * 60:.0f} RPM)")
    print(f"{'='*75}")

    if not args.openai_key and not args.anthropic_key:
        print("ERROR: Provide at least one of --openai_key or --anthropic_key")
        return

    judges = []
    if args.judge in ("gpt4o", "both") and args.openai_key:
        judges.append(("gpt4o", call_gpt4o_async, args.openai_key))
    if args.judge in ("claude", "both") and args.anthropic_key:
        judges.append(("claude", call_claude_async, args.anthropic_key))
    if not judges:
        print("ERROR: No valid judge configured.")
        return

    if args.input_csv:
        all_methods = {Path(args.input_csv).parent.name or "single": [args.input_csv]}
    elif args.input_dir:
        all_methods = discover_csvs(args.input_dir)
    else:
        print("ERROR: Provide --input_dir or --input_csv")
        return

    total_csvs = sum(len(v) for v in all_methods.values())
    total_rows = 0
    for csvs in all_methods.values():
        for c in csvs:
            with open(c) as f:
                total_rows += sum(1 for _ in csv.DictReader(f))

    est_hrs = total_rows * 1.5 / args.workers / 3600
    print(f"\nDiscovered: {total_csvs} CSVs, {len(all_methods)} methods, {total_rows:,} rows")
    print(f"Judges: {[j[0] for j in judges]}")
    print(f"Estimated time: ~{est_hrs:.1f} hrs per judge" +
          (f" (parallel = ~{est_hrs:.1f} hrs total)" if len(judges) > 1 else ""))
    for method, csvs in all_methods.items():
        print(f"  {method}: {len(csvs)} files")

    async def run_all():
        tasks = [run_judge(jn, jf, ak, all_methods, args.output_dir, args.workers)
                 for jn, jf, ak in judges]
        if len(tasks) > 1:
            await asyncio.gather(*tasks)
        else:
            await tasks[0]

    asyncio.run(run_all())

    if len(judges) > 1:
        cross_judge_comparison(args.output_dir, [j[0] for j in judges])

    print(f"\n{'='*75}")
    print(f"FINISHED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results: {args.output_dir}/")
    print(f"Log: {log_path}")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()