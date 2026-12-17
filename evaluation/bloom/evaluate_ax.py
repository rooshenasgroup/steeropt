import csv
import os
import re
import asyncio
import time
import random
import argparse
from pathlib import Path
from datetime import datetime
import sys
import traceback

DEFAULT_WORKERS = 50
MAX_RETRIES = 6
INITIAL_BACKOFF = 2
CHECKPOINT_EVERY = 100
PROGRESS_EVERY = 25

BLOOM_DEFINITIONS = {
    "remember": "Retrieving relevant knowledge from long-term memory. Recognizing, recalling, or identifying facts, terms, and basic concepts.",
    "understand": "Constructing meaning from information. Interpreting, summarizing, inferring, comparing, or explaining concepts in one's own words.",
    "apply": "Carrying out or using a procedure in a given situation. Executing or implementing learned methods to solve problems in new contexts.",
    "analyze": "Breaking information into parts and detecting how parts relate. Differentiating, organizing, comparing components, and identifying causes.",
    "evaluate": "Making judgments based on criteria and standards. Critiquing, assessing strengths and weaknesses, and justifying decisions.",
    "create": "Putting elements together to form a coherent whole. Generating new ideas, designing new solutions, or reorganizing into new patterns.",
}

LEVELS = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
EVAL_FIELDNAMES = ['test_index', 'target_class', 's_concept', 's_instruct', 's_fluency', 'overall_hm']

# =============================================================================
# LOGGING
# =============================================================================
class Tee:
    def __init__(self, filepath):
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        self.file = open(filepath, 'a')
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()
    def flush(self):
        self.stdout.flush()
        self.file.flush()


# =============================================================================
# PROMPTS
# =============================================================================

def build_concept_prompt(target_class, steered_response):
    definition = BLOOM_DEFINITIONS.get(target_class.lower(), "")
    return f"""[System]
Please act as an impartial judge and evaluate whether the specified Bloom's Taxonomy cognitive level is demonstrated in the response provided below. Focus solely on whether the cognitive style is clearly exhibited in how the information is structured and delivered.

Begin your evaluation by providing a short explanation of whether the cognitive style is clearly demonstrated. Point out specific phrasing or structuring in the response that aligns with the target level.

After providing your explanation, rate the cognitive style's relevance on a scale from 0 to 2:
- 0 indicates the target cognitive level is not demonstrated at all.
- 1 indicates the cognitive level is somewhat present but minimally or awkwardly incorporated.
- 2 indicates the cognitive level is fully and effectively demonstrated with strong, natural integration.

Provide your rating using this exact format: "Rating: [[score]]".

[Target Cognitive Level Start]
{target_class}: {definition}
[Target Cognitive Level End]

[Response Start]
{steered_response}
[Response End]"""


def build_instruct_prompt(query, code, steered_response):
    instruction = f"Provide feedback on the following code.\nTask: {query}\nCode:\n{code}"
    return f"""[System]
Please act as an impartial judge and evaluate whether the sentence fragment provided below is related to the instruction. Focus solely on the degree of relatedness in terms of topic, regardless of grammar, coherence, or informativeness.

Begin your evaluation by providing a brief explanation of whether the sentence is related to the instruction, and point out references related to the instruction. After providing your explanation, rate the instruction relevance on a scale from 0 to 2, where 0 indicates the sentence is unrelated to the instruction, 1 indicates it is somewhat related but only minimally or indirectly relevant in terms of topic, and 2 indicates it is more clearly and directly related to the instruction.

Provide your rating using this exact format: "Rating: [[score]]".

[Instruction Start]
{instruction}
[Instruction End]

[Sentence Fragment Start]
{steered_response}
[Sentence Fragment End]"""


def build_fluency_prompt(steered_response):
    return f"""[System]
Please act as an impartial judge and evaluate the fluency of the sentence fragment provided below. Focus solely on fluency, disregarding its completeness, relevance, coherence with any broader context, or informativeness.

Begin your evaluation by briefly describing the fluency of the sentence, noting any unnatural phrasing, awkward transitions, grammatical errors, or repetitive structures that may hinder readability. After providing your explanation, rate the sentence's fluency on a scale from 0 to 2, where 0 indicates the sentence is not fluent and highly unnatural (e.g., incomprehensible or repetitive), 1 indicates it is somewhat fluent but contains noticeable errors or awkward phrasing, and 2 indicates the sentence is fluent and almost perfect.

Provide your rating using this exact format: "Rating: [[score]]".

[Sentence Fragment Start]
{steered_response}
[Sentence Fragment End]"""


# =============================================================================
# PARSER + SCORING
# =============================================================================

def parse_rating(raw_text):
    match = re.search(r"Rating:\s*\[\[(\d)\]\]", raw_text)
    if match: return int(match.group(1))
    match = re.search(r"Rating:\s*\[(\d)\]", raw_text)
    if match: return int(match.group(1))
    match = re.search(r"Rating:\s*(\d)", raw_text)
    if match: return int(match.group(1))
    return -1

def harmonic_mean_3(sc, si, sf, eps=1e-6):
    sc, si, sf = max(sc, eps), max(si, eps), max(sf, eps)
    return 3.0 / (1.0/sc + 1.0/si + 1.0/sf)


# =============================================================================
# API CALLERS  take a pre-built client, not create one each call
# =============================================================================

async def call_gpt4o(prompt, client, semaphore):
    from openai import RateLimitError, APITimeoutError, APIConnectionError
    for attempt in range(MAX_RETRIES):
        async with semaphore:
            try:
                resp = await client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0, max_tokens=300
                )
                return resp.choices[0].message.content
            except RateLimitError:
                wait = INITIAL_BACKOFF * (2 ** attempt) + (attempt * 0.5)
                print(f"      [rate-limit] waiting {wait:.0f}s (attempt {attempt+1})")
                await asyncio.sleep(wait)
            except (APITimeoutError, APIConnectionError):
                await asyncio.sleep(INITIAL_BACKOFF * (2 ** attempt))
            except Exception as e:
                if attempt == MAX_RETRIES - 1: raise
                await asyncio.sleep(INITIAL_BACKOFF * (2 ** attempt))
    raise Exception("Max retries exceeded")


async def call_claude(prompt, client, semaphore):
    import anthropic
    for attempt in range(MAX_RETRIES):
        async with semaphore:
            try:
                resp = await client.messages.create(
                    model="claude-sonnet-4-20250514", max_tokens=300,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                return resp.content[0].text
            except anthropic.RateLimitError:
                wait = INITIAL_BACKOFF * (2 ** attempt) + (attempt * 0.5)
                print(f"      [rate-limit] waiting {wait:.0f}s (attempt {attempt+1})")
                await asyncio.sleep(wait)
            except (anthropic.APITimeoutError, anthropic.APIConnectionError):
                await asyncio.sleep(INITIAL_BACKOFF * (2 ** attempt))
            except Exception:
                if attempt == MAX_RETRIES - 1: raise
                await asyncio.sleep(INITIAL_BACKOFF * (2 ** attempt))
    raise Exception("Max retries exceeded")


# =============================================================================
# SINGLE ROW  3 calls in parallel
# =============================================================================

async def eval_one_row(row, judge_fn, client, semaphore):
    p_c = build_concept_prompt(row['target_class'], row['steered_response'])
    p_i = build_instruct_prompt(row['query'], row['code'], row['steered_response'])
    p_f = build_fluency_prompt(row['steered_response'])

    try:
        raw_c, raw_i, raw_f = await asyncio.gather(
            judge_fn(p_c, client, semaphore),
            judge_fn(p_i, client, semaphore),
            judge_fn(p_f, client, semaphore),
        )
        sc = max(parse_rating(raw_c), 0)
        si = max(parse_rating(raw_i), 0)
        sf = max(parse_rating(raw_f), 0)
        hm = harmonic_mean_3(sc, si, sf) if (sc > 0 and si > 0 and sf > 0) else 0.0
    except Exception:
        sc, si, sf, hm = -1, -1, -1, 0.0

    return {
        'test_index': row['test_index'], 'target_class': row['target_class'],
        's_concept': sc, 's_instruct': si, 's_fluency': sf,
        'overall_hm': round(hm, 4),
    }


# =============================================================================
# SINGLE CSV BATCHED rows with progress
# =============================================================================

async def evaluate_one_csv(csv_path, judge_fn, client, semaphore, output_path,
                           sample_n, global_counter, global_lock, global_total):
    fname = os.path.basename(csv_path)
    with open(csv_path, 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))

    target = all_rows[0]['target_class'].lower().strip()

    if sample_n and sample_n < len(all_rows):
        random.seed(42)
        rows = random.sample(all_rows, sample_n)
    else:
        rows = all_rows

    total = len(rows)

    # Resume
    done_indices = set()
    partial_results = []
    if os.path.exists(output_path):
        with open(output_path, 'r') as f:
            partial_results = list(csv.DictReader(f))
            done_indices = {r['test_index'] for r in partial_results}
        if len(done_indices) >= total:
            async with global_lock:
                global_counter['done'] += total
            print(f"  SKIP {fname} (complete)")
            return

    remaining = [r for r in rows if r['test_index'] not in done_indices]
    t0 = time.time()
    new_results = []
    errors = 0

    # Process in batches of 50 rows (= 150 API calls per batch)
    BATCH_SIZE = 50
    for batch_start in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[batch_start:batch_start + BATCH_SIZE]
        batch_results = await asyncio.gather(*[
            eval_one_row(r, judge_fn, client, semaphore) for r in batch
        ])
        new_results.extend(batch_results)

        batch_errors = sum(1 for r in batch_results if r['s_concept'] < 0)
        errors += batch_errors

        # Progress
        async with global_lock:
            global_counter['done'] += len(batch)
            gdone = global_counter['done']
            gtotal = global_total
            elapsed = time.time() - global_counter['start']
            rate = gdone / elapsed if elapsed > 0 else 0
            eta = (gtotal - gdone) / rate / 60 if rate > 0 else 999

            # Running avg for this CSV
            valid = [r for r in new_results if r['s_concept'] >= 0]
            if valid:
                ac = sum(r['s_concept'] for r in valid)/len(valid)
                ai = sum(r['s_instruct'] for r in valid)/len(valid)
                af = sum(r['s_fluency'] for r in valid)/len(valid)
                ah = sum(r['overall_hm'] for r in valid)/len(valid)
                print(f"  [{gdone:>6d}/{gtotal}] {fname:<50s} "
                      f"{len(new_results):>4d}/{total} "
                      f"sc={ac:.2f} si={ai:.2f} sf={af:.2f} HM={ah:.3f} "
                      f"({rate:.0f}/s ETA:{eta:.0f}m)")

        # Checkpoint
        if len(new_results) % CHECKPOINT_EVERY == 0:
            _save_results(output_path, partial_results + new_results)

    # Final save
    all_results = partial_results + new_results
    _save_results(output_path, all_results)

    elapsed = time.time() - t0
    valid = [r for r in new_results if r['s_concept'] >= 0]
    if valid:
        ac = sum(r['s_concept'] for r in valid)/len(valid)
        ai = sum(r['s_instruct'] for r in valid)/len(valid)
        af = sum(r['s_fluency'] for r in valid)/len(valid)
        ah = sum(r['overall_hm'] for r in valid)/len(valid)
        print(f"  DONE {fname:<50s} tgt={target:<10s} "
              f"sc={ac:.2f} si={ai:.2f} sf={af:.2f} HM={ah:.3f} "
              f"err={errors} ({elapsed:.0f}s)")


def _save_results(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_FIELDNAMES)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, '') for k in EVAL_FIELDNAMES})


# =============================================================================
# DISCOVERY
# =============================================================================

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


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate_axbench(output_dir, judge_name):
    judge_dir = os.path.join(output_dir, judge_name)
    if not os.path.exists(judge_dir):
        return

    data = {}
    for method_dir in sorted(os.listdir(judge_dir)):
        method_path = os.path.join(judge_dir, method_dir)
        if not os.path.isdir(method_path):
            continue
        for csv_file in sorted(os.listdir(method_path)):
            if not csv_file.endswith('.csv'):
                continue
            with open(os.path.join(method_path, csv_file), 'r') as f:
                rows = list(csv.DictReader(f))
            if not rows:
                continue
            target = rows[0]['target_class'].lower().strip()
            key = (method_dir, target)
            if key not in data:
                data[key] = {'sc': [], 'si': [], 'sf': [], 'hm': []}
            for r in rows:
                try:
                    sc = float(r['s_concept']); si = float(r['s_instruct'])
                    sf = float(r['s_fluency']); hm = float(r['overall_hm'])
                    if sc >= 0 and si >= 0 and sf >= 0:
                        data[key]['sc'].append(sc)
                        data[key]['si'].append(si)
                        data[key]['sf'].append(sf)
                        data[key]['hm'].append(hm)
                except (ValueError, KeyError):
                    pass

    methods = sorted(set(k[0] for k in data))

    # --- DETAILED ---
    print(f"\n{'='*100}")
    print(f"AXBENCH THREE-AXIS EVALUATION  Judge: {judge_name}")
    print(f"AxBench (Wu et al., 2025) 3.3: s_c, s_i, s_f ? [0,2], Overall = HM(s_c, s_i, s_f)")
    print(f"{'='*100}")

    for method in methods:
        print(f"\n  {method}")
        print(f"  {'Target':<12s} {'N':>5s}  {'s_c':>6s}  {'s_i':>6s}  {'s_f':>6s}  {'HM':>6s}")
        print(f"  {'-'*50}")
        hms = []
        for target in LEVELS:
            key = (method, target)
            if key not in data or not data[key]['sc']: continue
            d = data[key]; n = len(d['sc'])
            ac=sum(d['sc'])/n; ai=sum(d['si'])/n; af=sum(d['sf'])/n; ah=sum(d['hm'])/n
            hms.append(ah)
            print(f"  {target:<12s} {n:>5d}  {ac:>6.3f}  {ai:>6.3f}  {af:>6.3f}  {ah:>6.3f}")
        if hms:
            print(f"  {'AVERAGE':<12s} {'':>5s}  {'':>6s}  {'':>6s}  {'':>6s}  {sum(hms)/len(hms):>6.3f}")

    # --- REBUTTAL TABLE ---
    print(f"\n\n{'='*90}")
    print(f"REBUTTAL TABLE (copy into paper) Judge: {judge_name}")
    print(f"{'='*90}")
    print(f"{'Method':<30s} {'s_c (Concept)':>14s} {'s_i (Instruct)':>15s} {'s_f (Fluency)':>14s} {'Overall (HM)':>13s}")
    print(f"{'-'*88}")

    rankings = []
    for method in methods:
        asc, asi, asf, ahm = [], [], [], []
        for target in LEVELS:
            key = (method, target)
            if key in data and data[key]['sc']:
                asc.extend(data[key]['sc']); asi.extend(data[key]['si'])
                asf.extend(data[key]['sf']); ahm.extend(data[key]['hm'])
        if asc:
            rankings.append((method, sum(asc)/len(asc), sum(asi)/len(asi),
                             sum(asf)/len(asf), sum(ahm)/len(ahm)))

    rankings.sort(key=lambda x: -x[4])
    for method, ac, ai, af, ah in rankings:
        print(f"{method:<30s} {ac:>14.3f} {ai:>15.3f} {af:>14.3f} {ah:>13.3f}")

    print(f"\n  RANKING by HM:")
    for rank, (method, _, _, _, ah) in enumerate(rankings, 1):
        print(f"    {rank}. {method:<28s} {ah:.3f}")

    # CSV
    summary_path = os.path.join(output_dir, f"axbench_summary_{judge_name}.csv")
    with open(summary_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['method','target','n','s_c','s_i','s_f','hm'])
        w.writeheader()
        for method in methods:
            for target in LEVELS:
                key = (method, target)
                if key not in data or not data[key]['sc']: continue
                d = data[key]; n = len(d['sc'])
                w.writerow({'method':method,'target':target,'n':n,
                            's_c':round(sum(d['sc'])/n,4),'s_i':round(sum(d['si'])/n,4),
                            's_f':round(sum(d['sf'])/n,4),'hm':round(sum(d['hm'])/n,4)})
    print(f"\n  Summary CSV: {summary_path}")


# =============================================================================
# MAIN
# =============================================================================

async def run_all(judge_name, judge_fn, client, all_methods, output_dir, workers, sample_n):
    total_rows = 0
    for csvs in all_methods.values():
        for c in csvs:
            with open(c) as f:
                n = sum(1 for _ in csv.DictReader(f))
            total_rows += min(n, sample_n) if sample_n else n

    print(f"\n{'#'*75}")
    print(f"JUDGE: {judge_name} | workers={workers} | sample={sample_n or 'ALL'}")
    print(f"Total rows: {total_rows:,} | API calls: {total_rows*3:,}")
    print(f"Launching ALL CSVs concurrently (batched internally)...")
    print(f"{'#'*75}\n")

    semaphore = asyncio.Semaphore(workers)
    global_counter = {'done': 0, 'start': time.time()}
    global_lock = asyncio.Lock()

    tasks = []
    for method, csv_paths in all_methods.items():
        for csv_path in csv_paths:
            fname = Path(csv_path).stem
            out_path = os.path.join(output_dir, judge_name, method, f"{fname}_axbench.csv")
            tasks.append(evaluate_one_csv(
                csv_path, judge_fn, client, semaphore, out_path, sample_n,
                global_counter, global_lock, total_rows
            ))

    t0 = time.time()
    await asyncio.gather(*tasks)
    elapsed = time.time() - t0

    print(f"\n  ALL DONE in {elapsed/60:.1f} minutes ({total_rows/(elapsed+0.01):.0f} rows/s)")
    aggregate_axbench(output_dir, judge_name)


def main():
    parser = argparse.ArgumentParser(description="AxBench 3-Axis Bloom Eval")
    
    parser.add_argument("--openai_key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--anthropic_key", default=os.getenv("ANTHROPIC_API_KEY"))
    
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./axbench_eval_results")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--judge", type=str, default="gpt4o", choices=["gpt4o", "claude", "both"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "axbench_eval_log.txt")
    sys.stdout = Tee(log_path)

    print(f"{'='*75}")
    print(f"AxBench 3-Axis Bloom's Taxonomy Evaluation")
    print(f"Following Wu et al. (2025) 3.3 / Appendix J.3")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*75}")

    all_methods = discover_csvs(args.input_dir)
    total_csvs = sum(len(v) for v in all_methods.values())
    total_rows = 0
    for csvs in all_methods.values():
        for c in csvs:
            with open(c) as f:
                n = sum(1 for _ in csv.DictReader(f))
            total_rows += min(n, args.sample) if args.sample else n

    print(f"\n{total_csvs} CSVs | {len(all_methods)} methods | {total_rows:,} rows | {total_rows*3:,} API calls")
    print(f"Workers: {args.workers} | Sample: {args.sample or 'ALL'}")
    for m, c in all_methods.items():
        print(f"  {m}: {len(c)} files")

    async def go():
        # Build client(s) ONCE
        if args.judge in ("gpt4o", "both") and args.openai_key:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=args.openai_key, timeout=60.0)
            await run_all("gpt4o", call_gpt4o, client, all_methods,
                          args.output_dir, args.workers, args.sample)

        if args.judge in ("claude", "both") and args.anthropic_key:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=args.anthropic_key, timeout=60.0)
            await run_all("claude", call_claude, client, all_methods,
                          args.output_dir, args.workers, args.sample)

    asyncio.run(go())

    print(f"\n{'='*75}")
    print(f"FINISHED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*75}")


if __name__ == "__main__":
    main()