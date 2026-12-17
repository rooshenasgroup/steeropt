import json
from pathlib import Path
import math

def split_jsonl_or_json(input_file: str, n_splits: int, output_dir: str = "splits_lightly"):
    path = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Read the file
    with path.open("r") as f:
        content = f.read().strip()

    # Detect if it's a JSON array (starts with [) or real JSONL
    if content.startswith("["):
        # It's a single JSON array ? parse once
        data = json.loads(content)
    else:
        # True JSONL ? parse line by line
        data = []
        for line in content.splitlines():
            line = line.strip()
            if line:
                data.append(json.loads(line))

    total = len(data)
    if total == 0:
        print("No data found.")
        return

    chunk_size = math.ceil(total / n_splits)

    for i in range(n_splits):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        chunk = data[start:end]

        out_path = output_dir / f"{path.stem}_part{i+1:02d}.jsonl"
        with out_path.open("w") as f:
            for item in chunk:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Successfully split {total} entries into {n_splits} files ? {output_dir}/")

# Usage
split_jsonl_or_json("test_data_AS1_predictions_FIXED.jsonl", n_splits=8)