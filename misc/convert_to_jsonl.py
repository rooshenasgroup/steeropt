#!/usr/bin/env python3

import json

def convert_json_array_to_jsonl(input_file, output_file):
    """
    Read a JSON array from input_file and write each object as a line in output_file.
    """
    print(f"Reading JSON array from: {input_file}")
    
    # Read the entire JSON array
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, dict) and "results" in data:
       data = data["results"]
    
    print(f"Found {len(data)} entries in the array")
    
    # Write each object as a single line
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, entry in enumerate(data, 1):
            json_line = json.dumps(entry, ensure_ascii=False)
            f.write(json_line + '\n')
            
            if i % 1000 == 0:
                print(f"  Processed {i} entries...")
    
    print(f"? Successfully converted to JSONL format")
    print(f"? Output saved to: {output_file}")
    
    # Verify the output
    print(f"\nVerifying output...")
    line_count = 0
    with open(output_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                line_count += 1
                try:
                    json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"? ERROR on line {line_num}: {e}")
                    return
    
    print(f"? All {line_count} lines are valid JSON")
    print(f"? Conversion complete!")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()
    
    convert_json_array_to_jsonl(args.input_file, args.output_file)