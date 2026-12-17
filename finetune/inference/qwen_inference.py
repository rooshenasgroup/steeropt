# inference_qwen_lora.py
import json
import argparse
import sys
import os
import glob
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore", category=UserWarning)

def format_prompt(user_text: str) -> str:
    """Format the input text as an Alpaca-style instruction"""
    return f"### Instruction:\n{user_text.strip()}\n\n### Response:\n"

def load_base_model_and_tokenizer(base_model_path: str, use_4bit: bool = False, 
                           bnb_4bit_compute_dtype: str = "bfloat16", bnb_4bit_quant_type: str = "nf4",
                           use_nested_quant: bool = False):
    print(f"Loading BASE model from {base_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, padding_side="left")
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"

    quantization_config = None
    if use_4bit:
        compute_dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        compute_dtype = compute_dtype_map.get(bnb_4bit_compute_dtype, torch.bfloat16)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=use_nested_quant,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported() and not use_4bit) else None

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, device_map="auto", torch_dtype=torch_dtype,
        trust_remote_code=True, quantization_config=quantization_config,
    )
    return base_model, tokenizer

def generate_response(
    model, 
    tokenizer, 
    prompt: str, 
    max_new_tokens: int = 1800, 
    temperature: float = 0.1,
    top_p: float = 0.9,
    do_sample: bool = False
):
    """Generate a response for the given prompt"""
    formatted_prompt = format_prompt(prompt)
    
    # Tokenize input
    inputs = tokenizer(
        formatted_prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=2400  # Qwen can handle longer sequences
    )
    
    # Move to device if model is on GPU
    if next(model.parameters()).is_cuda:
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            # Qwen-specific generation parameters
            repetition_penalty=1.1,
        )
    
    # Decode and extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the response part (after "### Response:")
    if "### Response:" in full_response:
        response = full_response.split("### Response:")[-1].strip()
    else:
        response = full_response.strip()
    
    return response

def exact_string_match_score(predicted: str, target: str) -> float:
    """Calculate exact string matching score between predicted and target"""
    predicted = predicted.strip()
    target = target.strip()
    
    if predicted == target:
        return 1.0
    else:
        return 0.0

def find_best_matching_path(predicted: str, target_paths: dict) -> tuple:
    """Find the path with maximum exact string matching"""
    best_path = None
    best_score = 0.0
    best_key = None
    
    for path_key, path_info in target_paths.items():
        target_path_str = str(path_info["path"]).replace(" ", "")
        score = exact_string_match_score(predicted, target_path_str)
        
        if score > best_score:
            best_score = score
            best_path = target_path_str
            best_key = path_key
    
    return best_key, best_path, best_score

def load_and_evaluate_jsonl(model, tokenizer, jsonl_path: str, limit: int = -1):
    """Load JSONL file, generate predictions, and evaluate against targets"""
    results = []
    total_exact_matches = 0
    total_samples = 0
    path_type_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    
    print(f"Processing JSONL file: {jsonl_path}")
    
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for lineno, line in enumerate(fin, 1):
            if limit > 0 and total_samples >= limit:
                break
                
            line = line.strip()
            if not line:
                continue
                
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[skip] line {lineno}: invalid JSON ({e})", file=sys.stderr)
                continue
            
            # Extract flattened_prompt
            fp = obj.get("flattened_prompt")
            if not isinstance(fp, str) or fp.strip() == "":
                print(f"[skip] line {lineno}: missing 'flattened_prompt'", file=sys.stderr)
                continue
            
            # Extract paths
            paths = obj.get("paths")
            if not isinstance(paths, dict) or not paths:
                print(f"[skip] line {lineno}: missing or empty 'paths'", file=sys.stderr)
                continue
            
            # Generate prediction
            print(f"Processing sample {total_samples + 1}...")
            print(f"  Prompt: {fp}")
            predicted_response = generate_response(model, tokenizer, fp)
            print(f"  Predicted: {predicted_response}")
            
            # Find best matching path
            best_path_key, best_path_str, best_score = find_best_matching_path(predicted_response, paths)
            match_indicator = "MATCH" if best_score == 1.0 else "NO_MATCH"
            print(f"  Best Match: {best_path_str} (type: {best_path_key}) {match_indicator}")
            print()
            
            # Track statistics
            total_samples += 1
            if best_score == 1.0:  # Exact match
                total_exact_matches += 1
            
            # Track by path type (long/safe/short)
            if best_path_key:
                path_type_stats[best_path_key]["total"] += 1
                if best_score == 1.0:
                    path_type_stats[best_path_key]["correct"] += 1
            
            # Store result
            result = {
                "line_number": lineno,
                "prompt": fp,
                "predicted": predicted_response,
                "best_matching_path_type": best_path_key,
                "best_matching_path": best_path_str,
                "exact_match_score": best_score,
                "all_target_paths": {k: str(v["path"]).replace(" ", "") for k, v in paths.items()}
            }
            results.append(result)
            
            # Print progress
            if total_samples % 10 == 0:
                current_accuracy = total_exact_matches / total_samples
                print(f"Processed {total_samples} samples, Current accuracy: {current_accuracy:.3f}")
    
    return results, total_exact_matches, total_samples, path_type_stats

def print_evaluation_results(results, total_exact_matches, total_samples, path_type_stats):
    """Print detailed evaluation results"""
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    
    overall_accuracy = total_exact_matches / total_samples if total_samples > 0 else 0
    print(f"Total Samples: {total_samples}")
    print(f"Exact Matches: {total_exact_matches}")
    print(f"Overall Accuracy: {overall_accuracy:.3f} ({overall_accuracy*100:.1f}%)")
    
    print(f"\nPath Type Breakdown:")
    print(f"{'Path Type':<12} {'Total':<8} {'Correct':<8} {'Accuracy':<10}")
    print("-" * 40)
    
    for path_type in sorted(path_type_stats.keys()):
        stats = path_type_stats[path_type]
        accuracy = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"{path_type:<12} {stats['total']:<8} {stats['correct']:<8} {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    print(f"\nDetailed Sample Results (first 5):")
    print("=" * 120)
    for i, result in enumerate(results[:5]):
        match_status = "EXACT MATCH" if result["exact_match_score"] == 1.0 else "NO MATCH"
        print(f"\n--- Sample {i+1} [{match_status}] ---")
        print(f"PROMPT: {result['prompt']}")
        print(f"PREDICTED: {result['predicted']}")
        print(f"BEST MATCH: {result['best_matching_path']} (type: {result['best_matching_path_type']})")
        print(f"ALL TARGET PATHS:")
        for path_type, path_str in result['all_target_paths'].items():
            marker = "<- BEST MATCH" if path_type == result['best_matching_path_type'] else ""
            print(f"  {path_type}: {path_str} {marker}")
        print("-" * 120)

def save_results(results, output_path: str):
    """Save detailed results to JSON file"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Detailed results saved to: {output_path}")
    



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True, help="Base Qwen model path")
    parser.add_argument("--checkpoints_dir",  default=None, help="Folder with checkpoint-X subfolders")
    parser.add_argument("--test_jsonl", required=True, help="Path to test JSONL")
    parser.add_argument("--output_dir", required=True, help="Where to save the JSON results")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load the base model ONLY ONCE to save massive amounts of time
    base_model, tokenizer = load_base_model_and_tokenizer(args.base_model, args.use_4bit)

    if args.checkpoints_dir is None:
        base_model.eval()
        results, exact_matches, total_samples, stats = load_and_evaluate_jsonl(
            base_model, tokenizer, args.test_jsonl, args.limit
        )

        accuracy = exact_matches / total_samples if total_samples > 0 else 0
        out_path = os.path.join(args.output_dir, "results_merged.json")

        save_results({
            "checkpoint": "merged",
            "accuracy": accuracy,
            "stats": dict(stats),
            "results": results
        }, out_path)

        print(f"Accuracy: {accuracy:.3f}")
        return
    
    # 2. Find and sort all checkpoints
    search_pattern = os.path.join(args.checkpoints_dir, "checkpoint-*")
    checkpoints = sorted(glob.glob(search_pattern), key=lambda x: int(x.split('-')[-1]))
    
    # 3. Loop through them
    for ckpt_path in checkpoints:
        ckpt_name = os.path.basename(ckpt_path)
        print(f"\n--- Evaluating {ckpt_name} ---")
        
        # Snap the LoRA weights onto the base model
        model = PeftModel.from_pretrained(base_model, ckpt_path)
        
        # Run your existing evaluation function
        results, exact_matches, total_samples, stats = load_and_evaluate_jsonl(
            model, tokenizer, args.test_jsonl, args.limit
        )
        
        # Save results specific to this checkpoint
        out_path = os.path.join(args.output_dir, f"results_{ckpt_name}.json")
        accuracy = exact_matches / total_samples if total_samples > 0 else 0
        
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "checkpoint": ckpt_name, 
                "accuracy": accuracy, 
                "stats": dict(stats),
                "results": results
            }, f, indent=2)
            
        print(f"Saved {ckpt_name} accuracy: {accuracy:.3f} to {out_path}")
        
        # Strip the LoRA weights off so the base model is clean for the next loop
        base_model = model.unload()

if __name__ == "__main__":
    main()

