import json
import argparse
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import warnings
from collections import defaultdict
warnings.filterwarnings("ignore", category=UserWarning)

def format_prompt(system_text: str, user_text: str) -> str:
    """Format the input text as Llama-3-Instruct style with system prompt"""
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_text.strip()}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_text.strip()}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

def load_model_and_tokenizer(base_model_name: str, adapter_path: str, use_4bit: bool = False,
                             bnb_4bit_compute_dtype: str = "bfloat16", bnb_4bit_quant_type: str = "nf4",
                             use_nested_quant: bool = False):
    """Load the base model, tokenizer, and apply LoRA adapters"""
    print(f"Loading tokenizer from {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, padding_side="left")
    
    # Set pad token for Llama models
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token = "<|endoftext|>"
    
    print(f"Loading base model from {base_model_name}...")
    print(f"4-bit quantization: {'Enabled' if use_4bit else 'Disabled'}")
    
    # Configure quantization if enabled
    quantization_config = None
    if use_4bit:
        # Map string to torch dtype
        compute_dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32
        }
        compute_dtype = compute_dtype_map.get(bnb_4bit_compute_dtype, torch.bfloat16)
        
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=use_nested_quant,
        )
        print(f"Quantization config: {bnb_4bit_quant_type}, compute_dtype: {compute_dtype}, nested: {use_nested_quant}")
    
    # Set torch dtype (only relevant if not using 4-bit)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported() and not use_4bit
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32
    
    if use_4bit:
        torch_dtype = None  # Let BitsAndBytesConfig handle dtype
        print(f"Using 4-bit quantization with compute dtype: {compute_dtype}")
    else:
        print(f"Using dtype: {torch_dtype}")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="auto",
        torch_dtype=torch_dtype,
        trust_remote_code=False,  # Not needed for Llama-3
        quantization_config=quantization_config,
    )
    if adapter_path:
        print(f"Loading LoRA adapters from {adapter_path}...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        print("Using base/merged model directly (No adapter loaded).")
        model = base_model  # Just use the model loaded above
    
    print(f"Model loaded on device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, tokenizer

def generate_response(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = "You are a helpful assistant.",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    top_p: float = 0.9,
    do_sample: bool = False
):
    """Generate a response for the given prompt"""
    formatted_prompt = format_prompt(system_prompt, prompt)
    
    # Tokenize input
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512  # Llama-3 can handle longer sequences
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
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            use_cache=True
        )
    
    # Decode and extract response

    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0, input_length:]

    full_response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    # Extract only the assistant response part (after the assistant header)
    #if "<|start_header_id|>assistant<|end_header_id|>\n\n" in full_response:
        #response = full_response.split("<|start_header_id|>assistant<|end_header_id|>\n\n")[-1].strip()
    #else:
        #response = full_response.strip()
    
    # Trim any trailing special tokens or incomplete parts
    #if "<|eot_id|>" in response:
        #response = response.split("<|eot_id|>")[0].strip()
    
    return full_response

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
            print(f" Prompt: {fp}")
            predicted_response = generate_response(model, tokenizer, fp)
            print(f" Predicted: {predicted_response}")
            
            # Find best matching path
            best_path_key, best_path_str, best_score = find_best_matching_path(predicted_response, paths)
            match_indicator = "MATCH" if best_score == 1.0 else "NO_MATCH"
            print(f" Best Match: {best_path_str} (type: {best_path_key}) {match_indicator}")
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
            print(f" {path_type}: {path_str} {marker}")
        print("-" * 120)

def save_results(results, output_path: str):
    """Save detailed results to JSON file"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Detailed results saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Llama LoRA model on JSONL data")
    parser.add_argument("--base_model", required=True,
                    help="Path to base or merged model")

    parser.add_argument("--adapter_path", default=None, 
                    help="Path to adapters (Optional: skip if using merged model)")

    parser.add_argument("--test_jsonl", required=True,
                        help="Path to test JSONL file for evaluation")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Limit number of samples to process (-1 for all)")
    parser.add_argument("--output", type=str,
                        help="Path to save detailed results (optional)")
    parser.add_argument("--max_new_tokens", type=int, default=1800,
                        help="Maximum new tokens to generate")
    
    # 4-bit quantization options
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--bnb_4bit_compute_dtype", default="bfloat16",
                        help="Compute dtype for 4-bit (bfloat16, float16, float32)")
    parser.add_argument("--bnb_4bit_quant_type", default="nf4",
                        help="Quantization type (fp4, nf4)")
    parser.add_argument("--use_nested_quant", action="store_true",
                        help="Use nested quantization for 4-bit")
    
    # Generation parameters
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Top-p (nucleus) sampling")
    parser.add_argument("--do_sample", action="store_true",
                        help="Use sampling instead of greedy decoding")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Check GPU memory
    if device == "cuda":
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU memory: {gpu_memory:.1f} GB")
        if not args.use_4bit and gpu_memory < 16:
            print("WARNING: Consider using --use_4bit for memory efficiency")
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        args.base_model,
        args.adapter_path,
        args.use_4bit,
        args.bnb_4bit_compute_dtype,
        args.bnb_4bit_quant_type,
        args.use_nested_quant
    )
    
    # Load test JSONL and evaluate
    results, total_exact_matches, total_samples, path_type_stats = load_and_evaluate_jsonl(
        model, tokenizer, args.test_jsonl, args.limit
    )
    
    # Print results
    print_evaluation_results(results, total_exact_matches, total_samples, path_type_stats)
    
    # Save results if output path provided
    if args.output:
        save_results(results, args.output)

if __name__ == "__main__":
    main()