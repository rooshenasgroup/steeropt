# fine_tune_llama_lora.py
import json
import argparse
import random
import warnings
import sys
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, SFTConfig
warnings.filterwarnings("ignore", category=UserWarning)

def format_llama(system_text: str, user_text: str, assistant_text: str) -> str:
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_text.strip()}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_text.strip()}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant_text.strip()}<|eot_id|>"
    )

def load_and_prepare_data(jsonl_path: str, limit: int = -1):
    data = []
    count = 0
    with open(jsonl_path, "r", encoding="utf-8") as fin:
        for lineno, line in enumerate(fin, 1):
            if limit > 0 and count >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[skip] line {lineno}: invalid JSON ({e})", file=sys.stderr)
                continue
            fp = obj.get("flattened_prompt")
            if not isinstance(fp, str) or fp.strip() == "":
                print(f"[skip] line {lineno}: missing 'flattened_prompt'", file=sys.stderr)
                continue
            paths = obj.get("paths")
            if not isinstance(paths, dict) or not paths:
                print(f"[skip] line {lineno}: missing or empty 'paths'", file=sys.stderr)
                continue
            # Randomly sample one path
            path_key = random.choice(list(paths.keys()))
            path = paths[path_key]["path"]
            # Format the path as a string, e.g., "[[1,1],[1,2],...]"
            path_str = str(path).replace(" ", "")
            system_prompt = "You are a helpful assistant."
            formatted_text = format_llama(system_prompt, fp, path_str)
            data.append({"text": formatted_text})
            count += 1
            print('count', count)
    return Dataset.from_list(data)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True, help="Training .jsonl file")
    ap.add_argument("--val_jsonl", help="Validation .jsonl file (optional)")
    ap.add_argument("--test_jsonl", help="Test .jsonl file (optional)")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct",
                    help="Model name (default: Meta-Llama-3-8B-Instruct)")
    ap.add_argument("--output_dir", default="./llama_finetuned_lora")
    ap.add_argument("--limit", type=int, default=-1, help="Max datapoints per file; -1 = all")
    ap.add_argument("--batch_size", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    ap.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    ap.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    # Check GPU memory for Llama-3-8B-Instruct
    if device == "cuda":
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU memory: {gpu_memory:.1f} GB")
        if gpu_memory < 20:
            print("WARNING: Llama-3-8B-Instruct typically requires 20+ GB GPU memory")
            print("Consider using a smaller model or smaller batch size")
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    
    # Set pad token for Llama models
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token = "<|endoftext|>"
    
    # Check if bfloat16 is supported
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"Using dtype: {torch_dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch_dtype,
        trust_remote_code=False,  # Not needed for Llama-3
        use_cache=False,  # Disable cache for training
    )
    print(f"Original model parameters: {sum(p.numel() for p in model.parameters()):,}")
    # Prepare LoRA config for Llama models
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # Llama-3 attention module names (same as Qwen)
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ]
    )
    
    model = get_peft_model(model, peft_config)
    print(f"LoRA trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Print trainable parameters percentage
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    # Load datasets
    print("Loading training data...")
    train_dataset = load_and_prepare_data(args.train_jsonl, args.limit)
    
    eval_dataset = None
    if args.val_jsonl:
        print("Loading validation data...")
        eval_dataset = load_and_prepare_data(args.val_jsonl, args.limit)
    
    test_dataset = None
    if args.test_jsonl:
        print("Loading test data...")
        test_dataset = load_and_prepare_data(args.test_jsonl, args.limit)
        print(f"Test dataset loaded with {len(test_dataset)} samples (will be used for final evaluation)")
    # Training arguments optimized for Llama + LoRA
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=(device == "cuda" and not use_bf16 and not args.use_4bit),
        bf16=(use_bf16 and not args.use_4bit),
        save_steps=500,
        logging_steps=50,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=50 if eval_dataset else None,
        save_strategy="steps",
        save_total_limit=3,
        optim="adamw_torch" if not args.use_4bit else "paged_adamw_8bit",
        weight_decay=0.01,
        warmup_steps=args.warmup_steps,
        group_by_length=True,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        remove_unused_columns=True,
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
        greater_is_better=False,
        report_to=None,  # Disable wandb/tensorboard
        dataset_text_field="text",
        dataset_num_proc=2,
        max_length=512,  # Updated to max_seq_length for compatibility
        packing=False,
    )
    # Trainer with SFTTrainer for instruction tuning
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
        processing_class=tokenizer,  # Corrected to tokenizer
    )
    print("Starting LoRA fine-tuning of Llama model...")
    print(f"Training on {len(train_dataset)} samples...")
    if eval_dataset:
        print(f"Validating on {len(eval_dataset)} samples...")
    
    # Fine-tune with LoRA
    trainer.train()
    # Save the LoRA adapter
    print("Saving LoRA adapter...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}")
    # Optional: Evaluate on test set if provided
    if test_dataset is not None:
        print("\nEvaluating on test set...")
        test_results = trainer.evaluate(test_dataset)
        print(f"Test Results:")
        for key, value in test_results.items():
            if key.startswith('eval_'):
                print(f" {key}: {value:.4f}")
        
        # Save test results
        test_results_path = f"{args.output_dir}/test_results.json"
        with open(test_results_path, "w") as f:
            json.dump(test_results, f, indent=2)
        print(f"Test results saved to {test_results_path}")

if __name__ == "__main__":
    main()