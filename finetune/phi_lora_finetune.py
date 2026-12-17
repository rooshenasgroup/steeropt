# fine_tune_phi.py
import json
import argparse
import random
import warnings
import sys
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments,EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig

warnings.filterwarnings("ignore", category=UserWarning)

def format_alpaca(user_text: str, assistant_text: str) -> str:
    return f"### Instruction:\n{user_text.strip()}\n\n### Response:\n{assistant_text.strip()}\n"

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
            formatted_text = format_alpaca(fp, path_str)
            data.append({"text": formatted_text})
            count += 1
            print('count',count)
    return Dataset.from_list(data)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True, help="Training .jsonl file")
    ap.add_argument("--eval_jsonl", help="Evaluation .jsonl file (optional)")
    ap.add_argument("--model", default="microsoft/Phi-3-mini-128k-instruct")
    ap.add_argument("--output_dir", default="./phi_finetuned_Rebuttal")
    ap.add_argument("--train_limit", type=int, default=-1, help="Max training datapoints; -1 = all")
    ap.add_argument("--eval_limit", type=int, default=-1, help="Max eval datapoints; -1 = all")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--warmup_steps", type=int, default=100, help="Number of warmup steps")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization to save memory")


    ap.add_argument("--learning_rate", type=float, default=1e-4)

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    # Prepare LoRA config for efficient fine-tuning
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
    )
    model = get_peft_model(model, peft_config)

    # Load training dataset
    print("Loading training data...")
    train_dataset = load_and_prepare_data(args.train_jsonl, args.train_limit)
    
    # Load evaluation dataset if provided
    eval_dataset = None
    if args.eval_jsonl:
        print("Loading evaluation data...")
        eval_dataset = load_and_prepare_data(args.eval_jsonl, args.eval_limit)

    print(f"Training samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"Evaluation samples: {len(eval_dataset)}")

    # Training arguments
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=(device == "cuda" and not use_bf16 and not args.use_4bit),
        bf16=(use_bf16 and not args.use_4bit),
        save_steps=100,
        logging_steps=50,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=100 if eval_dataset else None,
        save_strategy="steps",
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
        report_to=None, # Disable wandb/tensorboard
        dataset_text_field="text",
        dataset_num_proc=2,
        max_length=512,
        packing=False,
    )
  
       
    trainer_callbacks = [EarlyStoppingCallback(early_stopping_patience=3)] if eval_dataset else None
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        
      
        
        args=sft_config,
        processing_class=tokenizer,
        callbacks=trainer_callbacks,
      
    )

    # Fine-tune
    trainer.train()

    # Save the model
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()