import argparse
import csv
from typing import List, Dict
import random
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM, DataCollatorForLanguageModeling
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from torch.cuda.amp import autocast, GradScaler
from trl import SFTTrainer
import wandb
from datasets import Dataset as HFDataset


import csv
from typing import List, Dict
import random
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

class RandomFeedbackDataLoader:
    def __init__(self, csv_file: str):
        self.data = self.read_csv(csv_file)
        self.codes = set(item['code'] for item in self.data)
        self.feedback_by_code = {code: [item for item in self.data if item['code'] == code] for code in self.codes}
        self.current_epoch = 0
        self.feedback_types = [
            'remember_feedback', 'understand_feedback', 'apply_feedback',
            'analyze_feedback', 'evaluate_feedback', 'create_feedback'
        ]
        self.prompt_template = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:
{input}
### Response:
{response}
"""

    @staticmethod
    def read_csv(file_path: str) -> List[Dict]:
        data_points = []
        with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                # Create a feedback map for each type
                feedback_map = {
                    'remember_feedback': row['remember_feedback'],
                    'understand_feedback': row['understand_feedback'],
                    'apply_feedback': row['apply_feedback'],
                    'analyze_feedback': row['analyze_feedback'],
                    'evaluate_feedback': row['evaluate_feedback'],
                    'create_feedback': row['create_feedback']
                }
                
                data_points.append({
                    'code': row['code'],
                    'type': row['type'],
                    'description': row['description'],
                    'language': row['language'],
                    'level': row['level'],
                    'feedbacks': feedback_map
                })
        return data_points

    def get_random_feedback(self, code_entry):
        """Randomly select a feedback type and return the corresponding feedback"""
        # Filter out empty feedbacks
        available_feedbacks = [
            feedback_type for feedback_type in self.feedback_types 
            if code_entry['feedbacks'][feedback_type].strip()
        ]
        
        if not available_feedbacks:
            return None
            
        selected_feedback_type = random.choice(available_feedbacks)
        return {
            'feedback_type': selected_feedback_type,
            'feedback_text': code_entry['feedbacks'][selected_feedback_type]
        }

    def format_prompt(self, item, feedback_info, tokenizer=None):
        """Format a single item into the prompt template"""
        #print('------------',item.keys())
        #print('feedback_info',feedback_info.keys())
        instruction = f"Provide feedback on the following code"
        input_text = f"Description: {item['description']}\ncode: {item['code']}"
        
        text = self.prompt_template.format(
            instruction=instruction,
            input=input_text,
            response=feedback_info['feedback_text']
        )
        
        if tokenizer:
            text += tokenizer.eos_token
        return text

    def get_batch(self, batch_size: int, tokenizer=None) -> List[str]:
        """Get a batch of formatted prompts"""
        batch = []
        available_codes = list(self.codes)
        
        while len(batch) < batch_size:
            if not available_codes:
                available_codes = list(self.codes)
            
            code = random.choice(available_codes)
            available_codes.remove(code)
            
         
       
            code_entry = self.feedback_by_code[code][0]  # Get the first (and only) entry for this code
            feedback_info = self.get_random_feedback(code_entry)
            
            if feedback_info:
                formatted_prompt = self.format_prompt(code_entry, feedback_info, tokenizer)
                batch.append(formatted_prompt)
        
        return batch

    def set_epoch(self, epoch: int):
        """Update the current epoch"""
        self.current_epoch = epoch

class FeedbackDataset(Dataset):
    def __init__(self, feedback_loader: RandomFeedbackDataLoader, tokenizer: AutoTokenizer):
        self.feedback_loader = feedback_loader
        self.tokenizer = tokenizer
        
        # Generate all examples for the epoch
        self.examples = []
        for _ in range(len(feedback_loader.data)):
            prompt = feedback_loader.get_batch(1, tokenizer)[0]
            self.examples.append(prompt)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        prompt = self.examples[idx]
        
     
        input_parts = prompt.split("### Response:")
        instruction_input = input_parts[0] + "### Response:"
        
        # Tokenize the full prompt
        full_tokenization = self.tokenizer(
            prompt,
            truncation=True,
            max_length=512,
            padding="max_length",
            return_tensors="pt"
        )

        # Tokenize just the instruction/input part to get its length
        instruction_tokens = self.tokenizer(
            instruction_input,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        instruction_length = instruction_tokens['input_ids'].shape[1]

        # Create labels: -100 for instruction/input, actual tokens for response
        labels = full_tokenization["input_ids"][0].clone()
        labels[:instruction_length] = -100

        return {
            "input_ids": full_tokenization["input_ids"][0],
            "attention_mask": full_tokenization["attention_mask"][0],
            "labels": labels
        }


def setup_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'

    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/Phi-3-mini-4k-instruct",
        device_map='auto',
        load_in_8bit=False,
        torch_dtype=torch.float16
    )

    return model, tokenizer

def print_memory_usage(step):
    print(f"Step {step}: Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB, "
          f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

def formatting_func(example):
    """
    Identity formatting function that passes through the pre-tokenized data
    """
    return {
        "input_ids": example["input_ids"],
        "attention_mask": example["attention_mask"],
        "labels": example["labels"]
    }
def main():


        
    model, tokenizer = setup_model_and_tokenizer()
    num_epochs=1
    training_args = TrainingArguments(
        output_dir="phi_models_style",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        fp16=False,
        save_steps=300,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=300,
        save_total_limit=3,
        optim = "adamw_8bit"
        )

    for epoch in range(num_epochs):
        
        print(f"Starting training for epoch {epoch}")

        train_feedback_loader = RandomFeedbackDataLoader('data/data_cognitive/generated_train_set.csv')
        
        train_feedback_dataset=FeedbackDataset(train_feedback_loader, tokenizer)         
        

        valid_feedback_loader = RandomFeedbackDataLoader('data/data_cognitive/generated_valid_set.csv')

        valid_feedback_dataset=FeedbackDataset(valid_feedback_loader, tokenizer) 

        test_feedback_loader = RandomFeedbackDataLoader('data/data_cognitive/generated_test_set.csv')

        test_feedback_dataset=FeedbackDataset(test_feedback_loader, tokenizer) 

        
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_feedback_dataset,
            eval_dataset=valid_feedback_dataset,  
            
            max_seq_length=512,
            packing=False,  
            formatting_func=formatting_func
        )
        
        trainer.train()

    
        print("Saving model")
        trainer.save_model('phi_models_ft_stylebsz1')
        tokenizer.save_pretrained('phi_models_ft_stylebsz1')
        print(f"Model saved to phi_models_ft_stylebsz1")

    trainer.evaluate(test_feedback_dataset)
    

if __name__ == "__main__":
    main()






