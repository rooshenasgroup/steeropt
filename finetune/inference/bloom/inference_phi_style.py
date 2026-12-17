import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rouge_score import rouge_scorer
import pandas as pd
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
from pathlib import Path
from shutil import copyfile

class FeedbackInference:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.feedback_types = [
            'remember_feedback', 'understand_feedback', 'apply_feedback',
            'analyze_feedback', 'evaluate_feedback', 'create_feedback'
        ]

    def generate_feedback(self, description: str, code: str, max_length: int = 512) -> str:
        """Generate feedback for a given code snippet using greedy decoding"""
        instruction = f"Provide feedback on the following code"
        input_text = f"Description: {description}\ncode: {code}"

        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:
{input_text}
### Response:
"""
        print('prompt', prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        inputs = inputs.to(self.device)

        with torch.no_grad():
            max_new_tokens = 512 - inputs['input_ids'].shape[1]

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                do_sample=False,  # Greedy decoding
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract only the response part
        response = generated_text.split("### Response:")[-1].strip()
        print('\n')
        print('response', response)
        return response

    def calculate_rouge_scores(self, prediction: str, reference: str) -> Dict[str, float]:
        """Calculate ROUGE scores between prediction and reference"""
        scores = self.scorer.score(prediction, reference)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }

    def evaluate_on_dataset(self, csv_path: str, num_samples: int = None) -> Dict:
        """Evaluate the model and save predictions to input CSV"""
        # Read the dataset
        df = pd.read_csv(csv_path)
        
        if num_samples:
            df = df.head(num_samples)  # Use head instead of sample to maintain order

        # Add predicted column if it doesn't exist
        if 'predicted' not in df.columns:
            df['predicted'] = ''

        results = {feedback_type: {
            'rouge1': [], 'rouge2': [], 'rougeL': []
        } for feedback_type in self.feedback_types}

        for idx, row in tqdm(df.iterrows(), total=len(df)):
            # Skip if already predicted (useful for resuming)
            if pd.notna(row.get('predicted')) and str(row.get('predicted')).strip():
                print(f"Skipping row {idx}, already predicted")
                prediction = row['predicted']
            else:
                # Generate prediction
                prediction = self.generate_feedback(row['description'], row['code'])

                # Save prediction to DataFrame
                df.at[idx, 'predicted'] = prediction

                # Save to CSV after each prediction
                df.to_csv(csv_path, index=False)
                print(f"Saved prediction for row {idx}")

            # Calculate ROUGE scores for each feedback type
            for feedback_type in self.feedback_types:
                reference = row[feedback_type]
                if isinstance(reference, str) and reference.strip():  # Check if reference is not empty
                    scores = self.calculate_rouge_scores(prediction, reference)
                    for metric, score in scores.items():
                        results[feedback_type][metric].append(score)

        # Final save
        df.to_csv(csv_path, index=False)
        print(f"\nAll predictions saved to {csv_path}")

        # Calculate average scores
        final_results = {}
        for feedback_type in self.feedback_types:
            final_results[feedback_type] = {
                metric: np.mean(scores) if scores else 0
                for metric, scores in results[feedback_type].items()
            }

        return final_results

    def format_results(self, results: Dict) -> pd.DataFrame:
        """Format results into a readable DataFrame"""
        data = []
        for feedback_type, scores in results.items():
            row = {'Feedback Type': feedback_type}
            row.update({f'ROUGE-{k[-1]}': f"{v:.4f}" for k, v in scores.items()})
            data.append(row)
        return pd.DataFrame(data)


def main():
    model_path = "phi_models_ft_stylebsz1"
    csv_path = "generated_valid_predictions.csv"

    if not Path(csv_path).exists():
        copyfile("data/data_cognitive/generated_valid_set.csv", csv_path)

    # Initialize inference
    inference = FeedbackInference(model_path)

    # Run evaluation
    print("Starting evaluation...")
    results = inference.evaluate_on_dataset(csv_path)  # Evaluate on 100 samples

    # Format and display results
    results_df = inference.format_results(results)
    print("\nEvaluation Results:")
    print(results_df.to_string(index=False))

    # Save results to CSV
    results_df.to_csv("evaluation_results.csv", index=False)
    print("\nResults saved to evaluation_results.csv")


if __name__ == "__main__":
    main()