# SAE-OPT

**[Steered Generation via Gradient-Based Optimization on Sparse Query Features](https://arxiv.org/abs/2605.23040)**  
Sumanta Bhattacharyya and Pedram Rooshenas · University of Illinois Chicago

SAE-OPT steers language model generation by modifying query vectors within a single attention layer. 

A sparse autoencoder (SAE) is trained for each attention head, and labeled examples are used to compute 

a prototype for each target behavior. 


During inference, gradient-based optimization guides the sparse features 

toward the target prototype while keeping the model weights fixed.

## Data

| Task | Directory 
| --- | --- |
| GridWorld | [data/data_grid](data/data_grid/) 
| Educational feedback | [data/data_cognitive](data/data_cognitive/) 


**GridWorld.** Each line of `train.jsonl`, `val.jsonl`, or `test.jsonl` contains a grid, a `flattened_prompt`, and three reference paths under `paths`. Coordinates are one-based `[row, column]` pairs. A valid path starts at S, ends at G, moves one cell horizontally or vertically at a time, and never enters a wall, leaves the grid, or revisits a cell.

| `--target_class` | Objective | Success criterion for a valid path |
| ---: | --- | --- |
| 0 | Short | Visit the minimum number of cells. |
| 1 | Safe | Minimize cumulative risk. Each wall adjacent to a visited cell adds 10, excluding the start cell. |
| 2 | Long | Reach or exceed the length found by beam search with width 512. This is an approximate longest-path benchmark. |


## Model experiments

The experimental pipeline consists of four stages. 
First, fine-tune the language model on the target task. 
Next, generate baseline responses and train SAEs on the frozen model’s query activations. 
Finally, steer the model toward the desired behavior and evaluate the generated responses.


Use the same fine-tuned model and tokenizer for baseline generation, SAE training, and steering.

### Environment

The experiments require a CUDA-enabled GPU. 
Install a CUDA-compatible version of PyTorch in an isolated Python environment before installing the 
remaining dependencies.

```bash
python -m pip install transformers datasets accelerate peft trl transformer-lens \
  torchtyping wandb numpy pandas scipy scikit-learn umap-learn \
  matplotlib seaborn tqdm psutil rouge-score
export PYTHONPATH="$PWD/evaluation${PYTHONPATH:+:$PYTHONPATH}"
```



### Choose a model and task

| Task and model | Fine-tuning | Baseline generation | SAE training | Steering |
| --- | --- | --- | --- | --- |
| GridWorld · Phi | [Fine-tune](finetune/phi_lora_finetune.py) | [Generate](finetune/inference/phi_inference.py) | [Layer 15](sae_training/model_prot16_phi3_across_attention_heads_phi.py) | [Steer](steering/sae_inference_phi.py) |
| GridWorld · Qwen | [Fine-tune](finetune/qwen_lora_finetune.py) | [Generate](finetune/inference/qwen_inference.py) | [Layer 17](sae_training/model_prot16_phi3_across_attention_heads0003_qwen.py) | [Steer](steering/sae_inference_geadnorm_qwen.py) |
| GridWorld · Llama | [Fine-tune](finetune/llama_finetune.py) | [Generate](finetune/inference/inference_llama_lora.py) | [Layer 15](sae_training/model_prot16_llama3_across_attention_heads003_llama.py) | [Steer](steering/sae_inference_llama.py) |

## Steering Qwen3-4B on GridWorld

This example steers Qwen3-4B toward **safe paths** on the validation split.
 Run the commands from the repository root in the same Bash session. 
 If you already have a merged GridWorld checkpoint, 
 export `QWEN_MODEL` with its directory and skip directly to baseline generation in step 2.

### 1. Fine-tune with LoRA

```bash
python finetune/qwen_lora_finetune.py \
  --model Qwen/Qwen3-4B \
  --train_jsonl data/data_grid/train.jsonl \
  --val_jsonl data/data_grid/val.jsonl \
  --output_dir runs/qwen/adapter
```

### 2. Merge the adapter and generate baseline predictions

The repository does not include model weights. Merge the adapter from step 1 and save the tokenizer alongside the merged model.

```bash
export QWEN_MODEL="$PWD/runs/qwen/merged"
python - <<'PY'
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter = "runs/qwen/adapter"
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
merged.save_pretrained(os.environ["QWEN_MODEL"])
AutoTokenizer.from_pretrained(adapter).save_pretrained(os.environ["QWEN_MODEL"])
PY
```

Generate responses on the validation split, then prepare them for steering.

```bash
python finetune/inference/qwen_inference.py \
  --base_model "$QWEN_MODEL" --test_jsonl data/data_grid/val.jsonl \
  --output_dir runs/qwen/validation

python misc/convert_to_jsonl.py \
  --input_file runs/qwen/validation/results_merged.json \
  --output_file runs/qwen/validation/inputs.jsonl
```

The [converter](misc/convert_to_jsonl.py) writes one prediction per line from the `results` array. 
Each record contains the grid prompt, the baseline prediction, and all three reference paths.

### 3. Train the sparse autoencoders

Train one SAE per query head at layer 17 with 512 latent features per head. 


```bash
python sae_training/model_prot16_phi3_across_attention_heads0003_qwen.py \
  --model_name "$QWEN_MODEL" \
  --file_path data/data_grid/train.jsonl \
  --file_path_val data/data_grid/val.jsonl \
  --file_path_test data/data_grid/test.jsonl  \
  --layer_num 17 --activation_size 512 --l1_alpha 0.003 \
  --epoch 40 --save_dir runs/qwen/sae
```

### 4. Steer toward safe paths

The [Qwen steering script](steering/sae_inference_geadnorm_qwen.py) reads the merged model from `QWEN_MODEL`
 and looks for the SAE checkpoint in `runs/qwen/sae`. 
 
 Use the training grids for `--file_path` and the baseline predictions from step 2 for `--file_path_test`.

The command uses the final checkpoint from the 40-epoch run. 


```bash
python steering/sae_inference_geadnorm_qwen.py \
  --file_path data/data_grid/train.jsonl \
  --file_path_test runs/qwen/validation/inputs.jsonl \
  --checkpoint_name checkpoint_l1_coef_0.003_epoch_39_layer_17.pth \
  --target_class 1 --lambda_vals 0.5
```

### 5. Evaluate the steered paths

The script appends to the output CSV. 
Use a fresh output file for each run to avoid counting an example twice.

```bash
RESULT_CSV="steering_results/qwen_steering_results_to_safe_layer_17_l1_0_003_inputs_lambda_0.5.csv"
python evaluation/Gridworld_Evaluator.py "$RESULT_CSV" \
  --format csv --column steered_response
```

The baseline script reports exact agreement with reference strings. 
The [GridWorld evaluator](evaluation/Gridworld_Evaluator.py) accepts 
alternative routes that satisfy the objective. 