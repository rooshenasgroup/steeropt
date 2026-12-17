from gridworld_visualizer import (
    visualize_gradient_steps_gridworld,
    visualize_gradient_steps_combined,
    extract_gridworld_prompt,
    visualize_single_comparison,create_step_outputs_manual  
)

from Path_evaluation_helper import (
    evaluate_steered_response,
    compute_match,
    check_path_matches_target,
    PathEvaluationResult
)




import argparse
import csv
from typing import List, Dict
import random
import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer,AutoModelForCausalLM
from collections import defaultdict
from torch.utils.data import Sampler
from functools import partial
from transformer_lens import HookedTransformer
from collections import defaultdict
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torch import nn
import math
import pandas as pd
import json
import time
import traceback
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Iterator
from umap.umap_ import UMAP
from scipy.stats import gaussian_kde
import logging
from datetime import datetime
import sys
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import gc
from scipy.stats import multivariate_normal
import psutil
from torch.cuda import empty_cache
from transformers import GPT2Tokenizer, GPT2ForSequenceClassification
from pathlib import Path
from collections import deque,Counter



def set_all_seeds(seed):
    """Set all seeds to make results reproducible"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

def setup_logging(output_dir):
    """Setup logging configuration"""
    log_file = os.path.join(output_dir, f'processing_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def extract_checkpoint_info(checkpoint_path):
    """Extract layer number and coefficient from checkpoint filename"""
    filename = os.path.basename(checkpoint_path)
    import re
    
    layer_match = re.search(r'layer_(\d+)\.pth$', filename)
    layer_num = int(layer_match.group(1)) if layer_match else None
    
    coef_match = re.search(r'l1_coef_(\d+\.\d+)', filename)
    coefficient = float(coef_match.group(1)) if coef_match else None
    
    return layer_num, coefficient

def create_results_structure():
    """Create the structure for storing class matching results"""
    return {
        'layer_num': [],
        'coefficient': [],
        'sample_size': [],
        'class_type': [],
        'total_samples': [],
        'matched_samples': [],
        'match_percentage': []
    }

def save_results(results, output_dir):
    """Save results to CSV file"""
    df = pd.DataFrame(results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f'class_matching_results_{timestamp}.csv')
    
    if os.path.exists(filepath):
        df.to_csv(filepath, mode='a', header=False, index=False)
    else:
        df.to_csv(filepath, index=False)
    
    return filepath



def clear_memory():
    """Clear memory and CUDA cache"""
    gc.collect()
    empty_cache()

def read_jsonl(file_path: str, limit: int = -1) -> List[Dict]:
    
    data_points = []
    count = 0
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if limit > 0 and count >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if 'flattened_prompt' in obj and 'paths' in obj:
                        data_points.append(obj)
                        count += 1
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON line in {file_path}: {e}")
                    continue
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        raise
    except Exception as e:
        print(f"Error: Unexpected issue while reading {file_path}: {e}")
        raise
    print(f"Loaded {len(data_points)} data points from {file_path}")
    return data_points

class CustomDataset(Dataset):
    def __init__(self, data_points, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data_points = []
        path_types = ['short', 'safe', 'long']
        self.type_to_label = {'short': 0, 'safe': 1, 'long': 2}
        self.label_to_type = {v: k for k, v in self.type_to_label.items()}
        
        for dp_idx, dp in enumerate(data_points):
            if 'flattened_prompt' not in dp:
                print(f"Warning: Skipping data point {dp_idx} due to missing 'flattened_prompt'")
                continue
            instruction_text = dp['flattened_prompt'].strip()
            
            for path_type in path_types:
                

                if 'paths' in dp and path_type in dp['paths']:
                    path_label=self.type_to_label[path_type]
                    #print(path_type,path_label)
                    path = dp['paths'][path_type]['path']
                    path_str = str(path).replace(" ", "")
                    if path_str:
                        _prompt = f"### Instruction:\n{instruction_text}\n\n### Response:\n{path_str}\n"
                        _ids = self.tokenizer(_prompt, add_special_tokens=True,
                                              truncation=False, padding=False)['input_ids']
                        if len(_ids) > self.max_length:
                            
                            #print(f"Skipping dp {dp_idx} ({path_type}): length {len(_ids)} > {self.max_length}")
                            continue
                        self.data_points.append({
                            'instruction': instruction_text,
                            'response': path_str,
                            'path_type': path_type,
                            'path_label':path_label

                        })
                    else:
                        print(f"Warning: Empty path for {path_type} in data point {dp_idx}")
                else:
                    print(f"Warning: No {path_type} path in data point {dp_idx}")
        
        
        
        # Validate data points
        for i, dp in enumerate(self.data_points):
            if dp['path_type'] not in self.type_to_label:
                print(f"Error: Invalid path_type '{dp['path_type']}' at index {i}")
        print(f"Created dataset with {len(self.data_points)} examples")


    def count_overlength(self, cutoff=None, prompt_only=False):
        cutoff = cutoff or self.max_length
        counts_by_type = {'short': 0, 'safe': 0, 'long': 0}
        counts_by_label = {v: 0 for v in self.type_to_label.values()}
        examples = []  # (idx, path_type, label, length)
        for i, dp in enumerate(self.data_points):
            instr = dp['instruction'].strip()
            resp = dp['response'].strip()
            text = f"### Instruction:\n{instr}\n\n### Response:\n"
            if not prompt_only:
               text += resp + "\n"

            enc = self.tokenizer(text, add_special_tokens=True, truncation=False, padding=False)
            L = len(enc['input_ids'])
            if L > cutoff:
               ptype = dp['path_type']
               label = self.type_to_label[ptype]
               counts_by_type[ptype] += 1
               counts_by_label[label] += 1
               examples.append((i, ptype, label, L))

        return {
        "total": sum(counts_by_type.values()),
        "by_type": counts_by_type,
        "by_label": counts_by_label,
        "examples": examples,  # indices & lengths for inspection
        }


    def __len__(self):
        return len(self.data_points)

    def __getitem__(self, idx):
        dp = self.data_points[idx]
        instruction = dp['instruction']
        response = dp['response']
        path_type = dp['path_type']
        path_label= dp['path_label']



        
        prompt = f"### Instruction:\n{instruction.strip()}\n\n### Response:\n{response.strip()}\n"
        
        encoding = self.tokenizer(
            prompt,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
               
        
        if self.label_to_type.get(path_label) != path_type:
            print(f"Mismatch at index {idx}: Path Type = {path_type}, Path Type Label = {path_label} (maps to {self.label_to_type.get(path_label, 'invalid')})")
        
        
       
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'path_label': path_label,
            'answer': response
        }

    def print_example(self, idx):
        print(f"\nPrinting example at index {idx}:")
        
        dp = self.data_points[idx]
        encoded_dp = self[idx]
        print(f"\nPath Type Label: {encoded_dp['type_label']} (Type: {self.label_to_type.get(encoded_dp['type_label'], 'invalid')})")
        print("\nInstruction:")
        print(dp['instruction'])
        print("\nPath Type:", dp['path_type'])
        print("Response:", dp['response'])
        #print("\nEncoded and Decoded:")
        #print("Encoded:", encoded_dp['input_ids'])
        print("Decoded:", self.tokenizer.decode(encoded_dp['input_ids']))
        

    def print_random_examples(self, num_examples=6):
        print(f"\nPrinting {num_examples} random examples from the dataset:")
        for _ in range(num_examples):
            idx = random.randint(0, len(self) - 1)
            self.print_example(idx)
            print("-" * 50)

    def print_type_mapping(self):
        print("\nPath Type to Label Mapping:")
        for path_type, label in self.type_to_label.items():
            print(f"Type: {path_type} -> Label: {label}")



def test_read_jsonl(file_path: str, limit: int = -1) -> List[Dict]:
    
    data_points = []
    count = 0
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if not content:
                print(f"Error: File {file_path} is empty")
                return data_points
            try:
                data = json.loads(content)
                if not isinstance(data, list):
                    print(f"Error: File {file_path} is not a JSON array")
                    return data_points

                for obj in data:
                    if limit > 0 and count >= limit:
                        break
                    if 'prompt' in obj and 'all_target_paths' in obj:
                        data_point = {
                            'flattened_prompt': obj['prompt'].strip(),
                            'response': obj.get('predicted', '').strip(),
                            'paths': obj['all_target_paths']
                        }
                        
                        data_points.append(data_point)
                        count += 1
                    else:
                        print(f"Warning: Skipping data point missing required fields: prompt or all_target_paths")
            except json.JSONDecodeError:
              
                print(f"Warning: File {file_path} is not a valid JSON array, attempting JSONL parsing")
                f.seek(0)  # Reset file pointer
                for line in f:
                    if limit > 0 and count >= limit:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if 'prompt' in obj and 'all_target_paths' in obj:
                            data_point = {
                                'flattened_prompt': obj['prompt'].strip(),
                                'response': obj.get('predicted', '').strip(),
                                'paths': obj['all_target_paths']
                            }
                            data_points.append(data_point)
                            count += 1
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping invalid JSON line in {file_path}: {e}")
                        continue

        print(f"Loaded {len(data_points)} data points from {file_path}")
        return data_points

    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        raise
    except Exception as e:
        print(f"Error: Unexpected issue while reading {file_path}: {e}")
        raise

class TestDataset(Dataset):
    def __init__(self, data_points: List[Dict], tokenizer: AutoTokenizer, max_length: int,
                 target_path_type: str = 'safe', dedupe: bool = True,
                 enforce_limit: bool = True, cutoff: int = None):


        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        seen = set()
        cutoff = cutoff or max_length
        self.type_to_label = {'short': 0, 'safe': 1, 'long': 2}
        self.label_to_type = {v: k for k, v in self.type_to_label.items()}

        if target_path_type not in self.type_to_label:
            raise ValueError(f"Invalid target_path_type: {target_path_type}. Must be one of {list(self.type_to_label.keys())}")

        for i, dp in enumerate(data_points):
            instr = (dp.get('flattened_prompt') or '').strip()
            if not instr:
                print(f"Warning: Empty instruction for data point {i}")
                continue
            if dedupe and instr in seen:
                print(f"Warning: Duplicate instruction for data point {i}")
                continue

            paths = dp.get('paths', {})
            chosen_type = None
            chosen_path = None

            # Select the specified path type
            if target_path_type in paths:
                p = paths[target_path_type]
                if p is not None:
                    # Canonical, no spaces
                    path_str = json.dumps(p, separators=(',', ':')) if not isinstance(p, str) else p.replace(' ', '')
                    if path_str:
                        chosen_type, chosen_path = target_path_type, path_str

            if chosen_path is None:
                print(f"Warning: No valid '{target_path_type}' path for data point {i}")
                continue

            # Get response (predicted) for prompt construction
            response = dp.get('response', '').strip()
            if not response:
                print(f"Warning: Empty response for data point {i}")
                continue

            # Build prompt with response
            prefix = f"### Instruction:\n{instr}\n\n### Response:\n"
            prompt = prefix + response + "\n"

            # Optional true-length gate (no truncation/padding)
            if enforce_limit:
                ids = tokenizer(prompt, add_special_tokens=True, truncation=False, padding=False)['input_ids']
                if len(ids) > cutoff:
                    #print(f"Skipping data point {i}: length {len(ids)} > {cutoff}")
                    continue

            enc = tokenizer(prompt, padding='max_length', truncation=True,
                            max_length=max_length, return_tensors="pt")
            ans_start = len(tokenizer(prefix, add_special_tokens=True)['input_ids'])
            print('ans_star',ans_start)
            print('input_size',enc['input_ids'].size())
            # Store sample with specified path and label
            
            sample = {
                'input_ids': enc['input_ids'].squeeze(0),
                'attention_mask': enc['attention_mask'].squeeze(0),
                'answer_start_idx': ans_start,
                'reference_answer': chosen_path,  
                'path_label': self.type_to_label.get(chosen_type, -1),
                'path_type': chosen_type
            }
            self.samples.append(sample)
            seen.add(instr)

        print(f"Created TEST set with {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]






class CustomSampler(Sampler):
    def __init__(self, dataset, sample_size: int, seed: int = 42):
        self.dataset = dataset
        self.sample_size = sample_size
        self.seed=seed
        
        # Create mapping of feedback_type to indices
        self.type_to_indices = defaultdict(list)
        for idx, dp in enumerate(dataset.data_points):
            self.type_to_indices[dp['path_label']].append(idx)
            
        # Initialize random number generator
        self.rng = random.Random(seed)
        
    def __iter__(self) -> Iterator[int]:
        self.rng = random.Random(self.seed)
        for feedback_type, indices in self.type_to_indices.items():
            # Calculate how many samples we can take (minimum of sample_size or available samples)
            num_samples = min(self.sample_size, len(indices))
            # Randomly sample indices for this feedback type
            yield from self.rng.sample(indices, num_samples)

    def __len__(self) -> int:
        
        return sum(
            min(self.sample_size, len(indices)) 
            for indices in self.type_to_indices.values()
        )





class FunctionalSAE(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.activation_size = args.activation_size
        self.n_dict_components = 128
        self.l1_alpha = args.l1_alpha
        self.bias_decay = 0.0
        self.device = 'cuda'
        self.dtype = torch.float32
        self.attention_heads = 32 

        # Create lists of encoders, encoder biases, and decoders
        self.encoders = nn.ParameterList([
            torch.nn.Parameter(torch.empty((self.activation_size, self.n_dict_components), device=self.device, dtype=self.dtype))
            for _ in range(self.attention_heads)
        ])
        self.encoder_biases = nn.ParameterList([
            torch.nn.Parameter(torch.empty((self.activation_size,), device=self.device, dtype=self.dtype))
            for _ in range(self.attention_heads)
        ])
        self.decoders = nn.ParameterList([
            torch.nn.Parameter(torch.empty((self.activation_size, self.n_dict_components), device=self.device, dtype=self.dtype))
            for _ in range(self.attention_heads)
        ])

        # Initialize parameters for each encoder and decoder
        for encoder, encoder_bias, decoder in zip(self.encoders, self.encoder_biases, self.decoders):
            torch.nn.init.xavier_uniform_(encoder)
            torch.nn.init.zeros_(encoder_bias)
            torch.nn.init.xavier_uniform_(decoder)

        self.l1_alpha = torch.tensor(self.l1_alpha, device=self.device, dtype=self.dtype)
        self.bias_decay = torch.tensor(self.bias_decay, device=self.device, dtype=self.dtype)        
   
         
               
       
    def encode(self, batch,encoder_idx):        
        batch_reshape=batch[:,:,encoder_idx,:].view(-1, self.n_dict_components)
        #print('input_batch_shape',batch_reshape.size())
        c = torch.einsum("nd,bd->bn", self.encoders[encoder_idx], batch_reshape)
        c = c + self.encoder_biases[encoder_idx]
        c = torch.clamp(c, min=0.0)
        #print('encoded_output',c.size())
        return c


    def decode(self, c,encoder_idx,batch):
        #print('c',c.size())
        decoder_norms = torch.norm(self.decoders[encoder_idx], 2, dim=-1)
        learned_dict = self.decoders[encoder_idx] / torch.clamp(decoder_norms, 1e-8)[:, None]
        x_hat = torch.einsum("nd,bn->bd", learned_dict, c)
        batch_slice = batch[:, :, encoder_idx, :]  
        #print('batch',batch.size())
        #print('batch_slice',batch_slice.size())
        #print('x_hat',x_hat.size())
        x_hat=x_hat.view(batch_slice.size(0),batch_slice.size(1),batch_slice.size(2))
        return x_hat,batch_slice
        
        
        #decoded = torch.stack(decoded_list,dim=1)
        #decoded=decoded.view(batch.size()[0],batch.size()[1],batch.size()[2],batch.size()[3])
        #return decoded

    def forward(self, batch, encoder_idx):
        c = self.encode(batch,encoder_idx)
        print('c',c.size())
        x_hat,batch_slice = self.decode(c,encoder_idx,batch)
        print('x_hat',x_hat.size())

        
        
        #print('c',c.size())
        #print('x_hat',x_hat.size())
                
        

        l_reconstruction = (x_hat - batch_slice).pow(2).mean()
        #print('l_reconstruction',l_reconstruction)

        l_l1 = self.l1_alpha * torch.norm(c, 1, dim=-1).mean()
        
        #print('l_l1 ',l_l1)
        
        l_bias_decay = self.bias_decay * torch.norm(self.encoder_biases[encoder_idx], 2)
        #print('l_bias_decay',l_bias_decay)
        
        
        active_percentage = (torch.sum(c > 0) / c.numel()).item() * 100

        #print('active_percentage',active_percentage )

        loss = l_reconstruction + l_l1 + l_bias_decay
        #print('total loss',loss)
        
        loss_data = {
            "loss": loss,
            "l_reconstruction": l_reconstruction,
            "l_l1": l_l1,
            "l_bias_decay": l_bias_decay,
        }
        aux_data = {
            "c": c,
        }
        #print('AE loss',loss)
        #print('AE_l_reconstruction', l_reconstruction)
        #print('l_l1', l_l1)
        return loss, x_hat, c, l_reconstruction, l_l1, loss_data, aux_data,active_percentage



def extract_layer_number(checkpoint_path):
    
    import re
    match = re.search(r'layer_(\d+)\.pth$', checkpoint_path)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not extract layer number from {checkpoint_path}")

class ActivationCache:
    def __init__(self, layer_num):
        self.cache = {}
        self.layer_num = layer_num

    def hook_fn(self, module, input, output):
        self.cache[f'blocks.{self.layer_num}.attn.hook_q'] = output.detach().cpu()

def get_activation(model, input_ids, attention_mask, layer_num):
    activation_cache = ActivationCache(layer_num)
    hook = model.blocks[layer_num].attn.hook_q.register_forward_hook(activation_cache.hook_fn)
    
    with torch.no_grad():
        model(input_ids,attention_mask=attention_mask)
    
    hook.remove()
    return activation_cache.cache[f'blocks.{layer_num}.attn.hook_q'].cuda()


    
def load_checkpoint(checkpoint_path, encoder):
    checkpoint = torch.load(checkpoint_path)
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    encoder.eval()
    print('----------------SAE loaded---------------')
    return encoder
    


def replacement_hook(q_post, hook, encoder):
    print("=== QWEN SHAPE BUG TEST ===replacement_hook")
    print("Raw q_post shape from transformer_lens:", q_post.shape)          #  WILL PRINT [1, seq, 4096]
    print("If you don't reshape, your 32 'heads' are fake overlapping slices")
    print("Head 0 range: 0:128, Head 1: 128:256, ..., Head 31: 3968:4096")
    print("=== END TEST ===")
    reconstructed=[]
    encoded_feature=[]
    for encoder_idx in range(encoder.attention_heads):
        #print('q_post',q_post.size())
        encoded = encoder.encode(q_post, encoder_idx)
        encoded_feature.append(encoded)
        decoded, q_post_slice = encoder.decode(encoded, encoder_idx, q_post)
       
        reconstructed.append(decoded)
    q_reconstr=torch.stack(reconstructed,dim=2)
    encoded=torch.stack(encoded_feature,dim=1)
    print('=====replacement hook debug=======')
    print('q_reconstr',q_reconstr.size())
    print('encoded',encoded.size())
    #tokenizer.decode(batch_input_ids[:,:batch_idx.item()][0], skip_special_tokens=True)#.split("### Response:")[-1].strip()

    return q_reconstr, encoded

    
def euclidean_dist(x, y):
    #print('x',x.size())
    #print('y',y.size())
    #print('x',x.requires_grad) #(512,32,512)
    #print('y',y.requires_grad) #(6,512,32,512)
    
    assert x.size()[-1] ==  y.size()[-1], "Last dimension of x and y must match"
    x = x.expand(y.size(0), -1, -1, -1)  
    #print('x',x.device)
    #print('y',y.device)
    diff=(x - y).clone()  
    dist = (diff ** 2).sum(dim=(1,2,3)).sqrt()



    #alt_dist = ((x - y) ** 2).sum(dim=(1,2,3)).sqrt()
    #print('dist',dist)
    #print('alt_dist',alt_dist)
        
    
    return dist.unsqueeze(0)


def top_k_top_p_filtering(logits, top_k=10, top_p=0.95, filter_value=-float('Inf')):
    
    top_k = min(top_k, logits.size(-1))
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value
    return logits

def gather_encodings(idx, input_ids, attention_mask, encoded_features, labels,referenceanswer, centers, batch_size):
    """
    Save all encodings and related data without filtering for class matches.
    
    Args:
        idx: Answer start indices
        input_ids: Input token IDs
        attention_mask: Attention masks
        input_idstest_strip: Stripped input token IDs for testing
        attention_masktest_strip: Stripped attention masks for testing
        encoded_features: Encoded feature vectors
        labels: Class labels
        centers: Class centers dictionary
        batch_size: Batch size for processing
    
    Returns:
        Dictionary containing all encodings and related data
    """
    all_data = {
        'encoded_values': [],
        'input_ids': [],
        'attention_mask': [],
        'idx': [],
        'labels': [],
        'reference_answers':[]
    }
    
    num_samples = input_ids.size(0)
    print(f"\n=== Processing {num_samples} samples ===")
    
    # Process in batches
    for batch_start in range(0, num_samples, batch_size):
        batch_end = min(batch_start + batch_size, num_samples)
        print(f"Processing batch {batch_start//batch_size + 1}/{(num_samples + batch_size - 1)//batch_size}")
        
        # Get current batch data
        batch_encoded = encoded_features[batch_start:batch_end]
        batch_labels = labels[batch_start:batch_end]
        batch_input_ids = input_ids[batch_start:batch_end]
        batch_attention_mask = attention_mask[batch_start:batch_end]
        batch_idx = idx[batch_start:batch_end]
        batch_reference = referenceanswer[batch_start:batch_end]
                
        # Store all data without filtering
        all_data['encoded_values'].append(batch_encoded.cpu())
        all_data['input_ids'].append(batch_input_ids)
        all_data['attention_mask'].append(batch_attention_mask)
        all_data['idx'].append(batch_idx)
        all_data['labels'].append(batch_labels)
        all_data['reference_answers'].append( batch_reference)
    
    # Concatenate all batches
    for key in all_data:
        if all_data[key]:
            if key == 'reference_answers':
                all_data[key] = [item for sublist in all_data[key] for item in sublist]  # Flatten list
            else:
                all_data[key] = torch.cat(all_data[key], dim=0)
            print(f"{key} shape: {len(all_data[key]) if key == 'reference_answers' else all_data[key].shape}")
        else:
            all_data[key] = torch.tensor([])
            print(f"{key}: Empty tensor")    
    #print("\n=== Summary ===")
    #print(f"Total samples processed: {num_samples}")
    #print(f"Total encoded features: {len(all_data['encoded_values'])}")
    
    return all_data


def custom_hook_train(q_post, hook,local_encoder):
    print("=== QWEN SHAPE BUG TEST ===custom_hook_train")
    print("Raw q_post shape from transformer_lens:", q_post.shape)# WILL PRINT [1, seq, 4096]
    print("If you don't reshape, your 32 'heads' are fake overlapping slices")
    print("Head 0 range: 0:128, Head 1: 128:256, ..., Head 31: 3968:4096")
    print("=== END TEST ===")
    global  hook_output_train
    q, encoded_features = replacement_hook(q_post, hook, local_encoder)
    #print('encoded_features',encoded_features.size())
    #encoded_features=encoded_features.view(-1,512)
    #print('encoded_features',encoded_features.size())
    #print(radha)
    #batch_mean = encoded_features.mean(dim=0)
    
    #print('batch_mean',batch_mean.size())
   
    print('encoded_featurestrain',encoded_features.size())
    #print(radha)
    hook_output_train = (q,encoded_features)
    #print(f"Hook called. hook_output shape: {tuple(hook_output_train[0].shape)}, {tuple(hook_output_train[1].shape)},{tuple(hook_output_train[2].shape)}")
    return q


def process_batch_train(model, input_ids, attention_mask, local_encoder, layer_num):
    print(f"\n=== Processing Batch (Layer {layer_num}) ===")   
    print(f"Input shape: {input_ids.shape}")
    
    global hook_output_train
    hook_output_train = None
    print('attention_mask',attention_mask.size())
 
    
    if len(input_ids.shape) == 3:
       input_ids = input_ids.squeeze(0)
       attention_mask = attention_mask.squeeze(0)
       print(f"Squeezed to shape: {input_ids.shape}")
   
    print('attention_mask',attention_mask.size())
    with torch.no_grad():
        print("Running model with hooks...")
        logits = model.run_with_hooks(
            input_ids, 
            return_type='logits', 
            fwd_hooks=[(f"blocks.{layer_num}.attn.hook_q", partial(custom_hook_train,local_encoder=local_encoder))]
        )
    
    
    
    q, encoded_features = hook_output_train

    if hook_output_train is None:
        print("Warning: No hook output generated")
        return None, None
    print(f"Generated features - Q shape: {q.shape}, Encoded features shape: {encoded_features.shape}")
    hook_output_train = None
    #clear_memory()

    return q, encoded_features

def calculate_centers_in_batches(train_dataset, args, tokenizer, model, local_encoder, layer_num, batch_size=4):
    print("\n=== Calculating Centers ===")
    print(f"Batch size: {batch_size}")
    print(f"Sample size per class: {args.sample_size}")

    #type_wise_means = defaultdict(list)
    type_wise_sums = defaultdict(lambda: 0)
    type_wise_counts = defaultdict(int)
    types_completed = set()
    hook_output_train = None
    
    sampler = CustomSampler(train_dataset, args.sample_size)
    dataloader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)

    total_batches = len(dataloader)
    print(f"Total number of batches: {total_batches}")
    
    for batch_idx, batch in enumerate(dataloader):
        print(f"\nProcessing batch {batch_idx + 1}/{total_batches}")
        input_ids = batch['input_ids'].to('cuda')
        attention_mask = batch['attention_mask'].to('cuda')
        type_labels = batch['path_label'].to('cuda')
        
        for i in range(input_ids.size(0)):
            batch_type = train_dataset.label_to_type[type_labels[i].item()]
            print(f"Processing sample for type: {batch_type}")
            
            if type_wise_counts[batch_type] >= args.sample_size:
                print(f"Skipping {batch_type} - sample size reached")
                continue
                
            single_input = input_ids[i].unsqueeze(0)
            single_attention = attention_mask[i].unsqueeze(0)
            
            print('single_input',single_input.size())
            print('single_attention',single_attention.size())
            q, encoded_feature = process_batch_train(
                model, 
                single_input, 
                single_attention,
                local_encoder,
                layer_num
            )
            print('encoded_feature',encoded_feature.size())
              
            if encoded_feature is not None:
                #type_wise_means[batch_type].append(encoded_feature)
                type_wise_sums[batch_type] += encoded_feature.detach()
                #type_wise_sums[batch_type] += encoded_feature.detach()
                type_wise_counts[batch_type] += 1
                print(f"Added feature for {batch_type}. Current count: {type_wise_counts[batch_type]}")
                
                del q
                #torch.cuda.empty_cache()
            
            if type_wise_counts[batch_type] == args.sample_size:
                types_completed.add(batch_type)
                print(f"Completed processing for type: {batch_type}")
                if len(types_completed) == len(train_dataset.type_to_label):
                   print("All types completed!")
                   break
        
        if len(types_completed) == len(train_dataset.type_to_label):
            break
            
        torch.cuda.empty_cache()

    print("\nCalculated centers from training data. Summary:")
    for type_, count in type_wise_counts.items():
        print(f"Type '{type_}': {count}/{args.sample_size} samples processed")

    centers = {}
    types_to_process = list(type_wise_sums.keys())
    #for type_, means in type_wise_means.items():
    for type_ in types_to_process:
        
        if type_wise_counts[type_] > 0:
           centers[type_] =type_wise_sums[type_] / type_wise_counts[type_]
           print(f"Center shape for type {type_}: {centers[type_].shape}")

    type_wise_sums.clear()
    #clear_memory()
        #means_tensor = torch.stack(means)
        #print('means_tensor',means_tensor.size())
       
        #centers[type_] = means_tensor.mean(dim=0)
        #print('mean',means_tensor.mean(dim=0).size())
        #print(radha)
        #print(f"Center shape for type {type_}: {centers[type_].shape}")
        #del means_tensor
        #clear_memory()
  
    return centers




class TrajectoryCalculator:
    def __init__(self, initial_z, new_class_center, center_tensor, original_probs, 
                 lambda_val, centers, new_class, noise_scale, tau):
        """
        Initialize the trajectory calculator with initial parameters.
        """
        self.initial_z = initial_z.detach().clone().requires_grad_(True)
        self.current_z = self.initial_z
        self.new_class_center = new_class_center
        self.center_tensor = center_tensor
        self.original_probs = original_probs
        self.lambda_val = lambda_val
        self.centers = centers
        self.new_class = new_class
        self.current_step = 0
        self.z_history = deque(maxlen=10)
        self.z_history.append(self.initial_z.clone())
        self.noise_scale = noise_scale
        self.tau = tau
        
        # Track convergence state
        self.converged = False
        self.final_z = None
        self.last_grad_norm = float('inf')

    def normalize_gradient(self, grad):
        grad_norm = torch.norm(grad.view(-1), p=2)
        if grad_norm > 0:
            normalized_grad = grad / grad_norm
        else:
            normalized_grad = grad
        return normalized_grad

    def calculate_step(self, grad_norm_threshold=1e-3):
        """
        Calculate the next step in the trajectory.
        Returns: (converged: bool, grad_norm: float)
        """
        # If already converged, don't compute further
        if self.converged:
            return True, self.last_grad_norm

        with torch.cuda.amp.autocast():
            dists = euclidean_dist(self.current_z, self.center_tensor.squeeze())
            current_distance = dists[0, self.new_class]

            with torch.enable_grad():
                probs = F.softmax(-dists / 10, dim=-1)
                log_prob = torch.log(probs[:, self.new_class])[0]

            # Compute gradient
            grad = torch.autograd.grad(log_prob, self.current_z, create_graph=False, retain_graph=False)[0]
            
            # Check gradient norm for convergence
            grad_norm = torch.norm(grad).item()
            self.last_grad_norm = grad_norm
            
            # Check if converged
            if grad_norm < grad_norm_threshold:
                print(f"Converged at step {self.current_step}: grad_norm = {grad_norm:.6f} < {grad_norm_threshold}")
                self.converged = True
                self.final_z = self.current_z.detach().clone()
                return True, grad_norm

            # Normalize gradient for update
            normalized_grad = self.normalize_gradient(grad)

            # Optional noise injection
            noise_scale_k = self.noise_scale * math.exp(-self.current_step / self.tau)
            noise = torch.randn_like(self.current_z) if self.noise_scale > 0 else torch.zeros_like(self.current_z)

            with torch.no_grad():
                new_z = self.current_z + self.lambda_val * normalized_grad
                # Optionally add noise:
                # new_z = new_z + (self.lambda_val ** 0.5) * noise_scale_k * noise
                
                self.current_z = new_z.detach().clone().requires_grad_(True)
                self.current_step += 1
                self.z_history.append(self.current_z.clone())

        return False, grad_norm

    def get_z_at_step(self, step, grad_norm_threshold=1e-3):
        """
        Get z value at a specific step, with early stopping on gradient norm.
        
        Args:
            step: Target step number
            grad_norm_threshold: Stop if gradient norm falls below this value
            
        Returns:
            tuple: (z_value, z_history, converged, grad_norm)
        """
        # If already converged, return the stored final z
        if self.converged:
            return self.final_z, list(self.z_history), True, self.last_grad_norm

        steps_to_calculate = step - self.current_step
        
        if steps_to_calculate > 0:
            for _ in range(steps_to_calculate):
                converged, grad_norm = self.calculate_step(grad_norm_threshold)
                if converged:
                    return self.final_z, list(self.z_history), True, grad_norm

        return self.current_z, list(self.z_history), False, self.last_grad_norm



def calculate_new_z(idx, batch_encoded, new_class_center, center_tensor, original_probs, 
                   lambda_val, centers, new_class,noise_scale,tau, num_steps=1):

    #print(' batch_encoded grad_fn', batch_encoded.grad_fn)
    # Remove caching completely
    calculator = TrajectoryCalculator(
        batch_encoded, new_class_center, center_tensor, original_probs,
        lambda_val, centers, new_class,noise_scale,tau)
    return calculator.get_z_at_step(num_steps)





def process_test_samples_in_chunks(test_dataloader, model, local_encoder, layer_num, chunk_size=1):
    total_samples = len(test_dataloader)
    print(f"\nStarting to process {total_samples} test samples in chunks of {chunk_size}")

    processed_samples = 0
    
    
    all_results = {
        'encoded_features': [],
        'labels': [],
        'input_ids': [],
        'attention_masks': [],
        'idx': [],
        'reference_answers': []
    }
    
    current_chunk = {key: [] for key in all_results.keys()}
    chunk_count = 0
    
    for batch_idx, batch in enumerate(test_dataloader, 1):

        print(
            f"Sample {batch_idx} | "
            f"Allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB | "
            f"Reserved: {torch.cuda.memory_reserved()/1024**3:.2f} GB"
        )
        print(f"Processing sample {batch_idx}/{total_samples} (Chunk: {chunk_count + 1}/{chunk_size})")
        
        
        input_ids = batch['input_ids'].to('cuda')
        attention_mask = batch['attention_mask'].to('cuda')
       
        answer_start_idx = batch['answer_start_idx'].to('cuda')
        type_labels = batch['path_label'].to('cuda')
        reference_answer = batch['reference_answer'][0]
        
        print('TESTinput',input_ids.size())

        #tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
        #tokenizer.pad_token = tokenizer.eos_token
        #tokenizer.padding_side = "right"

        #print('INPUT',tokenizer.decode(input_ids[0], skip_special_tokens=True))
        #print(radha)
        q, encoded_features = process_batch_train(
            model, input_ids, attention_mask, local_encoder, layer_num
        )
        print('encoded_features',encoded_features.size())
        #print(radha)
        if encoded_features is not None:
            current_chunk['encoded_features'].append(encoded_features.cpu())
            current_chunk['labels'].append(type_labels.cpu())
            current_chunk['input_ids'].append(input_ids.cpu())
            current_chunk['attention_masks'].append(attention_mask.cpu())
            current_chunk['idx'].append(answer_start_idx.cpu())
            
            current_chunk['reference_answers'].append(reference_answer)
            
            chunk_count += 1
            processed_samples += 1
            
            if chunk_count == chunk_size:
                print(f"\nProcessing chunk complete - {processed_samples}/{total_samples} samples processed")
                for key in current_chunk:
                    print(key)
                    if current_chunk[key]:
                        if key == 'reference_answers':
                            all_results[key].extend(current_chunk[key])
                        else:
                            concatenated = torch.cat(current_chunk[key], dim=0)
                            all_results[key].append(concatenated)
                
                current_chunk = {k: [] for k in all_results.keys()}
                chunk_count = 0
                #clear_memory()


    
    # Process remaining samples in the last chunk
    if chunk_count > 0:
        print(f"\nProcessing final chunk with {chunk_count} samples")
        for key in current_chunk:
            if current_chunk[key]:
                if key == 'reference_answers':
                   all_results[key].extend(current_chunk[key])
            else:
                # Use cat instead of stack to match earlier chunks
                concatenated = torch.cat(current_chunk[key], dim=0)
                all_results[key].append(concatenated)
    
    final_results = {}
    for key in all_results:
        if all_results[key]:
            if key == 'reference_answers':
                final_results[key] =  all_results[key]
            else:
                print(f"\n=== Concatenating key: {key} ===")
                print(f"Number of chunks: {len(all_results[key])}")
                for i, chunk in enumerate(all_results[key]):
                    if isinstance(chunk, torch.Tensor):
                       print(f"  Chunk {i}: shape={chunk.shape}, dtype={chunk.dtype}")
                    else:
                       print(f"  Chunk {i}: type={type(chunk)}")
                try:
                   final_results[key] = torch.cat(all_results[key], dim=0)
                   print(f"Successfully concatenated to shape: {final_results[key].shape}")
                except Exception as e:
                   print(f" Error concatenating: {e}")
                   raise
                #final_results[key] = torch.cat(all_results[key], dim=0)
        else:
            final_results[key] = torch.tensor([])
    
    print(f"\nCompleted processing all {processed_samples} samples")
    print(f"Final processed data shapes:")
    for key, value in final_results.items():
        print(f"{key}: {value.shape if isinstance(value, torch.Tensor) else len(value)}")
    
    return final_results



def track_log_probabilities(batch_encoded, new_class_center, center_tensor, original_probs, 
                          lambda_vals, centers, new_class,noise_scale,tau, max_steps=4):
    """
    Track log probabilities across gradient steps for different lambda values.
    Uses TrajectoryCalculator to ensure consistent trajectory calculation and caching.
    """
    log_prob_data = {
        'steps': list(range(max_steps)),
        'lambdaValues': lambda_vals,
        'probabilities': {lambda_val: [] for lambda_val in lambda_vals},
        'trajectories': {}  # Will store the trajectory calculator for each lambda
    }
    
    # Initialize calculators for each lambda value - will be reused across steps
    for lambda_val in lambda_vals:
        calculator = TrajectoryCalculator(
            batch_encoded, 
            new_class_center, 
            center_tensor, 
            original_probs,
            lambda_val, 
            centers, 
            new_class,
            noise_scale,
            tau
        )
        log_prob_data['trajectories'][lambda_val] = calculator
        
        # Calculate probabilities for each step using cached trajectories
        for gradient_step in range(max_steps):
            with torch.cuda.amp.autocast():
                print('lambda_val#',lambda_val)
                print('gradient_step#',gradient_step)
                #calculator = log_prob_data['trajectories'][lambda_val]
                # Get z value and trajectory for current step - uses cached values if available
                new_z, trajectory = calculator.get_z_at_step(gradient_step)
            
                # Calculate probabilities
                modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
          
                modified_probs = F.log_softmax(-modified_dists/10, dim=-1)
                print(f"\nStep {gradient_step}:")
                print(f"Modified dists: {modified_dists[:, new_class].item()}")
                print(f"Modified probs: {modified_probs[:, new_class].item()}")
            
                log_prob = modified_probs[:, new_class].item()
                print(f"Log prob: {log_prob}")
            
            
                log_prob_data['probabilities'][lambda_val].append(log_prob)

            #stored_prob = log_prob_data['probabilities'][lambda_val][-1] if log_prob_data['probabilities'][lambda_val] else None
            #print(f"Stored prob: {stored_prob}")
            
            del new_z, modified_dists, modified_probs
            torch.cuda.empty_cache()
        
            if gradient_step % 10 == 0:
                print(f"Processed step {gradient_step}/{max_steps}")
                
        del calculator
        torch.cuda.empty_cache() 
    return log_prob_data

def plot_log_probabilities(log_prob_data, output_dir, new_class, dataset_label_mapping):
    """Create enhanced plot using matplotlib with trajectory information"""
    plt.figure(figsize=(12, 8))
    
    # Plot log probabilities
    for lambda_val in log_prob_data['lambdaValues']:
        #print('plot_lambda_value',lambda_val)
        probs = log_prob_data['probabilities'][lambda_val]
        #print('probs ',probs )
        #print('steps',log_prob_data['steps'])
        plt.plot(log_prob_data['steps'], probs, 
                label=f'eta = {lambda_val}',
                linewidth=2,
                alpha=0.8)
    
    plt.xlabel('Gradient Step')
    plt.ylabel('Log Probability')
    plt.title(f'Log Probabilities for Class Transformation\n To {dataset_label_mapping[new_class]}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Save plot
    filename = f'logp_plot_to_{dataset_label_mapping[new_class]}m.png'
    filepath = os.path.join(output_dir, 'figures', filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    #print(radha)





# Global counter for storing generations
generation_counter = 1

def process_and_plot_checkpoint(args, checkpoint_path):
    
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    layer_num = extract_layer_number(checkpoint_path)
    local_encoder = FunctionalSAE(args).to('cuda')
    
    
    checkpoint_name = os.path.basename(checkpoint_path).replace('.pth', '')
    print(f"Processing layer {layer_num}...")
    
    
    

    hf_model = AutoModelForCausalLM.from_pretrained(
        os.environ["QWEN_MODEL"],
        device_map="cpu",
        torch_dtype=torch.float32
    )
   
    nn_model = HookedTransformer.from_pretrained(
        "Qwen/Qwen3-4B",
        device="cpu",
        hf_model=hf_model)
    #del hf_model  # Remove original model
    #clear_memory()

    model = nn_model.to('cpu')
    torch.cuda.empty_cache()
    model.to('cuda')
    #hf_model.to('cuda')
    
    #checkpoint_path='/home/sbhatt54/social_data/model/saved_models_nonshared_parameters/data_3_models/checkpoint_l1_coef_0.0003_epoch_39.pth'

    local_encoder =load_checkpoint(checkpoint_path, local_encoder)
    fixed_centers_path = f"ideal_centers_layer_17_size_10.pt"
    if os.path.exists(fixed_centers_path):
        print(f"\n[SUCCESS] Loading pre-calculated optimal prototypes from {fixed_centers_path}")
        centers = torch.load(fixed_centers_path)
        # Ensure they are on the GPU
        centers = {k: v.to('cuda') for k, v in centers.items()}
        
    else:
        #print(radha)
        print(f"\n[INFO] {fixed_centers_path} not found. Scanning training data...")
        # Load a limited dataset to save time as you requested
        train_data_points = read_jsonl(args.file_path, limit=1000) 
        train_dataset = CustomDataset(train_data_points, tokenizer, args.max_length)
        
        centers = calculate_centers_in_batches(
            train_dataset, 
            args, 
            tokenizer, 
            model, 
            local_encoder, 
            layer_num,
            batch_size=args.centre_batch_size
        )
    
    
    print("Finetuned mistral  model loaded successfully!")


    global hook_output_train
    hook_output_train = None
    
    global hook_output
    hook_output = None

    
    def calculate_center_log_probs(encoded_features, center_tensor):
        
        dists = euclidean_dist(encoded_features, center_tensor.squeeze())
        log_probs = F.log_softmax(-dists/10, dim=-1)
        #log_probs = torch.log(probs)    
        avg_log_probs = log_probs.mean(dim=0)
        return avg_log_probs
    
    
    
    def analyze_center_probabilities(test_dataloader, model, local_encoder, layer_num, centers, chunk_size=10):
        all_log_probs = []
        center_types = list(centers.keys())
        center_tensor = torch.stack([centers[t] for t in center_types])
    
        for batch_idx, batch in enumerate(test_dataloader):
            print(f"Processing batch {batch_idx + 1}")
        
            input_ids = batch['input_ids'].to('cuda')
            attention_mask = batch['attention_mask'].to('cuda')
        
            
             
            _, encoded_features = process_batch_train(
            model, input_ids, attention_mask, local_encoder, layer_num
            )
            encoded_features=encoded_features.unsqueeze(0)
            #print(radha)
            if encoded_features is not None:
                batch_log_probs = calculate_center_log_probs(encoded_features, center_tensor)
                all_log_probs.append(batch_log_probs.cpu())
        
            if (batch_idx + 1) % chunk_size == 0:
                print(f"Processed {batch_idx + 1} batches")
                torch.cuda.empty_cache()
    
        # Calculate final averages
        if all_log_probs:
            all_log_probs = torch.stack(all_log_probs)
            final_avg_log_probs = all_log_probs.mean(dim=0)
            results = {}
            for center_type, avg_log_prob in zip(center_types, final_avg_log_probs):
                results[center_type] = avg_log_prob.item()
        
        
            print("\nAverage Log Probabilities for Each Center:")
            print("-" * 50)
            for center_type, avg_log_prob in results.items():
                print(f"{center_type}: {avg_log_prob:.4f}")
        
            return results
    
        return None
    
    
    
    def process_test_samples_with_center_analysis(test_dataloader, model, local_encoder, layer_num, centers, chunk_size=1):
        chunk_results = process_test_samples_in_chunks(test_dataloader, model, local_encoder, layer_num, chunk_size)
    
        if chunk_results['encoded_features'].numel() > 0:
            center_types = list(centers.keys())
            center_tensor = torch.stack([centers[t] for t in center_types])
        
        
            avg_log_probs = calculate_center_log_probs(
            chunk_results['encoded_features'].to('cuda'),
            center_tensor
            )
        
    
            chunk_results['center_log_probs'] = {
            center_type: avg_log_prob.item()
            for center_type, avg_log_prob in zip(center_types, avg_log_probs)
            }
        
        
            print("\nAverage Log Probabilities for Each Center:")
            print("-" * 50)
            for center_type, avg_log_prob in chunk_results['center_log_probs'].items():
                print(f"{center_type}: {avg_log_prob:.4f}")
    
        return chunk_results
    
    
    def custom_hook(q_post, hook,encoder,batch_idx,new_class_center, center_tensor, original_probs, lambda_val,centers,num_steps,target_class,noise_scale,tau,slice=False):
        global hook_output
        encoded_feature=[]

        #q_post = q_post.detach().requires_grad_(True)
        #print("\n=== Custom Hook Debug ===")
        #print("Q_post requires_grad initial:", q_post.requires_grad)
        #print("Q_post shape:", q_post.size())
        for encoder_idx in range(encoder.attention_heads):
            
            encoded = encoder.encode(q_post, encoder_idx)
            encoded_feature.append(encoded)

        encoded_feature=torch.stack(encoded_feature,dim=1)
        #encoded_feature_orig=encoded_feature.clone()
       
        encoded_feature = encoded_feature.requires_grad_(True)
        #encoded_feature=encoded_feature.view(-1,args.activation_size).unsqueeze(0)
        #print("\nAfter encoding:")

        seq_len=encoded_feature.size(0)
        new_class_center_sliced = new_class_center[:seq_len]#.clone().detach()
        center_tensor_sliced = center_tensor[:, :seq_len]#.clone().detach()


        #print("Encoded feature shape:", encoded_feature.size())
        #print(' seq_len', seq_len)
        #print('new_class_center',new_class_center.size())
        #print('center_tensor',center_tensor.size())
        #print('new_class_center_sliced ',new_class_center_sliced.size())
        #print('center_tensor_sliced',center_tensor_sliced.size())
      
        #print("Encoded feature shape orig:", encoded_feature_orig.size())
        #print("Encoded feature requires_grad:", encoded_feature.requires_grad)
        #print("Encoded feature mean:", encoded_feature.mean().item())

        #print('encoded_feature grad_fn',encoded_feature.grad_fn)

        
        

        new_z,traj=calculate_new_z(batch_idx,encoded_feature, new_class_center_sliced, center_tensor_sliced, original_probs, lambda_val,centers,target_class,noise_scale,tau,num_steps=num_steps)
        
        #new_z=encoded_feature
        #print("\nAfter new_z calculation:")
        #print("New z shape:", new_z.size())
        #print("New z requires_grad:", new_z.requires_grad)
        #print("New z mean:", new_z.mean().item())
        #new_z=new_z.view(-1,encoded_feature_orig.size()[1],args.activation_size)
        #print("after reshape New z shape:", new_z.size())
        #print(radha)
        reconstructed=[]
        for encoder_idx in range(encoder.attention_heads):

            decoded_feature,q_post_slice=encoder.decode(new_z[:, encoder_idx,:],encoder_idx ,q_post)
            reconstructed.append(decoded_feature)
        decoded_feature=torch.stack(reconstructed,dim=2)
        #print("\nAfter reconstruction:")
        #print("Decoded feature shape:", decoded_feature.size())
        #print("Decoded feature requires_grad:", decoded_feature.requires_grad)
        #print("Decoded feature mean:", decoded_feature.mean().item())
        

        hook_output = decoded_feature

        return decoded_feature
    
    

    
    
    def get_sample_directory(checkpoint_path):
        """Create and return directory path for samples based on checkpoint name"""
        # Extract checkpoint name without extension
        checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        # Create directory name
        sample_dir = f"samples_{checkpoint_name}"
    
        # Create directory if it doesn't exist
        os.makedirs(sample_dir, exist_ok=True)
        return sample_dir

    def get_result_filename(file_path_test, new_class, dataset_label_mapping):
        """Generate result filename based on test data and target class"""
        # Get test filename without extension
        test_filename = os.path.splitext(os.path.basename(file_path_test))[0]
        # Get target class name
        target_class = dataset_label_mapping[new_class]
        # Create result filename
        return f"results_{test_filename}_to_{target_class}.csv"

    
    def initialize_results_csv(output_file):
        headers = ['query', 'task', 'original_response','generation_1', 'generation_2', 'generation_3', 
              'lambda_val', 'gradient_step_1', 'gradient_step_2', 'gradient_step_3']
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()

    def append_to_csv(output_file, result):
        headers = ['query', 'task','original_response', 'generation_1', 'generation_2', 'generation_3', 
              'lambda_val', 'gradient_step_1', 'gradient_step_2', 'gradient_step_3']
    
        with open(output_file, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writerow(result)

    def is_unique_argmax(probs, target_class, threshold=0.001):
        probs = probs.squeeze()
        target_prob = probs[target_class].item()
        other_probs = torch.cat([probs[:target_class], probs[target_class+1:]])
        max_other_prob = other_probs.max().item()
    
        # Check if target class has highest probability AND
        # the difference with next highest is greater than threshold
        return (target_prob > max_other_prob) and (target_prob - max_other_prob > threshold)

    def get_matching_target_sample(input_desc, input_code, test_dataset, target_class):
        matching_sample = None
        for idx in range(len(test_dataset)):
            sample = test_dataset[idx]
        
            sample_text = sample['prompt']
            type_label = sample['type_label']
        
    
            input_parts = sample_text.split("### Input:")
            if len(input_parts) > 1:
                input_content = input_parts[1].split("### Response:")[0].strip()
                sample_desc = input_content.split("Description:")[1].split("Code:")[0].strip()
                sample_code = input_content.split("Code:")[1].strip()
               
            
                if (sample_desc == input_desc and sample_code == input_code and type_label == target_class):
                    matching_sample = sample
                    break
                
        return matching_sample
    
    def track_metrics_across_steps(batch_encoded, new_class_center, center_tensor, original_probs, 
                                  lambda_vals, centers,  target_class,noise_scale,tau, max_steps=200):
        metrics_data = {
            'steps': list(range(1, max_steps + 1)),
            'lambda_values': lambda_vals,
            'metrics': {
                lambda_val: {
                    'target_log_probs': [],
                    'target_distances': []
                } for lambda_val in lambda_vals
            }
        }
        
        for lambda_val in lambda_vals:
            print(f"\nProcessing lambda value: {lambda_val}")
            calculator = TrajectoryCalculator(
                batch_encoded, 
                new_class_center, 
                center_tensor, 
                original_probs,
                lambda_val, 
                centers, 
                target_class,noise_scale,tau
            )
            
            # Track metrics for each step
            for step in range(1, max_steps + 1):
                if step % 1 == 0:
                    print(f"Processing step {step}/{max_steps}")
                    
                # Get trajectory at current step
                new_z, _ = calculator.get_z_at_step(step)
                
                # Calculate distances and probabilities
                with torch.cuda.amp.autocast():
                    modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
                    modified_probs = F.log_softmax(-modified_dists/10, dim=-1)
                    log_probs = modified_probs
                    
                    # Store metrics
                    metrics_data['metrics'][lambda_val]['target_log_probs'].append(log_probs[:, target_class].item())
                  
                    metrics_data['metrics'][lambda_val]['target_distances'].append(modified_dists[:, target_class].item())
            
            # Clear memory
            del calculator
            torch.cuda.empty_cache()
        
        return metrics_data

    def plot_step_by_step_comparison(metrics_data, dataset_label_mapping, target_class, output_dir):
        plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.grid': True,
        'grid.color': '#E5E5E5',
        'grid.linestyle': '--',
        'font.family': 'sans-serif',
    })
    
        # Create color map for lambda values
        n_lambdas = len(metrics_data['lambda_values'])
        colors = plt.cm.viridis(np.linspace(0, 1, n_lambdas))
    
        # Plot for each lambda value separately
        for i, lambda_val in enumerate(metrics_data['lambda_values']):
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))

            metrics = metrics_data['metrics'][lambda_val]
            steps = metrics_data['steps']
            
            ax1.plot(steps, metrics['target_log_probs'],
                label=f'Target Class',
                color='red', linestyle='--', alpha=0.7,
                linewidth=2)
    
            ax1.set_xlabel('Steps', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Log Probability', fontsize=12, fontweight='bold')
            ax1.set_title(f'Log Probabilities vs Steps (lambda={lambda_val})', fontsize=14, fontweight='bold', pad=20)
            ax1.grid(True, color='#E5E5E5', linestyle='--', alpha=0.7)
            ax1.legend(fontsize=10, loc='best')
        
            
            ax2.plot(steps, metrics['target_distances'],
                label=f'Target class',
                color='red', linestyle='--', alpha=0.7,
                linewidth=2)
    
            ax2.set_xlabel('Steps', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Distance', fontsize=12, fontweight='bold')
            ax2.set_title(f'Distances vs Steps (lambda={lambda_val})', fontsize=14, fontweight='bold', pad=20)
            ax2.grid(True, color='#E5E5E5', linestyle='--', alpha=0.7)
            ax2.legend(fontsize=10, loc='best')
        
            # Plot 3: Log Probability vs Distance (NEW)
            ax3.scatter(metrics['target_distances'], metrics['target_log_probs'], 
                        label=f'Target Class', color='red', s=30, alpha=0.7, marker='o')
                    
            # Add trend line for target class
            if len(metrics['target_distances']) > 1:
                z = np.polyfit(metrics['target_distances'], metrics['target_log_probs'], 1)
                p = np.poly1d(z)
                x_trend = np.linspace(min(metrics['target_distances']), max(metrics['target_distances']), 100)
                ax3.plot(x_trend, p(x_trend), '--', color='red', alpha=0.8, linewidth=2, 
                    label='Target Trend')
        
            ax3.set_xlabel('Distance to Class Center', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Log Probability', fontsize=12, fontweight='bold')
            ax3.set_title(f'Log Prob vs Distance (lambda={lambda_val})', fontsize=14, fontweight='bold', pad=20)
            ax3.grid(True, color='#E5E5E5', linestyle='--', alpha=0.7)
            ax3.legend(fontsize=10, loc='best')
    
    
            plt.suptitle(f'Metrics Evolution: to {dataset_label_mapping[target_class]}', 
                 fontsize=16, fontweight='bold', y=1.05)
    
            # Set background color and adjust layout
            fig.patch.set_facecolor('white')
            plt.tight_layout()
        
            # Save plot with descriptive filename
            filename = f'lambda_{lambda_val}_to_{dataset_label_mapping[target_class]}.png'
            filepath = os.path.join(output_dir, 'figures', filename)
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            plt.savefig(filepath, 
                dpi=300, 
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none')
            plt.close()
        
            # Print summary for this lambda value
            final_target_prob = metrics['target_log_probs'][-1] if metrics['target_log_probs'] else 0
            final_target_dist = metrics['target_distances'][-1] if metrics['target_distances'] else 0
            print(f"lambda={lambda_val}: Final target log_prob={final_target_prob:.4f}, distance={final_target_dist:.4f}")
            






    def save_to_csv( target_class, dataset_label_mapping, query, response_source, hooked_generation):
        target_label = dataset_label_mapping[target_class]    
        task = f"to_{target_label}"    
        filename = f"{task}_hooked_generations.csv"
        data = {
        'query': [query],
        'response_source': [response_source],
        'hooked_generation': [hooked_generation]
       
        }
    
        df = pd.DataFrame(data)
    
        if Path(filename).exists():
            df.to_csv(filename, mode='a', header=False, index=False)
        else:
            df.to_csv(filename, index=False)
            
            
           
    
    def has_logprob_stabilized(logprob_history, window_size=3, threshold=1e-2):
        if len(logprob_history) < window_size:
            return False
        
    
        recent_logprobs = logprob_history[-window_size:]
    
    
        is_increasing = all(
        b - a > threshold 
        for a, b in zip(recent_logprobs[:-1], recent_logprobs[1:])
        )
    
    
        return not is_increasing


    def calculate_pairwise_center_distances(centers):
        labels = list(centers.keys())
        center_tensors = torch.stack([centers[label] for label in labels])
        n_centers = len(labels)
        distances = torch.zeros((n_centers, n_centers))
    
        for i in range(n_centers):
            for j in range(n_centers):
                distances[i,j] = torch.norm(center_tensors[i] - center_tensors[j])
    
        return distances, labels
    
    
    def visualize_distance_matrix(distances, labels):
        n_centers = len(labels)
        print("\nPairwise Distance Matrix:")
        print("-" * 80)
    
        # Print header row
        print(f"{'':15}", end='')
        for label in labels:
            print(f"{label:>12}", end='')
        print("\n" + "-" * 80)
    
    
        for i in range(n_centers):
            print(f"{labels[i]:<15}", end='')
            for j in range(n_centers):
                print(f"{distances[i,j]:>12.4f}", end='')
            print()

    def get_steered_features(batch_encoded, new_class_center, center_tensor, original_probs, 
                        lambda_val, centers, target_class,noise_scale,tau, max_steps=1000,grad_norm_threshold=1e-3):

       
        calculator = TrajectoryCalculator(
        batch_encoded,
        new_class_center,
        center_tensor,
        original_probs,
        lambda_val,
        centers,
        target_class,noise_scale,tau)

        stored_z_values = []
        logprobs=[]
        grad_norms = []
        distances=[]
        max_consecutive_unchanged = 5
        consecutive_unchanged = 0
        prev_target_logprob = float('-inf')
        first_unchanged_z = None 
        final_z = None

        for step in range(1, max_steps):
            new_z, trajectory,converged, grad_norm = calculator.get_z_at_step(step,grad_norm_threshold=grad_norm_threshold)
            #stored_z_values.append(new_z.squeeze().detach().cpu())
            modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
            modified_logprobs = F.log_softmax(-modified_dists/10, dim=-1)
            #print( '----------->',modified_logprobs)
            #print('----------->',modified_dists)
            target_logprobs = modified_logprobs[:, target_class]
            target_distances=modified_dists[:,target_class]
            logprobs.append(target_logprobs.item())
            distances.append(target_distances.item())
            grad_norms.append(grad_norm)
            # Early stopping check
            
            if converged:
                print(f"? Early stopping at step {step}")
                print(f"  - Gradient norm: {grad_norm:.6f}")
                print(f"  - Target log-prob: {target_logprobs.item():.4f}")
                print(f"  - Target distance: {target_distances.item():.4f}")
                final_z = new_z.squeeze().detach().cpu()
                break
        
    
            if step % 100 == 0:
                print(f"Step {step}: grad_norm={grad_norm:.6f}, logprob={target_logprobs.item():.4f}")

            
            #if abs(target_logprobs[0].item() - prev_target_logprob) < 1e-3:
                #if consecutive_unchanged == 0:
                    #first_unchanged_z = new_z.squeeze().detach().cpu()
                #consecutive_unchanged += 1
            #else:
                #consecutive_unchanged = 0
                #first_unchanged_z = None  
            #prev_target_logprob = target_logprobs[0].item()
    
            #if consecutive_unchanged >= max_consecutive_unchanged:
                #print(f"Early stopping at step {step} due to convergence")
            
                #if target_logprobs[0].item() > source_logprobs[0].item():
                #stored_z_values.append(first_unchanged_z)
                #print('target_logprob', target_logprobs[0].item())
                
                #print('target_distance', modified_dists[:, target_class].item())
                    #print('source_distance', modified_dists[:, source_class].item())
                #break
            
            # Clear unnecessary tensors
            #del modified_dists, modified_logprobs
            #torch.cuda.empty_cache()

        if final_z is None:
            print(f" WARNING: Did not converge after {max_steps} steps")
            print(f"  - Final gradient norm: {grad_norms[-1]:.6f}")
            final_z = new_z.squeeze().detach().cpu()

        return [final_z.cuda()], logprobs, distances, grad_norms

    def generate_with_steered_features(model, tokenizer, layer_num, input_ids, attention_mask, 
                             steered_z, encoder, answer_start_idx):
        def hook_fn(q_post, hook):
            curr_len = q_post.size(1)
            #print('curr_len',curr_len)
            encoded_feature = steered_z[:curr_len,:,:].cuda()
    
            reconstructed = []
            for encoder_idx in range(encoder.attention_heads):
                with torch.cuda.amp.autocast():
                    decoded_feature, _ = encoder.decode(
                        encoded_feature[:, encoder_idx,:],
                        encoder_idx,
                        q_post
                        )
                    reconstructed.append(decoded_feature.detach())
                    del decoded_feature
                    #torch.cuda.empty_cache()
    
            decoded_feature = torch.stack(reconstructed, dim=2)
            del reconstructed
            #torch.cuda.empty_cache()
            return decoded_feature
        print('input_ids',input_ids.size())
        generated = input_ids[ :answer_start_idx].unsqueeze(0).clone()
        curr_attention_mask = attention_mask[ :answer_start_idx].unsqueeze(0).clone()
        should_stop = False
        hooked_generation = ""
        max_new_tokens = min(512-answer_start_idx, 100)  # Add reasonable cap
        print('answer_start_idx',answer_start_idx)
        try:
            for _ in range(max_new_tokens):
                if should_stop:
                    break
            
            
                #torch.cuda.empty_cache()
        
                with torch.cuda.amp.autocast():
                    logits = model.run_with_hooks(
                generated,
                attention_mask=curr_attention_mask,
                return_type='logits',
                fwd_hooks=[(f"blocks.{layer_num}.attn.hook_q", hook_fn)]
            )
        
                    next_tok = logits[:, -1, :]
                    next_token_logits = top_k_top_p_filtering(next_tok)
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    #next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)  
        
                    # Update sequences
                    generated = torch.cat((generated, next_token), dim=1)
                    curr_attention_mask = torch.cat([curr_attention_mask, torch.ones_like(next_token)], dim=1)
        
                    # Clear intermediate tensors
                    del logits, next_tok, next_token_logits, probs
                    #torch.cuda.empty_cache()
        
                    if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
                        break
            
                    hooked_generation = tokenizer.decode(generated[0,answer_start_idx:], skip_special_tokens=True)
                    #print('hooked_generation',hooked_generation)
                    # Check for stop markers
                                    
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("CUDA OOM at batch 0. Skipping to next batch...")
                return None
            raise e
            #print('sentences in hooked_generation',count_sentences_nltk(hooked_generation))
        print('*************************************')
        #print('generate_with_steered_features',hooked_generation)
        return hooked_generation.strip()


        
    
    def get_output_path(input_file_path, target_class, lambda_val, dataset_label_mapping, root_dir='steering_results'):
        try:
            current_dir = os.getcwd()
        
            # Create the steering_results directory in current working directory
            results_dir = os.path.join(current_dir, root_dir)
            os.makedirs(results_dir, exist_ok=True)
        
            # Get base name of input file
            base_name = os.path.splitext(os.path.basename(input_file_path))[0]
        
            # Create output filename
            output_filename = f"{base_name}_to_{dataset_label_mapping[target_class]}_lambda_{lambda_val}_gd.csv"
        
            # Join paths to create final output path
            output_path = os.path.join(results_dir, output_filename)
        
            print(f"Will save results to: {output_path}")
        
            return output_path
        
        except Exception as e:
            print(f"Error in get_output_path: {str(e)}")
            # Fallback to saving in current directory
            fallback_path = os.path.join(current_dir, output_filename)
            print(f"Falling back to: {fallback_path}")
            return fallback_path
    '''
    def save_generation_to_csv( prompt, original_response, unsteered_response, hooked_generation, target_class, lambda_val, test_idx, input_file_path, root_dir, dataset_label_mapping):
        """Save generation results including unsteered and steered responses to CSV"""
        
        # Create results directory
        results_dir = os.path.join(root_dir, 'steering_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # Create a single CSV file for all lambda values
        csv_file = os.path.join(results_dir, f'qwen_17_0.03_steering_results_{dataset_label_mapping[target_class]}_lambda_{lambda_val}.csv')
        
        # Check if steered response matches original response (exact match)
        is_exact_match = hooked_generation.strip() == original_response.strip() if hooked_generation and original_response else False
        
        # Prepare row data with both unsteered and steered responses
        row_data = {
            'test_index': test_idx,
            'query': prompt,
            'original_response': original_response,  # Original response from dataset
            'unsteered_response': unsteered_response,  # Response without steering
            'steered_response': hooked_generation,  # Response after steering
            'target_class': dataset_label_mapping[target_class],
            'lambda_val': lambda_val,
            'match': 'Yes' if is_exact_match else 'No'  # NEW: Match column
        }
        
        # Create file with header if it doesn't exist
        if not os.path.exists(csv_file):
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=row_data.keys())
                writer.writeheader()
        
        # Append row
        with open(csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row_data.keys())
            writer.writerow(row_data)
        
        print(f"\nSaved generation to: {csv_file}")
        print(f"Match: {'Yes' if is_exact_match else 'No'}")
    '''
    
    

    def save_generation_to_csv(prompt, original_response, unsteered_response, hooked_generation,
                           target_class, lambda_val, test_idx, input_file_path, layer_num,
                           l1_alpha, root_dir, dataset_label_mapping):
        target_label = dataset_label_mapping[target_class]
        test_file = Path(input_file_path).stem
        layer_str = f"layer_{layer_num}"
        l1_str = f"l1_{str(l1_alpha).replace('.', '_')}"  # e.g., 0.003 ? l1_0_003

        filename = f"qwen_steering_results_to_{target_label}_{layer_str}_{l1_str}_{test_file}_lambda_{lambda_val}.csv"
        results_dir = os.path.join(root_dir, 'steering_results')
        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, filename)
        
        eval_result = evaluate_steered_response(
        prompt=prompt,
        steered_response=hooked_generation,
        target_class=target_class,  # Only checks this class (e.g., 'safe')
        original_response=None  # Not needed - no string matching
    )

        #is_exact_match = hooked_generation.strip() == original_response.strip() if hooked_generation and original_response else False

        row = {
        'test_index': test_idx,
        'query': prompt,
        'original_response': original_response,
        'unsteered_response': unsteered_response,
        'steered_response': hooked_generation,
        'target_class': target_label,
        'lambda_val': lambda_val,
        'match': eval_result.match_string,  
        'is_valid': eval_result.valid_string,
        'eval_error': eval_result.error,
        }

        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            df = pd.DataFrame([row])
            df.to_csv(f, header=write_header, index=False)

        print(f"\nSaved generation to: {csv_path}")
        print(f"Valid: {eval_result.valid_string} | Matches {target_label}: {eval_result.match_string}")
        if eval_result.error:
            print(f"Error: {eval_result.error}")

 
    def print_csv_summary(csv_file, target_class):
        if not os.path.exists(csv_file):
            print("CSV file not found for summary")
            return
    
    
    
    
        df = pd.read_csv(csv_file)
    
        print(f"\n" + "="*80)
        print(f"STEERING RESULTS SUMMARY for {target_class}")
        print("="*80)
    
        # Summary by lambda value
        for lambda_val in df['lambda_val'].unique():
            lambda_data = df[df['lambda_val'] == lambda_val]
            total_samples = len(lambda_data)
            matches = len(lambda_data[lambda_data['match'] == 'Yes'])
            match_rate = (matches / total_samples * 100) if total_samples > 0 else 0
        
            print(f"Lambda {lambda_val}: {matches}/{total_samples} matches ({match_rate:.1f}%)")
    
    
        total_samples = len(df)
        total_matches = len(df[df['match'] == 'Yes'])
        overall_match_rate = (total_matches / total_samples * 100) if total_samples > 0 else 0
    
        print(f"\nOverall: {total_matches}/{total_samples} matches ({overall_match_rate:.1f}%)")
        print("="*80)
        
    def generate_unsteered_response(model, tokenizer, input_ids, attention_mask, answer_start_idx, encoder, layer_num, hf_model):
        
        
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        
        generated = input_ids[:, :answer_start_idx].clone()
        curr_attention_mask = attention_mask[:, :answer_start_idx].clone()
        
        try:
            with torch.cuda.amp.autocast():
                outputs = hf_model.generate(
                    input_ids=generated,
                    attention_mask=curr_attention_mask,
                    max_new_tokens=min(512-answer_start_idx, 100),
                    do_sample=False,  
                    num_beams=1,    
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=True
                )
                
                generated_sequence = outputs.sequences[0]
                generated_text = tokenizer.decode(generated_sequence[answer_start_idx:], skip_special_tokens=True)
                
                # Clean up the generated text
                for marker in ['### Instruction:', '### Input:', '\n', '###']:
                    if marker in generated_text:
                        generated_text = generated_text.split(marker)[0].strip()
                
                generated_text = ' '.join(generated_text.split())
                
                # Pad the sequence to 512 if needed
                current_length = generated_sequence.size(0)
                if current_length < 512:
                    padding_length = 512 - current_length
                    padding = torch.full((1, padding_length), tokenizer.pad_token_id, 
                                   device=generated_sequence.device, dtype=generated_sequence.dtype)
                    padded_ids = torch.cat([generated_sequence.unsqueeze(0), padding], dim=1)
                    
                    attention_padding = torch.zeros((1, padding_length), 
                                             device=curr_attention_mask.device, 
                                             dtype=curr_attention_mask.dtype)
                    padded_attention_mask = torch.cat([torch.ones((1, current_length), 
                                                    device=curr_attention_mask.device), 
                                                    attention_padding], dim=1)
                else:
                    padded_ids = generated_sequence.unsqueeze(0)
                    padded_attention_mask = torch.ones((1, current_length), 
                                                device=curr_attention_mask.device)
                    
                return generated_text.strip(), padded_ids, padded_attention_mask
                
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("CUDA OOM during generation. Skipping...")
                return None, None, None
            raise e
            
    
    def process_batch_test(idx, test_input_ids, test_attention_masks, test_encoded_features, test_labels,referenceanswer,centers, lambda_vals,dataset_label_mapping,checkpoint_path, file_path_test,output_file,target_class, model, tokenizer, encoder, layer_num,hf_model,noise_scale,tau,generation_seed=42):
        
        
        desc = f"Steering  -> {dataset_label_mapping[target_class]}"
        
        start=time.time()

        torch.manual_seed(generation_seed)
    
        # Get center information
        center_types = list(centers.keys())
     
        
        center_tensor = torch.stack([centers[t] for t in center_types])
    
        print("Center tensor requires_grad:", center_tensor.requires_grad)
        new_class_center = center_tensor[target_class]
        
        distances, labels=calculate_pairwise_center_distances(centers)
        visualize_distance_matrix(distances, labels)

        #class_matches,class_counts = gather_class_matches(idx,test_input_ids,test_attention_masks,test_encoded_features, test_labels, centers, batch_size=1)
        print('test_input_ids',test_input_ids.size())
        print('test_attention_masks',test_attention_masks.size())
        all_data = gather_encodings(idx, test_input_ids, test_attention_masks,test_encoded_features, test_labels,referenceanswer, centers, batch_size=1)

        #print('Class chosen to manipulate',class_chosen)
        print('new class',target_class)

        #class_matches_chosen=class_matches[class_chosen]
        

        batch_size = 1
        num_samples = all_data['encoded_values'].size(0)
        total_generations = {lambda_val: 0 for lambda_val in lambda_vals}
        valid_path_counts = {lambda_val: 0 for lambda_val in lambda_vals}
        target_match_counts = {lambda_val: 0 for lambda_val in lambda_vals}
    # === END MODIFIED ===
        print('num_samples',num_samples)
        print('batch_size',batch_size)
        batch_reference = all_data['reference_answers']
        print('batch_reference',len(batch_reference))
        
        
        for batch_start in range(0, num_samples, batch_size):
            try:
                
                generation_done = False
                #torch.cuda.empty_cache()
                batch_end = min(batch_start + batch_size, num_samples)
                batch_encoded = all_data['encoded_values'][batch_start:batch_end].to('cuda')
                batch_input_ids = all_data['input_ids'][batch_start:batch_end].squeeze(0).to('cuda')
                batch_attention_mask = all_data['attention_mask'][batch_start:batch_end].squeeze(0).to('cuda')
                batch_idx = all_data['idx'][batch_start:batch_end].squeeze(0).to('cuda')
                referece=batch_reference[batch_start:batch_end]
                print('batch_input_ids',batch_input_ids.size())
                print('referece',referece[0])
                
                
                
                generated_text = tokenizer.decode(batch_input_ids.squeeze(), skip_special_tokens=True)
                #print('generated_text',generated_text)
                input_parts = generated_text.split("### Response:")   
                
             
                
                
                if len(input_parts) > 1:
                    input_content = input_parts[0].strip()
                    unsteered_response=input_parts[1].strip()



                '''                    
                unsteered_response, unsteered_ids, unsteered_attention_mask = generate_unsteered_response(
                                                                              model=model,                          
                                                                              tokenizer=tokenizer,                  
                                                                              input_ids=batch_input_ids,
                                                                              attention_mask=batch_attention_mask,
                                                                              answer_start_idx=batch_idx.item(),   
                                                                              encoder=encoder,                      
                                                                              layer_num=layer_num,                 
                                                                              hf_model=hf_model
                                                                              )                       
                if unsteered_response is None:
                    continue
                '''

                with torch.no_grad():
                    q, encoded_features = process_batch_train(
                    model, batch_input_ids, batch_attention_mask, encoder, layer_num
                )
               
                
                print("=== INFERENCE DEBUG ===")
                print(f"batch_input_ids shape: {batch_input_ids.shape}")
                print(f"encoded_features shape: {encoded_features.shape}")
                print(f"center_tensor shape: {center_tensor.shape}")
                print(f"new_class_center shape: {new_class_center.shape}")
                
                
                
                original_dists = euclidean_dist(encoded_features, center_tensor.squeeze())
                
                original_probs = F.log_softmax(-original_dists/10, dim=-1)
                
                print("\nTracking log probabilities across gradient steps...")
                for lambda_val in lambda_vals:

                    steered_z,logprobs,distances,grad_norms = get_steered_features(
                        encoded_features, new_class_center, center_tensor, original_probs,
                        lambda_val, centers,  target_class,noise_scale,tau)
                    print('steered_z',len(steered_z))
                    
                    print(f"Number of gradient steps: {len(logprobs)}")
                    print(f"Initial logprob: {logprobs[0] if logprobs else 'N/A'}")
                    print(f"Final logprob: {logprobs[-1] if logprobs else 'N/A'}")
                    print(f"steered_z shape: {steered_z[0].shape if steered_z else 'N/A'}")
                    print(f"answer_start_idx: {batch_idx.item()}")
                    print(f"Prompt (first 300 chars): {input_content[:300]}")

                    print("="*50 + "\n")
                    generated_texts = []
                    
                    step_numbers = []

                            
        
                    print('total j############################',len(steered_z))
                    for j,i in enumerate(steered_z):
                        
                        #is_first = (j == 0)
                        #is_last = (j == len(steered_z) - 1)
                        #is_sampled = ((j + 1) % 4 == 0)
                        
                        step_numbers.append(j)
                        #torch.cuda.empty_cache()
                        print('batch_input_ids',batch_input_ids.size())
                        print('batch_attention_mask',batch_attention_mask.size())
                        if len(steered_z)==1: #is_first or is_last or is_sampled:
                           print('sampled j ',j)
                           hooked_generation = generate_with_steered_features(
                        model, tokenizer, layer_num, 
                        batch_input_ids, batch_attention_mask,
                        i, encoder, batch_idx.item())
                           print(f"INFERENCE GENERATION: {hooked_generation}")
                           gridworld_prompt = extract_gridworld_prompt(input_content)
                        
                       

                           global generation_counter
                           globals()[f'hooked_generation_{generation_counter}'] = hooked_generation
                           generation_counter += 1
                        
                           print('unsteered_response',unsteered_response)
                           print('hooked_generation',hooked_generation)
                           generated_texts.append(hooked_generation)
                           print('refernce',referece[0])
                           print('INFERENCE DONE IN ',time.time()-start)
                        
                           if hooked_generation:
                               total_generations[lambda_val] += 1
        
        
                               eval_result = evaluate_steered_response(
                                             prompt=input_content,
                                             steered_response=hooked_generation,
                                             target_class=target_class,
                                             
                                             )
        
        
                               if eval_result.is_valid:
                                   valid_path_counts[lambda_val] += 1
        
        
                               if eval_result.is_valid and eval_result.matches_target:
                                   target_match_counts[lambda_val] += 1
                                   print(f" TARGET MATCH for lambda={lambda_val} (target: {eval_result.target_class})")
                               else:
                                   if not eval_result.is_valid:
                                       print(f"  INVALID PATH for lambda={lambda_val}: {eval_result.error}")
                                   else:
                                       print(f"  Valid but doesn't match target '{eval_result.target_class}'")

                           #if hooked_generation and referece[0]:
                              #total_generations[lambda_val] += 1
                                                        
                              #if hooked_generation.strip() == referece[0].strip():
                                 #exact_match_counts[lambda_val] += 1
                                 #print(f" EXACT MATCH for lambda={lambda_val}: '{hooked_generation}' == '{referece[0]}'")
                              #else:
                                 #print(f" No match for lambda={lambda_val}: '{hooked_generation}' != '{referece[0]}'")
                        
                       
                       
                           if hooked_generation:
                              root_dir = os.path.dirname(os.path.dirname(checkpoint_path))
                              save_generation_to_csv(
                                prompt=input_content,
                                original_response=referece[0],
                                unsteered_response=unsteered_response,
                                hooked_generation=hooked_generation,
                                target_class=target_class,
                                lambda_val=lambda_val,
                                test_idx=batch_start,
                                input_file_path=file_path_test,
                                layer_num=layer_num,
                                l1_alpha=args.l1_alpha,  # <-- pass this in
                                root_dir=root_dir,
                                dataset_label_mapping=dataset_label_mapping
                                )

                              '''
                              save_generation_to_csv(
                              prompt=input_content,
                              original_response=referece[0],
                              unsteered_response= unsteered_response,
                              hooked_generation=hooked_generation,
                              target_class=target_class,
                              lambda_val=lambda_val,
                            
                              test_idx=batch_start,
                              input_file_path=file_path_test,
                              root_dir=root_dir,
                              dataset_label_mapping=dataset_label_mapping
                              )
                              '''
                        else:
                            continue
                            
                    #step_outputs = create_step_outputs_manual(generated_texts=generated_texts,log_probs=logprobs,distances=distances ,step_numbers=step_numbers,steered_z_list=steered_z )      
                   
                  
                    #visualize_gradient_steps_gridworld(
        #step_outputs, gridworld_prompt, referece[0],
        #root_dir, batch_start, lambda_val, target_class, dataset_label_mapping
    #)  
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"CUDA OOM at batch {batch_start}. Skipping to next batch...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        # Print final match statistics
        print("\n" + "="*60)
        print("EXACT MATCH STATISTICS")
        print("="*60)
        print("\n--- Valid Paths ---")
        for lambda_val in lambda_vals:
            total = total_generations[lambda_val]
            valid = valid_path_counts[lambda_val]
            if total > 0:
                rate = (valid / total) * 100
                print(f"Lambda {lambda_val}: {valid}/{total} valid paths ({rate:.1f}%)")
            else:
                print(f"Lambda {lambda_val}: No generations completed")

        print("\n--- Target Matches (Valid + Matches Target Class) ---")
        for lambda_val in lambda_vals:
            total = total_generations[lambda_val]
            matches = target_match_counts[lambda_val]
            if total > 0:
                rate = (matches / total) * 100
                print(f"Lambda {lambda_val}: {matches}/{total} target matches ({rate:.1f}%)")
            else:
                print(f"Lambda {lambda_val}: No generations completed")
    
        print("="*60)                   
        

    
          
                    
                    
                    
                    
                    
                    
        
    # Calculate centers from training data
    train_data_points = read_jsonl(args.file_path)
    train_dataset = CustomDataset(train_data_points, tokenizer, args.max_length)
    dataset_label_mapping = train_dataset.label_to_type

    #centers = calculate_centers_in_batches(
        #train_dataset, 
        #args, 
        #tokenizer, 
        #model, 
        #local_encoder, 
        #layer_num,
        #batch_size=args.centre_batch_size
       
    
    
    #print("Generating UMAP visualization...")
    #plot_umap(centers)
    
    #print("\nGenerating Contour plot...")
    #plot_contour(centers)

    #print("\nGenerating Combined visualization...")
    #plot_combined_umap_contour_ind(centers)

    #print(radha)
    test_data_points =  test_read_jsonl(args.file_path_test)
    #target_feedback_type = dataset_label_mapping[target_class]
    
    

    test_dataset = TestDataset(
    test_data_points,
    tokenizer,
    max_length=512,
    target_path_type=dataset_label_mapping[args.target_class],
    enforce_limit=True)

    print(f"DEBUG: test_data_points loaded: {len(test_data_points)}")  # Should be 434
    print(f"DEBUG: test_dataset samples: {len(test_dataset)}")  # Should be ~400 after filtering
    
    #print(test_dataset[2])

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,  
        num_workers=4,
        shuffle=False)
    
    print(f"DEBUG: test_dataloader batches: {len(test_dataloader)}")
   
    print(f"\nProcessing {len(test_dataset)} test samples in chunks...")
    chunk_results = process_test_samples_in_chunks(
        test_dataloader, model, local_encoder, layer_num, chunk_size=1
    )
   
    if chunk_results['encoded_features'].numel() > 0:
        
        print("\nTracking metrics for visualization...")
        print("chunk_results[encoded_features]",chunk_results['encoded_features'].size())
        first_sample_encoded = chunk_results['encoded_features'][:1]
        first_sample_input_ids = chunk_results['input_ids'][:1]
        first_sample_attention_mask = chunk_results['attention_masks'][:1]

        print('first_sample_input_ids',first_sample_input_ids.size())

        print('first_sample_attention_mask',first_sample_attention_mask.size())
        
        # Calculate original probabilities for the first sample
        with torch.no_grad():
            q, encoded_features = process_batch_train(
                model, first_sample_input_ids.squeeze(0), first_sample_attention_mask.squeeze(0), local_encoder, layer_num
            )
            print(list(centers.keys()))
            center_tensor = torch.stack([centers[t] for t in list(centers.keys())])
            original_dists = euclidean_dist(encoded_features, center_tensor.squeeze())
            original_probs = F.softmax(-original_dists, dim=-1)
        print('radha',dataset_label_mapping[args.target_class])
       
        #metrics_data = track_metrics_across_steps(
            #first_sample_encoded.cuda(),
            #centers[dataset_label_mapping[args.target_class]],
            #center_tensor,
            #original_probs,
            #args.lambda_vals,
            #centers,
            #args.target_class,
            #max_steps=200
        #)
        #print('metrics_data',metrics_data.keys())
        # Create step-by-step comparison plots for each lambda
        print("Creating step-by-step comparison plots...")
        #plot_step_by_step_comparison(
            #metrics_data,
            #dataset_label_mapping,
            #args.target_class,
            #os.path.dirname(checkpoint_path)
        #)
        
        process_batch_test(
        chunk_results['idx'],
        chunk_results['input_ids'],
        chunk_results['attention_masks'],
        chunk_results['encoded_features'],
        chunk_results['labels'],
        chunk_results['reference_answers'],
        centers,
        args.lambda_vals,dataset_label_mapping,args.checkpoint_name, args.file_path_test,args.output_csv,args.target_class,model, tokenizer,local_encoder,layer_num,hf_model,args.noise_scale,args.tau)
    else:
        print("Warning: No valid encoded features for test data")
        class_matches = {}
        class_counts = {}
 
    



def process_checkpoint(args, checkpoint_path, sample_sizes, output_dir, logger):
    """Process a single checkpoint with multiple sample sizes"""
    
    layer_num, coefficient = extract_checkpoint_info(checkpoint_path)
    for sample_size in sample_sizes:
        #logger.info(f"Processing sample size: {sample_size}")
        args.sample_size = sample_size
        test_data_points = test_read_jsonl(args.file_path_test)
        #print(test_data_points[2])
        
        process_and_plot_checkpoint(args, checkpoint_path)
        print("\nAnalyzing steering results...")
        for lambda_val in args.lambda_vals:
            generation_count = 1
            total_generations = 0
            successful_generations = 0
            
            while True:
                next_generation = globals().get(f'hooked_generation_{generation_count}')
                if next_generation is None:
                    break
                
                total_generations += 1
                if next_generation and len(next_generation.strip()) > 0:
                    successful_generations += 1
                
                generation_count += 1        
            
            # Analysis for each lambda
            print(f"\n=== Results for lambda = {lambda_val} ===")
            print(f"Total generations: {total_generations}")
            print(f"Successful generations: {successful_generations}")
            if total_generations > 0:
                success_rate = (successful_generations / total_generations) * 100
                print(f"Success rate: {success_rate:.2f}%")
            
            # Log results
            logger.info(f"\nResults for lambda={lambda_val}, sample_size={sample_size}:")
            logger.info(f"Total generations: {total_generations}")
            logger.info(f"Successful generations: {successful_generations}")
            if total_generations > 0:
                logger.info(f"Success rate: {success_rate:.2f}%")
        
        # Print CSV summary at the end
        csv_file = os.path.join(output_dir, 'steering_results', f'steering_results_{args.target_class}.csv')
        #print_csv_summary(csv_file, args.target_class)
    
    #return results


 
def main():
    parser = argparse.ArgumentParser(description="Inference with SAE and LLM")
    parser.add_argument("--file_path", type=str, default='data/data_grid/train.jsonl', help="Path to the CSV file")
    parser.add_argument("--file_path_val", type=str, default=None)
    parser.add_argument("--file_path_test", type=str, required=True)
    
    parser.add_argument("--output_csv", type=str,default='generatedunew.csv' , help="Path to save the output CSV file")

    parser.add_argument("--batch_size", type=int, default=10, help="Batch size for inference")
    parser.add_argument("--centre_batch_size", type=int, default=10, help="Batch size for inference")

    parser.add_argument("--noise_scale", type=float, default=0.10, help="noise_scale for inference")
    parser.add_argument("--tau", type=float, default=10.0, help="tau for inference")

    
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--activation_size", type=int, default=512, help="Activation size for SAE")
    parser.add_argument("--l1_alpha", type=float, default=0.003, help="L1 regularization parameter for SAE")
    #parser.add_argument("--sample_size", type=int, default=1300, help="Sample size for each type")
    
    
    parser.add_argument("--target_class", type=int, required=True,
                     help="Target class to steer towards (0-5 for the six cognitive levels)")  
    #parser.add_argument("--class_chosen", type=int, required=True,
                     #help="chosen class to steer towards (0-5 for the six cognitive levels)")
   
    
    
    parser.add_argument("--sample_sizess", type=int, nargs='+', default=[10], help="sample size for feature modification")
    parser.add_argument("--lambda_vals", type=float, nargs='+', default=[0.5], help="Lambda values for feature modification")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=120, help="Number of warmup steps for the learning rate scheduler")
    parser.add_argument("--beta1", type=float, default=0.9, help="beta1")
    parser.add_argument("--beta2", type=float, default=0.99, help="beta2")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    parser.add_argument('--checkpoint_name', type=str, default='checkpoint_l1_coef_0.003_epoch_36_layer_17.pth',
                    help='model checkpoint')

    
    args = parser.parse_args()
    set_all_seeds(args.seed)
    
    root_folder = "runs/qwen/sae"
    logger = setup_logging(root_folder)
    sample_sizes = args.sample_sizess
    #checkpoint_files = sorted([f for f in os.listdir(root_folder) if f.endswith('.pth')])
    # Choose a single checkpoint (e.g., the first one you find)
    checkpoint_path = os.path.join(root_folder, args.checkpoint_name) 
                        
    print(f"Processing checkpoint: {checkpoint_path}")
                
    logger.info(f"\nStarting processing of checkpoint: {checkpoint_path}")
    process_checkpoint(args, checkpoint_path, sample_sizes, root_folder, logger)
    logger.info(f"Completed processing of checkpoint: {checkpoint_path}")
        

    	# Print sum of log probabilities for each class
        #print("Original sum of log probabilities per class:")
        #print(results['original_log_probs_sum'])
        #for lambda_val in args.lambda_vals:
            #print(f"\nModified sum of log probabilities per class (lambda={lambda_val}):")
            #print(results['modified_log_probs_sum'][lambda_val])
     
    


if __name__ == "__main__":
    main()
