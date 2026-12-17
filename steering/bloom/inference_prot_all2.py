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
from collections import deque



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

def read_csv(file_path: str) -> List[Dict]:
    data_points = []
    with open(file_path, 'r', newline='', encoding='utf-8-sig') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            data_points.append({
                'type': row['type'],
                'description': row['description'],
                'code': row['code'],
                'language': row['language'],
                'level': row['level'],
                'predicted': row.get('predicted', ''),
                'feedbacks': {
                    'remember': row['remember_feedback'],
                    'understand': row['understand_feedback'],
                    'apply': row['apply_feedback'],
                    'analyze': row['analyze_feedback'],
                    'evaluate': row['evaluate_feedback'],
                    'create': row['create_feedback']
                }
            })
    return data_points


class TestDataset(Dataset):
    def __init__(self, data_points, tokenizer, max_length,target_feedback_type='remember'):
        """
        Dataset for test samples that includes only one feedback per unique problem.
        Uses description+code as composite key for uniqueness.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Create feedback type to label mapping
        self.type_to_label = {
            'remember': 0,
            'understand': 1,
            'apply': 2,
            'analyze': 3,
            'evaluate': 4,
            'create': 5
        }
        self.label_to_type = {v: k for k, v in self.type_to_label.items()}
        
        print(f"\nInitializing TestDataset")
        print(f"Initial number of data points: {len(data_points)}")
        
        # Create final dataset with one feedback per unique problem
        self.data_points = []
        seen_problems = set()  # Will store (description, code) tuples
        feedback_stats = {fb_type: 0 for fb_type in self.type_to_label.keys()}
        
        for dp in data_points:
            description = dp['description']
            code = dp['code']
            problem_key = (description, code)  # Composite key
            
            # Only process if we haven't seen this problem before
            if problem_key not in seen_problems:
                seen_problems.add(problem_key)
                
                
                predicted = dp.get('predicted', '').strip()
                if not predicted:
                    continue

                reference_answer = dp['feedbacks'].get(target_feedback_type, '').strip()
                # Find any non-empty feedback for this problem
                self.data_points.append({
                    'instruction': "Provide feedback on the following code",
                    'input': f"Description: {description}\nCode:{code}",
                    'response': predicted,
                    'reference_answer': reference_answer,
                    'feedback_type': target_feedback_type,
                    'original_description': description,
                    'original_code': code
                })
        print(f"Created TestDataset with {len(self.data_points)} samples")
        
        

    def __len__(self):
        return len(self.data_points)

    def __getitem__(self, idx):
        dp = self.data_points[idx]
        instruction = dp['instruction']
        input_text = dp['input']
        response = dp['response']
        
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:
{input_text}
### Response:
{response}
"""

        prefix  = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:
{input_text}
### Response:
"""

        prompt = prefix + response + "\n"

        prefix_encoding = self.tokenizer(prefix, add_special_tokens=True)
        
        answer_start_idx = len(prefix_encoding['input_ids'])
        
        encoding = self.tokenizer(prompt, padding='max_length', truncation=True,
                                  max_length=self.max_length, return_tensors="pt")
        
        
        #encoding1 = self.tokenizer(prompt1, padding='max_length', truncation=True, max_length=self.max_length, return_tensors="pt")

        type_label = self.type_to_label[dp['feedback_type']]
        
        return {
            
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'type_label': type_label,
            'answer_start_idx': answer_start_idx,
            'reference_answer': dp['reference_answer'],
            'description': dp['original_description'],
            'code': dp['original_code']
        }

class CustomDataset(Dataset):
    def __init__(self, data_points, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Process data points to include all feedbacks
        self.data_points = []
        feedback_types = ['remember','understand' , 'apply','analyze','evaluate','create']
        
        for dp in data_points:
            # Create separate data point for each feedback type
            for fb_type in feedback_types:
                feedback = dp['feedbacks'][fb_type]
                if feedback.strip():  # Only add non-empty feedback
                    self.data_points.append({
                        'instruction': f"Provide feedback on the following code",
                        'input': f"Description: {dp['description']}\nCode:{dp['code']}",
                        'feedback': feedback,
                        'feedback_type': fb_type
                    })
        
        # Create feedback type to label mapping
        self.type_to_label = {
            'remember': 0,
            'understand': 1,
            'apply': 2,
            'analyze': 3,
            'evaluate': 4,
            'create': 5
        }
        self.label_to_type = {v: k for k, v in self.type_to_label.items()}

    def __len__(self):
        return len(self.data_points)

    def __getitem__(self, idx):
        dp = self.data_points[idx]
        instruction = dp['instruction']
        input_text = dp['input']
        response = dp['feedback']
        
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:
{input_text}
### Response:
{response}
"""

        prompt1 = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
### Instruction:
{instruction}
### Input:generated
{input_text}
### Response:
"""

        prefix = prompt1
        prefix_encoding = self.tokenizer(prefix, add_special_tokens=True)
        answer_start_idx = len(prefix_encoding['input_ids'])
        #print('answer_start_idx',answer_start_idx)
        
        #print('prefix_decoding ',self.tokenizer.decode(prefix_encoding['input_ids']))
        encoding = self.tokenizer(prompt, padding='max_length', truncation=True, max_length=self.max_length, return_tensors="pt")
        encoding1 = self.tokenizer(prompt1, padding='max_length', truncation=True, max_length=self.max_length, return_tensors="pt")
        
        #print('prefix_decoding ',self.tokenizer.decode(encoding1['input_ids'].squeeze(0)))

        type_label = self.type_to_label[dp['feedback_type']]
        #print('type_label for type',type_label,dp['class'])
        
        return {
            'prompt': prompt,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'type_label': type_label,
            'answer': dp['feedback'],
            'input_ids_test': encoding1['input_ids'].squeeze(0),
            'attention_mask_test': encoding1['attention_mask'].squeeze(0),
            'answer_start_idx': answer_start_idx 
        }

       


class CustomSampler(Sampler):
    def __init__(self, dataset, sample_size: int, seed: int = 42):

        """
        Custom sampler that samples equally from each cognitive level feedback type.
        
        Args:
            dataset: CustomDataset instance containing the feedback data
            sample_size: Number of samples to take from each cognitive level
            seed: Random seed for reproducibility
        """
        self.dataset = dataset
        self.sample_size = sample_size
        self.seed=seed
        
        # Create mapping of feedback_type to indices
        self.type_to_indices = defaultdict(list)
        for idx, dp in enumerate(dataset.data_points):
            self.type_to_indices[dp['feedback']].append(idx)
            
        # Initialize random number generator
        self.rng = random.Random(seed)
        
    def __iter__(self) -> Iterator[int]:
        """
        Returns an iterator that yields indices in a way that ensures balanced sampling 
        across all cognitive levels.
        """
        # For each feedback type (remember, understand, etc.)
        self.rng = random.Random(self.seed)
        for feedback_type, indices in self.type_to_indices.items():
            # Calculate how many samples we can take (minimum of sample_size or available samples)
            num_samples = min(self.sample_size, len(indices))
            # Randomly sample indices for this feedback type
            yield from self.rng.sample(indices, num_samples)

    def __len__(self) -> int:
        """
        Returns the total number of samples that will be drawn across all feedback types.
        """
        return sum(
            min(self.sample_size, len(indices)) 
            for indices in self.type_to_indices.values()
        )






class FunctionalSAE(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.activation_size = args.activation_size
        self.n_dict_components = 96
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
        x_hat,batch_slice = self.decode(c,encoder_idx,batch)
        
        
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
    """Extract layer number from checkpoint filename"""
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

def gather_encodings(idx, input_ids, attention_mask, encoded_features, labels, reference_answers, centers, batch_size):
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
        'reference_answers': []
    }
    
    num_samples = input_ids.size(0)
    #print(f"\n=== Processing {num_samples} samples ===")
    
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
        batch_reference = reference_answers[batch_start:batch_end]
        
        
        
        # Store all data without filtering
        all_data['encoded_values'].append(batch_encoded.cpu())
        all_data['input_ids'].append(batch_input_ids)
        all_data['attention_mask'].append(batch_attention_mask)
        all_data['idx'].append(batch_idx)
        
        all_data['labels'].append(batch_labels)
        
        batch_reference = reference_answers[batch_start:batch_end]
        all_data['reference_answers'].append(batch_reference)

    
    for key in all_data:
        if all_data[key]:
            if key == 'reference_answers':
                all_data[key] = [item for sublist in all_data[key] for item in sublist]
                print(f"{key}: {len(all_data[key])} items")
            else:
                all_data[key] = torch.cat(all_data[key], dim=0)
                print(f"{key} shape: {all_data[key].shape}")
        else:
            if key == 'reference_answers':
                all_data[key] = []
                print(f"{key}: Empty list")
            else:
                all_data[key] = torch.tensor([])
                print(f"{key}: Empty tensor")
    
    return all_data
    


def custom_hook_train(q_post, hook,local_encoder):
    global  hook_output_train
    q, encoded_features = replacement_hook(q_post, hook, local_encoder)
    #print('encoded_features',encoded_features.size())
    #encoded_features=encoded_features.view(-1,512)
    #print('encoded_features',encoded_features.size())
   
    #batch_mean = encoded_features.mean(dim=0)
    
    #print('batch_mean',batch_mean.size())
   
    print('encoded_featurestrain',encoded_features.size())
   
    hook_output_train = (q,encoded_features)
    #print(f"Hook called. hook_output shape: {tuple(hook_output_train[0].shape)}, {tuple(hook_output_train[1].shape)},{tuple(hook_output_train[2].shape)}")
    return q


def process_batch_train(model, input_ids, attention_mask, local_encoder, layer_num):
    print(f"\n=== Processing Batch (Layer {layer_num}) ===")
    print(f"Input shape: {input_ids.shape}")
    global hook_output_train
    hook_output_train = None
    
    #print("INPUT",tokenizer.decode(input_ids[0], skip_special_tokens=True)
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
        type_labels = batch['type_label'].to('cuda')
        
        for i in range(input_ids.size(0)):
            batch_type = train_dataset.label_to_type[type_labels[i].item()]
            print(f"Processing sample for type: {batch_type}")
            
            if type_wise_counts[batch_type] >= args.sample_size:
                print(f"Skipping {batch_type} - sample size reached")
                continue
                
            single_input = input_ids[i].unsqueeze(0)
            single_attention = attention_mask[i].unsqueeze(0)
            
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
            
        #torch.cuda.empty_cache()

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
        
        #print(f"Center shape for type {type_}: {centers[type_].shape}")
        #del means_tensor
        #clear_memory()

    return centers



class TrajectoryCalculator:
    def __init__(self, initial_z, new_class_center, center_tensor, original_probs, lambda_val, centers,  new_class):
        """
        Initialize the trajectory calculator with initial parameters.
        
        Args:
            initial_z: Initial encoding tensor (batch_size x num_heads x feature_dim)
            new_class_center: Target class center
            center_tensor: Tensor of all class centers
            original_probs: Initial probability distribution
            lambda_val: Steering strength parameter
            centers: Dictionary of centers for each class
            class_chosen: Original class index
            new_class: Target class index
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


    #def update_lambda(self):
        #decay_rate = 0.8  # Smaller value for slower decay
        #self.lambda_val *= (1 - decay_rate)


    def calculate_step(self,grad_norm_threshold=1e-3):
        if self.converged:
           return True, self.last_grad_norm
        """
        Calculate the next step in the trajectory using the steering algorithm.
        Updates internal trajectory storage.
        """

        self.current_z = self.current_z
        #print("Step 1 - Current Z:")
        #print(f"current_z.requires_grad: {self.current_z.requires_grad}")
        #print(f"current_z.grad_fn: {self.current_z.grad_fn}")
        #print(f"current_z.shape: {self.current_z.shape}")
        with torch.cuda.amp.autocast():
            dists=euclidean_dist(self.current_z, self.center_tensor.squeeze())

             
            #print("\nStep 2 - After distance calculation:")
            #print(f"dists.requires_grad: {dists.requires_grad}")
            #print(f"dists.grad_fn: {dists.grad_fn}")
            #print(f"dists.shape: {dists.shape}")
            


            current_distance = dists[0, self.new_class]
            #print('current_distance',current_distance)
            with torch.enable_grad():
                probs = F.softmax(-dists/10, dim=-1)

                #print("\nStep 3 - After softmax:")
                #print(f"probs.requires_grad: {probs.requires_grad}")
                #print(f"probs.grad_fn: {probs.grad_fn}")
                #print(f"probs.shape: {probs.shape}")
                
                log_prob = torch.log(probs[:, self.new_class])[0]
                #print("\nStep 4 - After selection:")
                #print(f" log_prob .requires_grad: {log_prob.requires_grad}")
                #print(f" log_prob .grad_fn: {log_prob.grad_fn}")
                #print(f" log_prob .shape: {log_prob.shape}")



            grad = torch.autograd.grad(log_prob, self.current_z,create_graph=True, retain_graph=True)[0]
            grad_norm = torch.norm(grad).item()
            self.last_grad_norm = grad_norm
            
            if grad_norm < grad_norm_threshold:
                self.converged = True
                self.final_z = self.current_z.detach().clone()
                return True, grad_norm
            
            
            
            if self.current_step % 10 == 0 or self.current_step < 5:
                with torch.no_grad():
                    monitor_probs = F.softmax(-dists / 10, dim=-1)
                    print(f"  [Step {self.current_step}] "
                          f"target_dist={current_distance.item():.4f} | "
                          f"target_prob={monitor_probs[:, self.new_class].item():.4f} | "
                          f"grad_norm={grad_norm:.6f}")


            normalized_grad = self.normalize_gradient(grad)
            #print('grad',grad.size())
            #noise = torch.randn_like(self.current_z) * 1.264*0.01
            with torch.no_grad():
                new_z = self.current_z + self.lambda_val *  normalized_grad#+ noise 
                #print('new_z',new_z.size())
                
                self.current_z = new_z.detach().clone().requires_grad_(True)
                self.current_mean = self.current_z.mean(dim=1)
                self.current_step += 1 
                self.z_history.append(self.current_z.clone()) 
                #self.update_lambda()
                
            return False, grad_norm

            #del dists, probs, log_prob, grad
            #torch.cuda.empty_cache()
        
        
        # Store new z and its mean in trajectories

        
    def get_z_at_step(self, step, grad_norm_threshold=1e-3):
        if self.converged:
            return self.final_z, list(self.z_history), True, self.last_grad_norm
        
        steps_to_calculate = step - self.current_step
        #print('current_step',self.current_step)
        #print('steps_to_calculate',steps_to_calculate)
        if steps_to_calculate > 0:
           for _ in range(steps_to_calculate):
              converged, grad_norm = self.calculate_step(grad_norm_threshold)
              
              if converged:
                    return self.final_z, list(self.z_history), True, grad_norm

        return self.current_z, list(self.z_history), False, self.last_grad_norm   
    ''' 
    def get_full_trajectory(self):
        """
        Returns the complete trajectory up to the current point.
        
        Returns:
            tuple: (z_trajectory, mean_trajectory)
        """
        return self.z_trajectory, self.mean_trajectory

    '''




def calculate_new_z(idx, batch_encoded, new_class_center, center_tensor, original_probs, 
                   lambda_val, centers, new_class, num_steps=1):

    #print(' batch_encoded grad_fn', batch_encoded.grad_fn)
    # Remove caching completely
    calculator = TrajectoryCalculator(
        batch_encoded, new_class_center, center_tensor, original_probs,
        lambda_val, centers, new_class
    )
    return calculator.get_z_at_step(num_steps)





def process_test_samples_in_chunks(test_dataloader, model, local_encoder, layer_num, chunk_size=10):
    total_samples = len(test_dataloader)
    print('total_samples',total_samples)
    
    processed_samples = 0
    print(f"\nStarting to process {total_samples} test samples in chunks of {chunk_size}")
    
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
        print(f"Processing sample {batch_idx}/{total_samples} (Chunk: {chunk_count + 1}/{chunk_size})")
        
        input_ids = batch['input_ids'].to('cuda')
        attention_mask = batch['attention_mask'].to('cuda')
        
        
        answer_start_idx = batch['answer_start_idx'].to('cuda')
        type_labels = batch['type_label'].to('cuda')
        reference_answer = batch['reference_answer'][0] 
        
        
        #answer_start_idx = batch['answer_start_idx'].to('cuda')
        #type_labels = batch['type_label'].to('cuda')
        #print('input',input_ids.size())
        #tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
        #tokenizer.pad_token = tokenizer.eos_token
        #tokenizer.padding_side = "right"
        #print('INPUT',tokenizer.decode(input_ids[0], skip_special_tokens=True))
        
        q, encoded_features = process_batch_train(
            model, input_ids, attention_mask, local_encoder, layer_num
        )
        #print('encoded_features',encoded_features.size())
       
        if encoded_features is not None:
            current_chunk['encoded_features'].append(encoded_features.cpu())
            current_chunk['labels'].append(type_labels.cpu())
            current_chunk['input_ids'].append(input_ids.cpu())
            current_chunk['reference_answers'].append(reference_answer)
            current_chunk['attention_masks'].append(attention_mask.cpu())
            
            current_chunk['idx'].append(answer_start_idx.cpu())
            
            chunk_count += 1
            processed_samples += 1
            
            if chunk_count == chunk_size:
                print(f"\nProcessing chunk complete - {processed_samples}/{total_samples} samples processed")
                for key in current_chunk:
                    if current_chunk[key]:
                        
                        if key == 'reference_answers':                    
                           all_results[key].extend(current_chunk[key])
                                                   
                        else:
                            stacked = torch.stack(current_chunk[key])
                            all_results[key].append(stacked)
                            
                            
                current_chunk = {k: [] for k in all_results.keys()}
                chunk_count = 0
                #clear_memory()
                
                chunk_count = 0
                #clear_memory()
                print("Memory cleared after chunk processing")
        
        #torch.cuda.empty_cache()
    
    # Process remaining samples in the last chunk
    if chunk_count > 0:
        print(f"\nProcessing final chunk with {chunk_count} samples")
        for key in current_chunk:
            if current_chunk[key]:
                if key == 'reference_answers':                            
                    all_results[key].extend(current_chunk[key]) 
                    
                else:
                    stacked = torch.stack(current_chunk[key])
                    all_results[key].append(stacked)
    
    
    final_results = {}
    for key in all_results:
        if all_results[key]:
            if key == 'reference_answers':
                final_results[key] = all_results[key]      
            else:
                final_results[key] = torch.cat(all_results[key], dim=0)
                
                
        else:
            if key == 'reference_answers':                                
                final_results[key] = []                                   
            else:
                final_results[key] = torch.tensor([])
    
    print(f"\nCompleted processing all {processed_samples} samples")
    print(f"Final processed data shapes:")
    for key, value in final_results.items():
        if key == 'reference_answers':                                    
            print(f"{key}: {len(value)} items")                           
        else:
            print(f"{key}: {value.shape}")
    
    return final_results



def track_log_probabilities(batch_encoded, new_class_center, center_tensor, original_probs, 
                          lambda_vals, centers, new_class, max_steps=4):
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
            
            new_class
        )
        log_prob_data['trajectories'][lambda_val] = calculator
        
        # Calculate probabilities for each step using cached trajectories
        for gradient_step in range(max_steps):
            with torch.cuda.amp.autocast():
                print('lambda_val#',lambda_val)
                print('gradient_step#',gradient_step)
                #calculator = log_prob_data['trajectories'][lambda_val]
                # Get z value and trajectory for current step - uses cached values if available
                new_z, trajectory,_,_ = calculator.get_z_at_step(gradient_step)
            
                # Calculate probabilities
                modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
          
                modified_probs = F.softmax(-modified_dists, dim=-1)
                print(f"\nStep {gradient_step}:")
                print(f"Modified dists: {modified_dists[:, new_class].item()}")
                print(f"Modified probs: {modified_probs[:, new_class].item()}")
            
                log_prob = torch.log(modified_probs[:, new_class]).item()
                print(f"Log prob: {log_prob}")
            
            
                log_prob_data['probabilities'][lambda_val].append(log_prob)

            #stored_prob = log_prob_data['probabilities'][lambda_val][-1] if log_prob_data['probabilities'][lambda_val] else None
            #print(f"Stored prob: {stored_prob}")
            
            del new_z, modified_dists, modified_probs
            #torch.cuda.empty_cache()
        
            if gradient_step % 10 == 0:
                print(f"Processed step {gradient_step}/{max_steps}")
                
        del calculator
        #torch.cuda.empty_cache() 
    return log_prob_data




def process_and_plot_checkpoint(args, checkpoint_path):
    print("Loading BERT classifier...")
    #tokenizer_bert, model_bert,bert_label_mapping = load_bert_classifier()
    layer_num = extract_layer_number(checkpoint_path)
    checkpoint_name = os.path.basename(checkpoint_path).replace('.pth', '')
    print(f"Processing layer {layer_num}...")
    
    local_encoder = FunctionalSAE(args).to('cuda')
    
    

    local_encoder =load_checkpoint(checkpoint_path, local_encoder)
    

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="cpu",
        torch_dtype=torch.float32
    )
   
    nn_model = HookedTransformer.from_pretrained(
        "microsoft/Phi-3-mini-4k-instruct",
        device="cpu",
        hf_model=hf_model)
    del hf_model  # Remove original model
    clear_memory()

    model = nn_model.to('cpu')
    torch.cuda.empty_cache()
    model.to('cuda')
    #hf_model.to('cuda')
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    print("Finetuned phi  model loaded successfully!")


    global hook_output_train
    hook_output_train = None
    
    global hook_output
    hook_output = None

    
    def calculate_center_log_probs(encoded_features, center_tensor):
        
        dists = euclidean_dist(encoded_features, center_tensor.squeeze())
        probs = F.softmax(-dists, dim=-1)
        log_probs = torch.log(probs)    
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
         
            if encoded_features is not None:
                batch_log_probs = calculate_center_log_probs(encoded_features, center_tensor)
                all_log_probs.append(batch_log_probs.cpu())
        
            if (batch_idx + 1) % chunk_size == 0:
                print(f"Processed {batch_idx + 1} batches")
                #torch.cuda.empty_cache()
    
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
    
    
    
    def process_test_samples_with_center_analysis(test_dataloader, model, local_encoder, layer_num, centers, chunk_size=10):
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
    
    
    def custom_hook(q_post, hook,encoder,batch_idx,new_class_center, center_tensor, original_probs, lambda_val,centers,num_steps,target_class,slice=False):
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

        
        

        new_z,traj=calculate_new_z(batch_idx,encoded_feature, new_class_center_sliced, center_tensor_sliced, original_probs, lambda_val,centers,target_class,num_steps=num_steps)
        
        #new_z=encoded_feature
        #print("\nAfter new_z calculation:")
        #print("New z shape:", new_z.size())
        #print("New z requires_grad:", new_z.requires_grad)
        #print("New z mean:", new_z.mean().item())
        #new_z=new_z.view(-1,encoded_feature_orig.size()[1],args.activation_size)
        #print("after reshape New z shape:", new_z.size())
        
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



    def get_source_target_classes(original_probs):
        source_class = original_probs.argmax(dim=1)[0].item()
        target_class = original_probs.argmin(dim=1)[0].item()
    
        return source_class, target_class
    
    def initialize_results_csv(output_file):
        headers = ['query', 'task', 'original_response','generation_1', 'generation_2', 'generation_3', 
              'bert_prediction_1', 'bert_prediction_2', 'bert_prediction_3',
              'lambda_val', 'gradient_step_1', 'gradient_step_2', 'gradient_step_3']
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()

    def append_to_csv(output_file, result):
        headers = ['query', 'task','original_response', 'generation_1', 'generation_2', 'generation_3', 
              'bert_prediction_1', 'bert_prediction_2', 'bert_prediction_3',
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
                                  lambda_vals, centers,  target_class, max_steps=200):
        """
        Track source and target metrics across all steps for different lambda values.
        """
        metrics_data = {
            'steps': list(range(1, max_steps + 1)),
            'lambda_values': lambda_vals,
            'metrics': {
                lambda_val: {
                    'source_log_probs': [],
                    'target_log_probs': [],
                    'source_distances': [],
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
                target_class
            )
            
            # Track metrics for each step
            for step in range(1, max_steps + 1):
                if step % 1 == 0:
                    print(f"Processing step {step}/{max_steps}")
                    
                # Get trajectory at current step
                new_z, _,_,_ = calculator.get_z_at_step(step)
                
                # Calculate distances and probabilities
                with torch.cuda.amp.autocast():
                    modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
                    modified_probs = F.softmax(-modified_dists, dim=-1)
                    log_probs = torch.log(modified_probs)
                    
                    # Store metrics
                    #metrics_data['metrics'][lambda_val]['source_log_probs'].append(log_probs[:, class_chosen].item())
                    metrics_data['metrics'][lambda_val]['target_log_probs'].append(log_probs[:, target_class].item())
                    #metrics_data['metrics'][lambda_val]['source_distances'].append(modified_dists[:, class_chosen].item())
                    metrics_data['metrics'][lambda_val]['target_distances'].append(modified_dists[:, target_class].item())
            
            # Clear memory
            del calculator
            #torch.cuda.empty_cache()
        
        return metrics_data

    def plot_step_by_step_comparison(metrics_data, dataset_label_mapping, target_class, output_dir):
        """
        Create side-by-side plots comparing metrics across steps for different lambda values using pure matplotlib.
        """
        # Set up the matplotlib style
        plt.rcParams.update({
            'figure.facecolor': 'white',
            'axes.facecolor': 'white',
            'axes.grid': True,
            'grid.color': '#E5E5E5',
            'grid.linestyle': '--',
            'font.family': 'sans-serif',
        })
        
        #
        
        # Create color map for lambda values
        n_lambdas = len(metrics_data['lambda_values'])
        colors = plt.cm.viridis(np.linspace(0, 1, n_lambdas))
        
        # Plot log probabilities
        for i, lambda_val in enumerate(metrics_data['lambda_values']):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

            metrics = metrics_data['metrics'][lambda_val]
            steps = metrics_data['steps']
            
            # Source probabilities
            ax1.plot(steps, metrics['source_log_probs'], 
                    label=f'Source Class',
                    color=colors[i], linestyle='-', alpha=0.7,
                    linewidth=2)
            # Target probabilities
            ax1.plot(steps, metrics['target_log_probs'],
                    label=f'Target Class',
                    color=colors[i], linestyle='--', alpha=0.7,
                    linewidth=2)
        
            ax1.set_xlabel('Steps', fontsize=12, fontweight='bold')
            ax1.set_ylabel('Log Probability', fontsize=12, fontweight='bold')
            ax1.set_title('Log Probabilities vs Steps', fontsize=14, fontweight='bold', pad=20)
            ax1.grid(True, color='#E5E5E5', linestyle='--', alpha=0.7)
            ax1.legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5),
                  frameon=True, fancybox=True, shadow=True)
            ax1.spines['top'].set_visible(True)
            ax1.spines['right'].set_visible(True)
            ax1.spines['left'].set_linewidth(1.5)
            ax1.spines['bottom'].set_linewidth(1.5)
            # Source distances
            ax2.plot(steps, metrics['source_distances'],
                    label=f'Source class with eta={lambda_val}',
                    color=colors[i], linestyle='-', alpha=0.7,
                    linewidth=2)
            # Target distances
            ax2.plot(steps, metrics['target_distances'],
                    label=f'Target class',
                    color=colors[i], linestyle='--', alpha=0.7,
                    linewidth=2)
        
            ax2.set_xlabel('Steps', fontsize=12, fontweight='bold')
            ax2.set_ylabel('Distance', fontsize=12, fontweight='bold')
            ax2.set_title('Distances vs Steps', fontsize=14, fontweight='bold', pad=20)
            ax2.grid(True, color='#E5E5E5', linestyle='--', alpha=0.7)
            ax2.legend(fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5),
                  frameon=True, fancybox=True, shadow=True)
            ax2.spines['top'].set_visible(True)
            ax2.spines['right'].set_visible(True)
            ax2.spines['left'].set_linewidth(1.5)
            ax2.spines['bottom'].set_linewidth(1.5)
        
        
            plt.suptitle(f'Metrics Evolution: to {dataset_label_mapping[target_class]}', 
                     fontsize=16, fontweight='bold', y=1.05)
        
            # Set background color and adjust layout
            fig.patch.set_facecolor('white')
            plt.tight_layout()
            
            # Save plot
            filename = f'_to_{dataset_label_mapping[target_class]}_{lambda_val}.png'
            plt.savefig(filename, 
                    dpi=300, 
                    bbox_inches='tight',
                    facecolor='white',
                    edgecolor='none')
            plt.close()
            






    def save_to_csv( target_class, dataset_label_mapping, query, response_source, hooked_generation):
        
        #source_label = dataset_label_mapping[source_class]
        target_label = dataset_label_mapping[target_class]    
        #task = f"{source_label} to {target_label}"    
        #filename = f"{task}_hooked_generations.csv"
        data = {
        'query': [query],
        'response_source': [response_source],
        'hooked_generation': [hooked_generation]
        }
    
        df = pd.DataFrame(data)
    
        #if Path(filename).exists():
           # df.to_csv(filename, mode='a', header=False, index=False)
       # else:
            #df.to_csv(filename, index=False)
            
            
        
    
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
                        lambda_val, centers, target_class, max_steps=100000,grad_norm_threshold=1e-3):
        calculator = TrajectoryCalculator(
        batch_encoded,
        new_class_center,
        center_tensor,
        original_probs,
        lambda_val,
        centers,
        target_class
    )

        stored_z_values = []
        logprobs = []
        distances = []

        for step in range(1, max_steps):
            new_z, trajectory, converged, grad_norm = calculator.get_z_at_step(step, grad_norm_threshold)
            
            if converged:
                print(f"Early stopping at step {step}, grad_norm: {grad_norm:.6f}")
                stored_z_values.append(new_z.squeeze().detach().cpu())
                break
                
                
            modified_dists = euclidean_dist(new_z, center_tensor.squeeze())
            modified_logprobs = F.log_softmax(-modified_dists/10, dim=-1)
    
            logprobs.append(modified_logprobs[:, target_class].item())
            distances.append(modified_dists[:, target_class].item())
            
            del modified_dists, modified_logprobs
        
            
    
            
            
        if len(stored_z_values) == 0:
            print(f"WARNING: Did not converge after {step} steps, using last z")
            stored_z_values.append(new_z.squeeze().detach().cpu())

        
        return [z.cuda() for z in stored_z_values], logprobs, distances
        
    
            #if round(target_logprobs[0].item(),2)==0:
                #print(f"Steering successful at step {step}")
                #print(f"Target logprob: {target_logprobs[0].item():.4f}")
                #print(f"Source logprob: {source_logprobs[0].item():.4f}")

                #print(f"Target distances: {modified_dists[:, target_class].item()}")
                #print(f"Source distances: {modified_dists[:, source_class].item()}")

                #return new_z.squeeze(), step, True
            
        
            #if step % 1 == 0:
                #print(f"Step {step}")
                #print(f"Target logprob: {target_logprobs[0].item():.4f}")
                #print(f"Source logprob: {source_logprobs[0].item():.4f}")

                #print(f"Target distances: {modified_dists[:, target_class].item()}")
                #print(f"Source distances: {modified_dists[:, source_class].item()}")

            
            #print("Failed to achieve steering in maximum steps")
        #return None, max_steps, False
    
    
    def generate_with_steered_features(model, tokenizer, layer_num, input_ids, attention_mask, 
                                 steered_z, encoder, answer_start_idx):
        def hook_fn(q_post, hook):
            #print('steered_z',steered_z.size())
            curr_len = q_post.size(1)
            # Move only necessary portion of steered_z to GPU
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

        generated = input_ids[:, :answer_start_idx].clone()
        curr_attention_mask = attention_mask[:, :answer_start_idx].clone()
        should_stop = False
        hooked_generation = ""
        max_new_tokens = min(512-answer_start_idx, 100)  # Add reasonable cap
    
        try:
            for _ in range(max_new_tokens):
                if should_stop:
                    break
                
                # Clear cache before major computation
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
            
                # Check for stop markers
                for marker in ['### Instruction:','### Input:', '\n', '###']:
                    if marker in hooked_generation:
                        hooked_generation = hooked_generation.split(marker)[0].strip()
                        hooked_generation = ' '.join(hooked_generation.split())
                        should_stop = True 
                        break
                    
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print("CUDA OOM at batch 0. Skipping to next batch...")
                return None
            raise e
        #print('sentences in hooked_generation',count_sentences_nltk(hooked_generation))
        print('*************************************')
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

    def save_generation_to_csv(description, code, original_response, unsteered_response, hooked_generation, target_class, lambda_val, test_idx, input_file_path, root_dir, dataset_label_mapping):
        """Save generation results including unsteered and steered responses to CSV"""
        
        # Create results directory
        results_dir = os.path.join(root_dir, 'steering_resultsscratch')
        os.makedirs(results_dir, exist_ok=True)
        csv_file = get_output_path(
            input_file_path, 
            target_class, 
            lambda_val, 
            dataset_label_mapping,
            root_dir
        )        
        
        # Prepare row data with both unsteered and steered responses
        row_data = {
            'test_index': test_idx,
            'query': description,
            'code': code,
            'original_response': original_response,  # Original response from dataset
            'unsteered_response': unsteered_response,  # Response without steering
            'steered_response': hooked_generation,  # Response after steering
            
            'target_class': dataset_label_mapping[target_class],
            'lambda_val': lambda_val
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
        
        print(f"\nSaved generation with unsteered and steered responses to: {csv_file}")
        
        
        
    def generate_unsteered_response(model, tokenizer, input_ids, attention_mask, answer_start_idx, encoder, layer_num, hf_model):
        """Generate deterministic unsteered response from the HuggingFace model"""
        # Set seeds for reproducibility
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
            
    
    def process_batch_test(idx, test_input_ids, test_attention_masks,test_encoded_features, test_labels,reference_answers,
                      centers, lambda_vals, dataset_label_mapping,
                      checkpoint_path, file_path_test,output_file,target_class, model, tokenizer, encoder, layer_num,generation_seed=42):
        
        
        desc = f"Steering  -> {dataset_label_mapping[target_class]}"
        #tracker = RealTimeBertTracker(desc=desc)
        start=time.time()

        torch.manual_seed(generation_seed)
    
        # Get center information
        center_types = list(centers.keys())
        center_tensor = torch.stack([centers[t] for t in center_types])
        print("Center tensor requires_grad:", center_tensor.requires_grad)
        new_class_center = center_tensor[target_class]
        
        distances, labels=calculate_pairwise_center_distances(centers)
        visualize_distance_matrix(distances, labels)

        #class_matches,class_counts = gather_class_matches(idx,test_input_ids,test_attention_masks,input_idstest_strip,attention_masktest_strip,test_encoded_features, test_labels, centers, batch_size=1)
       
        all_data = gather_encodings(idx, test_input_ids, test_attention_masks,test_encoded_features, test_labels, reference_answers,centers, batch_size=1)


        batch_size = 1
        num_samples = all_data['encoded_values'].size(0)
        total_generations = {lambda_val: 0 for lambda_val in lambda_vals}
        print('num_samples',num_samples)
        print('batch_size',batch_size)

        for batch_start in range(0, num_samples, batch_size):
            try:
                
                generation_done = False
                #torch.cuda.empty_cache()
                batch_end = min(batch_start + batch_size, num_samples)
                batch_encoded = all_data['encoded_values'][batch_start:batch_end].to('cuda')
                batch_input_ids = all_data['input_ids'][batch_start:batch_end].squeeze(0).to('cuda')
                batch_attention_mask = all_data['attention_mask'][batch_start:batch_end].squeeze(0).to('cuda')
                batch_idx = all_data['idx'][batch_start:batch_end].squeeze(0).to('cuda')
                
                batch_reference = all_data['reference_answers'][batch_start:batch_end]

                generated_text = tokenizer.decode(batch_input_ids[0], skip_special_tokens=True)
                input_parts = generated_text.split("### Response:")
                
                
                if len(input_parts) > 1:
                    
                    input_content = input_parts[0].strip()
                    unsteered_response = input_parts[1].strip()
                    
                    desc_parts = input_content.split("### Input:")
                    if len(desc_parts) > 1:
                        ic = desc_parts[1].strip()
                        description = ic.split("Description:")[1].split("Code:")[0].strip()
                        code = ic.split("Code:")[1].strip()
                    else:
                        description = input_content
                        code = ""

                    #input_content = input_parts[1].split("### Response:")[0].strip()
                    #description = input_content.split("Description:")[1].split("Code:")[0].strip()
                    #code = input_content.split("Code:")[1].strip()
                    #original_response = generated_text.split("### Response:")[1].strip() if "### Response:" in generated_text else ""
                else:
                    continue
                
                
                with torch.no_grad():
                    q, encoded_features = process_batch_train(
                    model, batch_input_ids, batch_attention_mask, encoder, layer_num)

                
                original_dists = euclidean_dist(encoded_features, center_tensor.squeeze())
                original_probs = F.softmax(-original_dists / 10, dim=-1)  
                
                
                print("\nTracking log probabilities across gradient steps...")
                for lambda_val in lambda_vals:
                    steered_z, logprobs, distances_list = get_steered_features(
                    encoded_features, new_class_center, center_tensor, original_probs,
                    lambda_val, centers, target_class)

                    print('steered_z', len(steered_z))

                    for j, i in enumerate(steered_z):
                        if len(steered_z) == 1:
                            #torch.cuda.empty_cache()
                            hooked_generation = generate_with_steered_features(
                            model, tokenizer, layer_num,
                            batch_input_ids, batch_attention_mask,
                            i, encoder, batch_idx.item())

                            print('unsteered_response', unsteered_response)
                            print('hooked_generation', hooked_generation)
                            print('reference', batch_reference[0])
                            print('INFERENCE DONE IN ', time.time() - start)

                            if hooked_generation:
                                total_generations[lambda_val] += 1
                                root_dir = os.path.dirname(os.path.dirname(checkpoint_path))
                                save_generation_to_csv(
                                description=description,
                                code=code,
                                original_response=batch_reference[0],
                                unsteered_response=unsteered_response,
                                hooked_generation=hooked_generation,
                                target_class=target_class,
                                lambda_val=lambda_val,
                                test_idx=batch_start,
                                input_file_path=file_path_test,
                                root_dir=root_dir,
                                dataset_label_mapping=dataset_label_mapping)
                        else:
                            continue

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"CUDA OOM at batch {batch_start}. Skipping to next batch...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

        print("\n" + "=" * 60)
        print("GENERATION STATISTICS")
        print("=" * 60)
        

                    
        
    # Calculate centers from training data
    train_data_points = read_csv(args.file_path)
    train_dataset = CustomDataset(train_data_points, tokenizer, args.max_length)
    dataset_label_mapping = train_dataset.label_to_type
    
    
    
    fixed_centers_path = f"ideal_centers_layer_{layer_num}_size_30.pt" #ideal_centers_layer_15_size_30.pt
    if os.path.exists(fixed_centers_path):
        print(f"\nLoading pre-calculated centers from {fixed_centers_path}")
        centers = torch.load(fixed_centers_path)
        centers = {k: v.to('cuda') for k, v in centers.items()}
    else:
        print(f"\n{fixed_centers_path} not found. Computing from training data...")
        centers = calculate_centers_in_batches(
        train_dataset, args, tokenizer, model, local_encoder,
        layer_num, batch_size=args.centre_batch_size)

    
   
    test_data_points = read_csv(args.file_path_test)
    
    test_dataset = TestDataset(
    data_points=test_data_points,
    tokenizer=tokenizer,
    max_length=args.max_length,
    target_feedback_type=dataset_label_mapping[args.target_class])

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,  # Keep batch size 1 since we're processing one at a time
        num_workers=4,
        shuffle=False  # No need to shuffle test data
    )
    print("#######",len(test_dataloader))
   
    print("\nAnalyzing center probabilities across dataset...")
    
    print(f"\nProcessing {len(test_dataset)} test samples in chunks...")
    chunk_results = process_test_samples_in_chunks(
        test_dataloader, model, local_encoder, layer_num, chunk_size=10
    )
    
   
    if chunk_results['encoded_features'].numel() > 0:
        
        
        process_batch_test(
            chunk_results['idx'],
            chunk_results['input_ids'],
            chunk_results['attention_masks'],
            chunk_results['encoded_features'],
            chunk_results['labels'],
            chunk_results['reference_answers'],
            centers,
            args.lambda_vals,
            dataset_label_mapping, args.checkpoint_name, args.file_path_test, args.output_csv,
            args.target_class, model, tokenizer, local_encoder, layer_num)
    else:
        print("Warning: No valid encoded features for test data")
        class_matches = {}
        class_counts = {}
 
    

def analyze_steering_results(target_class,  dataset_label_mapping, test_datapoints, lambda_val):
    """Analyze steering results and save to CSV"""
    successful_cases = []
    total_attempts = 0
    
    print("\n=== Analyzing Steering Results ===")
    #print(f"Source Class: {dataset_label_mapping[class_chosen]}")
    print(f"Target Class: {dataset_label_mapping[target_class]}")
    
    def determine_success(target_class, bert_pred):
        """Determine success based on target class and BERT prediction"""
        success_criteria = {
            0: lambda x: x == [1,0],       # Remember -> Understand
            1: lambda x: x in [0,1, 2],  # Understand -> Remember/Apply
            2: lambda x: x in [1,2, 3],  # Apply -> Understand/Analyze
            3: lambda x: x in [2,3, 4],  # Analyze -> Apply/Evaluate
            4: lambda x: x in [3,4, 5],  # Evaluate -> Analyze/Create
            5: lambda x: x == [4,5]        # Create -> Evaluate
        }
        
        if target_class in success_criteria:
            return success_criteria[target_class](bert_pred)
        return False
    
    # Keep track of all generations
    generation_count = 1
    while True:
        next_generation = globals().get(f'hooked_generation_{generation_count}')
        if next_generation is None:
            break
            
        # Get test datapoint details
        test_idx = generation_count - 1  # Adjust if your indexing is different
        if test_idx < len(test_datapoints):
            test_point = test_datapoints[test_idx]
                        
            # Extract query and code from test point
            input_parts = test_point['prompt'].split("### Input:")
            if len(input_parts) > 1:
                input_content = input_parts[1].split("### Response:")[0].strip()
                query = input_content.split("Description:")[1].split("code:")[0].strip()
                code = input_content.split("code:")[1].strip()
                original_response = test_point['feedback']
            else:
                query = test_point['description']
                code = test_point['code']
                original_response = test_point['feedback']
                
            total_attempts += 1
        
            # Check success based on BERT prediction and target class
            
            
            # Store generation info
            generation_info = {
                'test_index': test_idx,
                'query': query,
                'code': code,
                'original_response': original_response,
                'generation': next_generation,
                
                'target_class': target_class,
                
                'lambda_val': lambda_val
            }
            
            # Save to CSV regardless of success
            #save_generation_results(generation_info, '.', dataset_label_mapping)
            
            
        
        generation_count += 1
    
    # Print analysis summary
    print(f"\nTotal generations analyzed: {total_attempts}")
    print(f"Successful cases: {len(successful_cases)}")
    if total_attempts > 0:
        success_rate = (len(successful_cases) / total_attempts) * 100
        print(f"Success rate: {success_rate:.2f}%")
    
    return {
        'successful_cases': successful_cases,
        'total_attempts': total_attempts,
        'success_rate': (len(successful_cases) / total_attempts * 100) if total_attempts > 0 else 0
    }

def get_optimal_steering_parameters(analysis_results):
    """Process optimal parameters from analysis results"""
    optimal_params = {
        'successful_cases': analysis_results['successful_cases'],
        'success_rate': analysis_results['success_rate'],
        'total_attempts': analysis_results['total_attempts']
    }
    
    return optimal_params



def process_checkpoint(args, checkpoint_path, sample_sizes, output_dir, logger):
    """Process a single checkpoint with multiple sample sizes"""
    
    layer_num, coefficient = extract_checkpoint_info(checkpoint_path)
    for sample_size in sample_sizes:
        #logger.info(f"Processing sample size: {sample_size}")
        args.sample_size = sample_size
        test_data_points = read_csv(args.file_path_test)
        temp_tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
        temp_tokenizer.pad_token = temp_tokenizer.eos_token
        temp_tokenizer.padding_side = "right"
        temp_dataset = CustomDataset(test_data_points, temp_tokenizer, args.max_length)
        dataset_label_mapping = temp_dataset.label_to_type
        
        process_and_plot_checkpoint(args, checkpoint_path)
        print("\nAnalyzing steering results...")
        for lambda_val in args.lambda_vals:
            bert_predictions = []
            generation_count = 1
            
            while True:
                next_generation = globals().get(f'hooked_generation_{generation_count}')
                if next_generation is None:
                    break
                
                test_idx = generation_count - 1
                if test_idx < len(test_data_points):
                    test_point = test_data_points[test_idx]
                
                    input_parts = test_point['prompt'].split("### Input:")
                    if len(input_parts) > 1:
                        input_content = input_parts[1].split("### Response:")[0].strip()
                        query = input_content.split("Description:")[1].split("code:")[0].strip()
                        code = input_content.split("code:")[1].strip()
                    else:
                        query = test_point['description']
                        code = test_point['code']
                        
                        
                    
                       
                generation_count += 1        
                
            analysis_results = analyze_steering_results(
                args.target_class,
                dataset_label_mapping,
                test_data_points,
                lambda_val )
        
        #optimal_params = get_optimal_steering_parameters(analysis_results)
        
            print(f"\n=== Results for lambda = {lambda_val} ===")
            print(f"Success Rate: {analysis_results['success_rate']:.2f}%")
            print(f"Total Attempts: {analysis_results['total_attempts']}")
            print(f"Successful Cases: {len(analysis_results['successful_cases'])}")
            
            
            optimal_params = get_optimal_steering_parameters(analysis_results)
            
            # Log results
            logger.info(f"\nResults for lambda={lambda_val}, sample_size={sample_size}:")
            logger.info(f"Success Rate: {optimal_params['success_rate']:.2f}%")
            logger.info(f"Total Attempts: {optimal_params['total_attempts']}")
            logger.info(f"Successful Cases: {len(optimal_params['successful_cases'])}")
            
        '''    
        for class_type, data in class_matches.items():
            total_class_samples = class_counts[class_type]

            results['layer_num'].append(layer_num)
            results['coefficient'].append(coefficient)
            results['sample_size'].append(sample_size)
            results['class_type'].append(class_type)
            results['total_samples'].append(total_class_samples)
            results['matched_samples'].append(len(data['encoded_values']))
            match_percentage = (len(data['encoded_values']) / total_class_samples* 100) if data['count'] > 0 else 0
            results['match_percentage'].append(match_percentage)
            
    
        save_results(results, output_dir)
        logger.info(f"Saved results for sample size {sample_size}")
        ''' 
        
    
    #return results



def main():
    parser = argparse.ArgumentParser(description="Inference with SAE and LLM")
    
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--sae_dir", type=str, required=True)
    
    parser.add_argument("--file_path", type=str,
                    default="data/data_cognitive/generated_train_set.csv")

    parser.add_argument("--file_path_val", type=str, default=None)

    parser.add_argument("--file_path_test", type=str, required=True)
    
    parser.add_argument("--output_csv", type=str,default='generatedunew.csv' , help="Path to save the output CSV file")

    parser.add_argument("--batch_size", type=int, default=10, help="Batch size for inference")
    parser.add_argument("--centre_batch_size", type=int, default=30, help="Batch size for inference")

    
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--activation_size", type=int, default=512, help="Activation size for SAE")
    parser.add_argument("--l1_alpha", type=float, default=0.003, help="L1 regularization parameter for SAE")
    #parser.add_argument("--sample_size", type=int, default=1300, help="Sample size for each type")
    
    
    parser.add_argument("--target_class", type=int, required=True,
                     help="Target class to steer towards (0-5 for the six cognitive levels)")  
    #parser.add_argument("--class_chosen", type=int, required=True,
                     #help="chosen class to steer towards (0-5 for the six cognitive levels)")
   
    
    
    parser.add_argument("--sample_sizess", type=int, nargs='+', default=[30], help="sample size for feature modification")
    parser.add_argument("--lambda_vals", type=float, nargs='+', default=[0.8], help="Lambda values for feature modification")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=120, help="Number of warmup steps for the learning rate scheduler")
    parser.add_argument("--beta1", type=float, default=0.9, help="beta1")
    parser.add_argument("--beta2", type=float, default=0.99, help="beta2")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    parser.add_argument('--checkpoint_name', type=str, default='checkpoint_l1_coef_0.003_epoch_1_layer_15.pth',
                    help='model checkpoint')

    
    args = parser.parse_args()
    set_all_seeds(args.seed)
    
    root_folder = args.sae_dir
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
