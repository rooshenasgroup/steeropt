import argparse
import csv
from typing import List, Dict
import random
import os
import torch
import math
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from functools import partial
from torch.utils.data import Dataset, DataLoader, DistributedSampler,random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoTokenizer, AutoModel,AutoConfig,AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType
from torch.cuda.amp import autocast, GradScaler
import time
import wandb
from abc import ABC, abstractmethod
from torch import nn

from torchtyping import TensorType
from transformer_lens import HookedTransformer,HookedTransformerConfig

#from transformer_lens.pretrained.weight_conversions import convert_llama_weights
import datetime
import sys
csv.field_size_limit(sys.maxsize)

def read_csv(file_path: str) -> List[Dict]:
    data_points = []
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            data_points.append({
                'type': row['type'],
                'description': row['description'],
                'code': row['code'],
                'language': row['language'],
                'level': row['level'],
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

class CustomDataset(Dataset):
    def __init__(self, data_points, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Process data points to include all feedbacks
        self.data_points = []
        feedback_types = ['remember', 'understand', 'apply', 'analyze', 'evaluate', 'create']
        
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
        
        encoding = self.tokenizer(
            prompt,
            padding='max_length',
            truncation=True,
            max_length= self.max_length ,
            return_tensors="pt"
        )
        
        feedback_label = self.type_to_label[dp['feedback_type']]
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'type_label': feedback_label,
            'answer': dp['feedback']
        }
    
    def print_example(self, idx):
        print(f"\nPrinting example at index {idx}:")
        dp = self.data_points[idx]
        encoded_dp = self[idx]
        print("\nInput:")
        print(dp['input'])
        print("\nFeedback Type:", dp['feedback_type'])
        print("Feedback:", dp['feedback'])
        print("\nEncoded and Decoded:")
        print("Encoded:", encoded_dp['input_ids'])
        print("Decoded:", self.tokenizer.decode(encoded_dp['input_ids']))
        print(f"\nFeedback Type Label: {encoded_dp['type_label']} (Type: {self.label_to_type[encoded_dp['type_label']]})")

    def print_random_examples(self, num_examples=6):
        print(f"\nPrinting {num_examples} random examples from the dataset:")
        for _ in range(num_examples):
            idx = random.randint(0, len(self) - 1)
            self.print_example(idx)
            print("-" * 50)

    def print_type_mapping(self):
        print("\nFeedback Type to Label Mapping:")
        for fb_type, label in self.type_to_label.items():
            print(f"Type: {fb_type} -> Label: {label}")



def save_checkpoint(encoder, optimizers, schedulers, epoch, l1_coeff,args):
    checkpoint = {
        'epoch': epoch,
        'encoder_state_dict': encoder.state_dict(),
        'optimizer_state_dicts': [optimizer.state_dict() for optimizer in optimizers],
        'scheduler_state_dicts': [scheduler.state_dict() for scheduler in schedulers],
        'l1_coeff': l1_coeff
    }
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.save_dir, f"checkpoint_l1_coef_{l1_coeff}_epoch_{epoch}_layer_{args.layer_num}.pth")
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at {checkpoint_path}")



class FunctionalSAE(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.activation_size = args['activation_size']
        self.n_dict_components = 96
        self.l1_alpha = args['l1_alpha']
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
             
        decoder_norms = torch.norm(self.decoders[encoder_idx], 2, dim=-1)
        learned_dict = self.decoders[encoder_idx] / torch.clamp(decoder_norms, 1e-8)[:, None]
        x_hat = torch.einsum("nd,bn->bd", learned_dict, c)
        batch_slice = batch[:, :, encoder_idx, :]  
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

        l_l1 = self.l1_alpha * torch.norm(c, 2, dim=-1).mean()
        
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







def get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * (current_step - num_warmup_steps) / (num_training_steps - num_warmup_steps)))
    return LambdaLR(optimizer, lr_lambda, last_epoch=-1)

class ActivationCache:
    def __init__(self,layer_num):
        self.cache = {}
        self.layer_num = layer_num
    def hook_fn(self, module, input, output):
        self.cache[f'blocks.{self.layer_num}.attn.hook_q'] = output.detach().cpu()

def get_activation(model, input_ids, attention_mask,layer_num):
    activation_cache = ActivationCache(layer_num)
    hook = model.blocks[layer_num].attn.hook_q.register_forward_hook(activation_cache.hook_fn)
    
    with torch.no_grad():
        # HookedTransformer expects tokens directly, not input_ids
        #print('------------>',input_ids.size())
        model(input_ids)  # Remove attention_mask argument
    
    hook.remove()
    return activation_cache.cache[f'blocks.{layer_num}.attn.hook_q'].cuda()



def load_checkpoint(encoder, optimizers, schedulers, checkpoint_path):
    """Load checkpoint and return the starting epoch and l1 coefficient"""
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}")
        return 0, None
    
    checkpoint = torch.load(checkpoint_path)
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    
    # Load optimizer states
    for optimizer, state_dict in zip(optimizers, checkpoint['optimizer_state_dicts']):
        optimizer.load_state_dict(state_dict)
    
    # Load scheduler states
    for scheduler, state_dict in zip(schedulers, checkpoint['scheduler_state_dicts']):
        scheduler.load_state_dict(state_dict)
    
    return checkpoint['epoch'] + 1, checkpoint['l1_coeff']



def train_model(args,l1_coeff, run_name):
    local_encoder = FunctionalSAE(args.__dict__ | {"l1_alpha": l1_coeff}).to('cuda')
 
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="cpu",
        torch_dtype=torch.float32
    )
    #print('hf_model',hf_model)
    nn_model = HookedTransformer.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    device="cpu",
    hf_model=hf_model)

    model=nn_model.to('cuda')
    #print(model.cfg)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side='right'

    print("Finetuned phi  model loaded successfully!")

    
    data_points = read_csv(args.file_path)
    train_dataset = CustomDataset(data_points, tokenizer, args.max_length)
    #train_dataset.print_random_examples()
    #print(radha)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    #train_dataset.print_random_examples()
    
    #print(radha)
    data_points_val = read_csv(args.file_path_val)
    valid_dataset = CustomDataset(data_points_val, tokenizer,  args.max_length)
    valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True)


    data_points_test = read_csv(args.file_path_test)
    test_dataset = CustomDataset( data_points_test, tokenizer,  args.max_length)
    test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=True)
   

    num_training_steps=len( train_dataloader)*args.epoch

    print('num_training_steps',num_training_steps)
   
    encoder_optims = []
    schedulers = []
    #num_training_steps = (len(train_dataloader) // args.batch_size) * args.epoch
    for i in range(local_encoder.attention_heads):
        params = [local_encoder.encoders[i], local_encoder.encoder_biases[i], local_encoder.decoders[i]]
        encoder_optims.append(torch.optim.Adam(params, lr=args.learning_rate, betas=(args.beta1, args.beta2)))
        schedulers.append(get_lr_scheduler(encoder_optims[-1], args.warmup_steps, num_training_steps))



    start_epoch = 0
    if args.resume_from:
        start_epoch, loaded_l1_coeff = load_checkpoint(local_encoder, encoder_optims, schedulers, args.resume_from)
        if loaded_l1_coeff != l1_coeff:
            print(f"Warning: Loaded checkpoint has different l1_coeff ({loaded_l1_coeff}) than specified ({l1_coeff})")
        print(f"Resuming training from epoch {start_epoch}")



    wandb.init(project="SAE_ft_all_layers", name=run_name,config=args.__dict__ | {"l1_alpha": l1_coeff})

    def evaluate(dataloader):
        local_encoder.eval()
        total_losses = [0] * local_encoder.attention_heads 
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to('cuda')
                #print('--------------------->',input_ids.size())
                attention_mask = batch['attention_mask'].to('cuda')
                
                with autocast():
                    
                    acts = get_activation(model, input_ids, attention_mask,args.layer_num)

                    for encoder_idx in range(local_encoder.attention_heads):
                        loss, x_hat, c, l_reconstruction, l_l1, loss_data, aux_data,active_percentage=local_encoder(acts,encoder_idx)
                        ('valid',loss.item())
                        total_losses[encoder_idx] += loss.item()
                

                torch.cuda.empty_cache()
                del acts
                del batch

             
        avg_losses = [total_loss / len(dataloader) for total_loss in total_losses]
        overall_avg_loss = sum(avg_losses) / len(avg_losses)  
        return overall_avg_loss




    
    log_interval = 800
    global_step = 0
    for epoch in range(args.epoch):
        
        for batch_idx, batch in enumerate( train_dataloader):
            
            device='cuda'
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            type_labels = batch['type_label'].to(device)
            acts = get_activation(model, input_ids, attention_mask,args.layer_num)
            #print('acts---------->',acts.size())
            
            for encoder_idx in range(local_encoder.attention_heads):
                
                
                loss, x_hat, c, l_reconstruction, l_l1, loss_data, aux_data,active_percentage=local_encoder(acts,encoder_idx)
                
                loss.backward()
                params = [local_encoder.encoders[encoder_idx], 
                          local_encoder.encoder_biases[encoder_idx], 
                          local_encoder.decoders[encoder_idx]]

                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)

                encoder_optims[encoder_idx].step()
                schedulers[encoder_idx].step()
                encoder_optims[encoder_idx].zero_grad()

                wandb.log({
                    "step": global_step,
                    f"encoder_{encoder_idx}/train_loss": loss.item(),
                    f"encoder_{encoder_idx}/train_l1_loss": l_l1.item(),
                    f"encoder_{encoder_idx}/learning_rate": schedulers[encoder_idx].get_last_lr()[0],
                    f"encoder_{encoder_idx}/active_percentage": active_percentage

                })


            global_step += 1
            if global_step % log_interval == 0:
               valid_loss = evaluate(valid_dataloader)
               test_loss = evaluate(test_dataloader)
               wandb.log({
                    "step": global_step,
                    "test_loss":test_loss,
                    "valid_loss":valid_loss 
                    })
         
        if (epoch + 1) % 1 == 0:
           save_checkpoint(local_encoder, encoder_optims, schedulers, epoch, l1_coeff,args)

    wandb.finish()
    return local_encoder
                #loss = model(input_ids, return_type="loss")
                
                #final_loss =model.run_with_hooks(input['input_ids'], return_type="loss", fwd_hooks=[("blocks.0.attn.hook_q", partial(replacement_hook,label=labels, encoder=local_encoder))])
            
            
 
def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Llama model with contrastive and KL divergence loss")
    parser.add_argument("--file_path", type=str, default='...',required=True, help="Path to the CSV file")
    parser.add_argument("--file_path_val", type=str, default='...',required=True, help="Path to the VALID CSV file")
    parser.add_argument("--file_path_test", type=str, default='...',required=True, help="Path to the TEST CSV file")


    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--epoch", type=int, default=40, help="Current epoch number")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--model_name", type=str, default="...",required=True, help="Name or path of the pre-trained model")
    parser.add_argument("--learning_rate", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--resume_from", type=str, default=None, 
                       help="Path to checkpoint file to resume training from")
    parser.add_argument("--beta1", type=float, default=0.9, help="beta1")
    parser.add_argument("--beta2", type=float, default=0.99, help="beta2")

    parser.add_argument("--layer_num", type=int, default=15, 
                       help="Layer number (0-31) to extract activations from", 
                       choices=range(32))

  
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA for fine-tuning")
    parser.add_argument("--warmup_steps", type=int, default=48, help="Number of warmup steps for the learning rate scheduler")
    parser.add_argument("--alpha", type=float, default=0.4, help="Weight for KL divergence loss")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of updates steps to accumulate before performing a backward/update pass")
    parser.add_argument("--classifier_scale", type=float, default=1.0, help="classifier_scale")
    parser.add_argument("--save_dir", type=str, default="...",required=True, help="Directory to save the model")
    parser.add_argument("--run_name", type=str, default='phi_nonshared_math_style', help="Custom name for the wandb run")

    parser.add_argument("--activation_size", type=int, default=512, help="Maximum dictionary components")
    parser.add_argument("--l1_alpha", nargs='+', type=float, default=[0.003], help="List of L1 alphas to train with")
    
    args = parser.parse_args()
    
    
    for l1_coeff in args.l1_alpha:
       print(f"Training with L1 coefficient: {l1_coeff}")
       run_name = f"{args.run_name}_l1_{l1_coeff}_layer_{args.layer_num}"
       train_model(args, l1_coeff, run_name)
       
if __name__ == "__main__":
    main()

