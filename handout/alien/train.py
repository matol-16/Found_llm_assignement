"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch

from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""

    rows = torch.randint(low=0, high=data.shape[0], size=(batch_size,), generator=generator)

    batch = data[rows]

    x=batch[:,:-1]
    y=batch[:,1:]
    return x,y

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""

    x_max= logits.max(dim=-1).values.unsqueeze(-1)
    right=(logits-x_max)-torch.log((logits-x_max).exp().sum(-1).unsqueeze(-1))    
    return -right[torch.arange(logits.shape[0]), targets].mean()


def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""
    
    #store the argmax 
    N=logits.shape[0]
    logits_e = (logits - logits.max(dim=-1).values.unsqueeze(-1)).exp()
    logits_prob = logits_e/logits_e.sum(-1).unsqueeze(-1)
    
    nb_A= int(amino_acid_of.max())+1
        
    m = (amino_acid_of[:,None] == torch.arange(nb_A)[None,:]).float()
    
    A_probs = logits_prob@m
    
    predictions = A_probs.argmax(dim=-1)
    
    target_a = amino_acid_of[targets]
    
    return (target_a==predictions).float().mean().item()


# Write your training script here (see Part 3 of the handout).

if __name__ == "__main__":
    
    run_dir="/users/eleves-b/2023/mathias.ollu/repos/Found_llm_assignement/handout/run_1"
    
    cfg= ModelConfig()
    
    N_optim_steps= 10000
    batch_size=512
    
    test_split_size=3000
    
    N_eval = 500 #eval every 500 steps. Also used for checkpointing
    
    lr= 0.01 #learning rate
    
    seed = 0
    
    generator = torch.Generator().manual_seed(seed)
    

    #load the data
    
    train_split= load_split("train")
    valid_split= load_split("valid")
    test_split=train_split[-test_split_size:]
    train_split=train_split[:-test_split_size]
    
    codon_length=find_codon_length(train_split)
    
    codon_vocab = build_vocabulary(train_split,codon_length)
    
    cfg.vocab_size=len(codon_vocab)
    
    #encode all datasets
    
    train_split_codons=encode(train_split,codon_vocab, codon_length)
    test_split_codons=encode(test_split,codon_vocab, codon_length)
    valid_split_codons=encode(valid_split,codon_vocab, codon_length)
    
    T = train_split_codons.shape[1]

    
    #setup the model, init its parameters
    
    model = TransformerLM(cfg)
    
    #setup optimizer and scheduler
    
    max_lr = 6e-4
    min_lr = 6e-5
    warmup_steps = 400

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)

    # I use linear warmup + cosine decay as in GPT-2
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1e-6,
        end_factor=1.0,
        total_iters=warmup_steps,
    )

    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(N_optim_steps - warmup_steps), eta_min=min_lr
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps])
    
    #loop on databatches
    
    for iter in range(N_optim_steps):
        
        batch_x, batch_y = get_batch(train_split_codons, batch_size, generator)
                        
        logits=model(batch_x) #size (N,T-1,V)
        
        targets=batch_y #size (N,T-1)
        
        #loss expects (N,V), (N,). I flatten the first 2 dimensions 
        # (computing loss on all tokens of a seqeunce is like having larger batches)
        
        #to match evaluation, we compute the loss only on the codons between positions 2 and L-1
        logits_flat=logits[:,1:,:].reshape(batch_size*(T-2),cfg.vocab_size)
        targets_flat = targets[:,1:].reshape(batch_size*(T-2))
        
        loss = cross_entropy(logits_flat, targets_flat)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        optimizer.zero_grad()
        
        #evaluation / checkpointing
        
        if iter%N_eval==0 or iter == N_optim_steps-1:
            with torch.no_grad():
                #eval the model.
                
                #forward pass on test split (maybe per batches ?)
                
                x=test_split_codons[:,:-1] #(N,V)
                targets_test=test_split_codons[:,1:] #(N,)
                logits_test = model(x)
                
                #compute accuracy
                
                
                logits_test_flat=logits_test[:,1:,:].reshape(test_split_size*(T-2),cfg.vocab_size)
                targets_test_flat = targets_test[:,1:].reshape(test_split_size*(T-2))
                
                predicted = logits_test_flat.argmax(dim=-1)

                accuracy = (predicted == targets_test_flat).float().mean().item()

                loss = cross_entropy(logits_test_flat, targets_test_flat)

                #record accuracy and loss:
                
                
            #save checkpoint:
            
            folder = run_dir+f"_N_{iter}"
            save_checkpoint(model, folder,iter, codon_vocab)      
            
        
     #end of training, evaluate on validation step:
     
    with torch.no_grad():
        #eval the model on valid set
        
        N_val_steps = len(valid_split_codons)//batch_size
        
        for iter in range(N_val_steps:)
        
            batch_x, batch_y = get_batch(valid_split_codons, batch_size, generator)
            #forward pass on test split (maybe per batches ?)
 
            logits_valid = model(batch_x)
            
            #compute accuracy
            
            
            logits_valid_flat=logits_valid[:,1:,:].reshape(batch_size*(T-2),cfg.vocab_size)
            targets_valid_flat = batch_y[:,1:].reshape(batch_size*(T-2))
            
            predicted = logits_valid_flat.argmax(dim=-1)

            accuracy = (predicted == targets_valid_flat).float().mean().item()

            loss = cross_entropy(logits_valid_flat, targets_valid_flat)

            #record accuracy and loss:

        
        
        