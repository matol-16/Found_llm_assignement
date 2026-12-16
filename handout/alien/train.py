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
import matplotlib.pyplot as plt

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

def plot_eval(history, run_dir):
    fig, ax = plt.subplots(2,1)
    ax[0].plot(history["eval_steps"], history["test_loss"], label="Test_loss")
    ax[0].plot(history["eval_steps"], history["valid_loss"], label="Valid_loss")
    ax[1].plot(history["eval_steps"], history["test_acc"], label="test_acc")
    ax[1].plot(history["eval_steps"], history["valid_acc"], label="valid_acc")
    ax[1].plot(history["eval_steps"], history["test_amino_acc"], label="test_amino_acc")
    ax[1].plot(history["eval_steps"], history["valid_amino_acc"], label="valid_amino_acc")

    ax[0].set_xlabel("Steps")
    ax[1].set_xlabel("Steps")
    ax[0].legend()
    ax[1].legend()

    fig.savefig(run_dir+"/eval_plot.png")
    plt.close(fig)

# Write your training script here (see Part 3 of the handout).

if __name__ == "__main__":
    
    # run_dir="/users/eleves-b/2023/mathias.ollu/repos/Found_llm_assignement/handout/run_3"
    
    # cfg= ModelConfig()
    # cfg.d_model=128
    # cfg.n_layers=2
    # cfg.n_heads=4
    # cfg.d_mlp=256
    # cfg.attn_window=0  # 0: each codon attends to itself and all previous codons; w > 0: to itself and the w - 1 previous ones
    # cfg.rope_base = 10000.0
    
    # N_optim_steps= 10000
    # # N_optim_steps=20
    # batch_size=512
    # batch_size_val=1000
    
    # test_split_size=3000
    
    # N_eval = 500 #eval every 500 steps. Also used for checkpointing
    
    # max_lr = 5e-4
    # min_lr = 6e-5
    # warmup_steps = 400
    
    # seed = 0
    
    # weight_decay=1.0
    
    #Grokking
    
    run_dir="/users/eleves-b/2023/mathias.ollu/repos/Found_llm_assignement/handout/run_grokking_20"

    cfg= ModelConfig()
    cfg.d_model=16
    cfg.n_layers=1
    cfg.n_heads=4
    cfg.d_mlp=512
    cfg.attn_window=2  # 0: each codon attends to itself and all previous codons; w > 0: to itself and the w - 1 previous ones
    cfg.rope_base = 10000.0
    
    N_optim_steps= 2000
    # N_optim_steps=20
    batch_size=128
    batch_size_val=1000
    
    test_split_size=3000
    
    N_eval = 50 #eval every 500 steps. Also used for checkpointing
    
    max_lr = 1e-3
    min_lr = 1e-6
    warmup_steps = 500
    
    seed = 5
    
    weight_decay=2.5
    beta_1=0.90
    beta_2=0.999
    
    generator = torch.Generator().manual_seed(seed)
    

    #load the data
    
    train_split= load_split("train")
    valid_split= load_split("valid")
    test_split=train_split[-test_split_size:]
    train_split=train_split
    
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr,betas=(beta_1, beta_2), weight_decay=weight_decay)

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
    
        
    os.makedirs(run_dir, exist_ok=True)
    history = {"test_loss":[], "valid_loss":[], "test_acc":[], "valid_acc":[], "eval_steps":[], "test_amino_acc":[], "valid_amino_acc":[]}

    N_param = count_parameters(model)
    
    print(f"--Launching training with a {N_param} parameters model--")
    #loop on databatches
    
    #amino acid acc eval:
    synonyms=[(0, 5), (1, 32), (2, 85), (3, 49), (4, 71), (6, 64), (7, 10), (8, 31), (9, 121), (11, 81), (12, 66), (13, 18), (14, 87), (15, 115), (16, 37), (17, 88), (19, 69), (20, 41), (21, 92), (22, 65), (23, 95), (24, 94), (25, 46), (26, 72), (27, 112), (28, 58), (29, 106), (30, 56), (33, 101), (34, 104), (35, 76), (36, 82), (38, 42), (39, 80), (40, 59), (43, 86), (44, 119), (45, 48), (47, 120), (50, 99), (51, 100), (52, 61), (53, 109), (54, 96), (55, 110), (57, 74), (60, 111), (62, 105), (63, 98), (67, 79), (68, 89), (70, 97), (73, 77), (75, 116), (78, 102), (83, 84), (90, 113), (91, 107), (93, 108), (103, 118), (114, 117)]
    
    amino_acid_of=torch.zeros((len(codon_vocab),))
    for amino,(i,j) in enumerate(synonyms):
        amino_acid_of[i]= amino
        amino_acid_of[j]= amino
    
    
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
        

        if iter%N_eval==0 or iter == N_optim_steps-1:
            print(f"----Eval at steps {iter}")
            with torch.no_grad():
                #eval the model.
                
                ########on test split
                #forward pass on test split (maybe per batches ?)
                
                x=test_split_codons[:,:-1] #(N,V)
                targets_test=test_split_codons[:,1:] #(N,)
                logits_test = model(x)
                
                #compute accuracy
                
                logits_test_flat=logits_test[:,1:,:].reshape(test_split_size*(T-2),cfg.vocab_size)
                targets_test_flat = targets_test[:,1:].reshape(test_split_size*(T-2))
                
                predicted_test = logits_test_flat.argmax(dim=-1)

                accuracy_test = (predicted_test == targets_test_flat).float().mean().item()
                acc_amino_test= amino_acid_accuracy(logits_test_flat, targets_test_flat, amino_acid_of)

                loss_test = cross_entropy(logits_test_flat, targets_test_flat).item()
                
                print(f"Test Loss: {loss_test}")
                print(f"Test accuracy: {accuracy_test}")
                print(f"Test amino accuracy: {acc_amino_test}")


                #record accuracy and loss:
                
                history["test_loss"].append(loss_test)
                history["test_acc"].append(accuracy_test)
                history["test_amino_acc"].append(acc_amino_test)
                
                ####### on valid split
                
                N_val_steps = len(valid_split_codons)//batch_size_val
                loss_valid=0
                accuracy_valid=0
                acc_amino=0
                for eval_iter in range(N_val_steps):
                    
                    batch_x, batch_y = valid_split_codons[eval_iter*batch_size_val:(eval_iter+1)*batch_size_val,:-1], valid_split_codons[eval_iter*batch_size_val:(eval_iter+1)*batch_size_val,1:]
                    #forward pass on test split (maybe per batches ?)
            
                    logits_valid = model(batch_x)
                    
                    #compute accuracy
                    
                    logits_valid_flat=logits_valid[:,1:,:].reshape(batch_size_val*(T-2),cfg.vocab_size)
                    targets_valid_flat = batch_y[:,1:].reshape(batch_size_val*(T-2))
                    
                    predicted_valid = logits_valid_flat.argmax(dim=-1)
        
                    accuracy_valid+=(predicted_valid == targets_valid_flat).float().mean().item()*(len(batch_x)/len(valid_split_codons))
        
                    loss_valid+= cross_entropy(logits_valid_flat, targets_valid_flat).item()*(len(batch_x)/len(valid_split_codons))
                    acc_amino+= amino_acid_accuracy(logits_valid_flat, targets_valid_flat, amino_acid_of)*(len(batch_x)/len(valid_split_codons))

                
                #normalize accuracy/valid
                # loss_valid/=N_val_steps
                # accuracy_valid/=N_val_steps
                
                #record accuracy and loss:
                
                history["valid_loss"].append(loss_valid)
                history["valid_acc"].append(accuracy_valid)
                history["eval_steps"].append(iter)
                history["valid_amino_acc"].append(acc_amino)
                
                print(f"Valid Loss: {loss_valid}")
                print(f"Valid accuracy: {accuracy_valid}")
                print(f"Valid amino accuracy: {acc_amino}")
                
                #plot everything:
                
                plot_eval(history, run_dir)
                    
            #save eval:
            with open(os.path.join(run_dir, "evals.json"), "w") as f:
                json.dump(history, f)
                
            #save checkpoint:
            
            folder = os.path.join(run_dir,f"_N_{iter}")
            save_checkpoint(model, folder,iter, codon_vocab)      
            
        

        
        
        