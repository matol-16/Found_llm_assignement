"""Part 1: reading the genome.

The corpus is a list of lines of letters, one sequence per line. The functions below find the codons and turn the
lines into tensors of token ids. Token id i is the i-th codon of the vocabulary, sorted in alphabetical order.
"""

import torch
from huggingface_hub import hf_hub_download

REPO = "dlouapre/alien-genome"


def load_split(split: str) -> list[str]:
    """The lines of `train.txt` or `valid.txt` (split = "train" or "valid"), downloaded from the Hugging Face Hub.
    Provided."""
    path = hf_hub_download(REPO, f"{split}.txt", repo_type="dataset")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def find_codon_length(lines: list[str]) -> int:
    """The length of the codons (in letters) in which the lines are written.

    You may assume that every line is a whole number of codons and starts with a codon, that codons all have the
    same length (at most 10 letters), that the codons in use are at most a tenth of all the strings of that length
    that the alphabet allows, and that the corpus holds at least a few thousand codons."""
    
    string_V= len(set("".join(lines))) #vocab size of the strings. Hence max 5**10 = 9 765 625 - 10 letter tokens. A 10th of that is ~900k tokens (seems a lot)
    
    
    seq_length=len(lines[0])
        
    poss_lengths = [i for i in range(2,11) if seq_length%i==0 ]
        
    valid_lengths=[]
    valid_lengths_size=[]
    best_l=1
    for l in poss_lengths: #loop over codon lengths
        # max_V=5**l
        # eff_V=max_V//10
        #find eff_V most freqeunt sequences in the training set
        
        cand_codons = {line[i:i+l] for line in lines for i in range(0, len(line), l)}
        #check number of codons:
        valid_lengths_size.append(len(cand_codons))

        if (len(cand_codons) <= string_V**l//10):
            valid_lengths.append(l)
            best_l=l
            break

    return best_l
    
    

def split_into_codons(line: str, codon_length: int) -> list[str]:
    """The codons of one line, in order."""
    return list([line[i:i+codon_length] for i in range(0, len(line), codon_length)])


def build_vocabulary(lines: list[str], codon_length: int) -> list[str]:
    """All the distinct codons that appear in the lines, sorted in alphabetical order."""
    codons=set()
    for line in lines:
        codons_l = split_into_codons(line, codon_length)
        for codon in codons_l:
            codons.add(codon)
    codons_list =list(codons)
    #sort in alphabetical order
    codons_list.sort()
    return codons_list


def encode(lines: list[str], vocabulary: list[str], codon_length: int) -> torch.Tensor:
    """A tensor of token ids of shape (number of lines, codons per line), dtype torch.long. All lines have the
    same length. The token id of a codon is its index in `vocabulary`."""
    line_length=len(lines[0])
    # assert line_length%codon_length==0 
    encoded_lines= torch.zeros((len(lines), int(line_length//codon_length)), dtype=torch.int64)
    
    vocab_set = {word : i for i, word in enumerate(vocabulary)}
    
    for i, line in enumerate(lines):
        encoded_lines[i]= torch.tensor([vocab_set[word] for word in split_into_codons(line,codon_length)])

    return encoded_lines