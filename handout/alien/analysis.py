"""Parts 4 and 6: reading the trained models.

All functions take and return numpy arrays (use tensor.detach().cpu().numpy() to convert a tensor).
"""

import numpy as np


def find_synonyms(vectors: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of rows that are each other's most similar row, by cosine similarity after subtracting the mean row.

    vectors has shape (n, d), with one row per codon (for example rows of the embedding matrix). Returns the
    sorted list of pairs (i, j) with i < j such that j is the most similar row to i and i is the most similar row
    to j (a row is never compared with itself)."""
    centered = vectors - vectors.mean(axis=0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    normalized = centered / np.where(norms == 0, 1, norms)  

    similarity = normalized @ normalized.T              
    np.fill_diagonal(similarity, 0)                  
    nearest = np.argmax(similarity, axis=1)              

    return [(i, int(j)) for i, j in enumerate(nearest) if i < j and nearest[j] == i]


def fourier_energy(rows: np.ndarray) -> np.ndarray:
    """Share of the energy of each frequency k = 1 .. (p-1)/2, for rows of shape (p, d) given in their order
    x = 0 .. p-1 (p odd).

    Subtract the mean row, then compute F[k] = sum_x rows[x] exp(-2 i pi k x / p), a vector of d complex numbers.
    The energy of frequency k is |F[k]|^2 + |F[p-k]|^2, summed over the d dimensions (k and p - k describe the
    same circle). Returns the (p-1)/2 energies divided by their sum."""
    p,d=rows.shape
    rows =rows- rows.mean(axis=0, keepdims=True)
    F=np.zeros((p,d), dtype=complex)
    
    for k in range(1, p):
        F[k] = np.sum([row * np.exp(-2j * np.pi * k * x / p) for x, row in enumerate(rows)], axis=0)

    powers = (np.abs(F)**2).sum(axis=1)
    k=np.arange(1,(p-1)// 2 +1 )
    energy = powers[k]+powers[p-k]
    return energy/energy.sum()

def find_rule(sequences: np.ndarray, p: int) -> tuple[int, int, int]:
    """The coefficients (a, b, c), each in 0 .. p-1, of the rule x_t = (a x_{t-1} + b x_{t-2} + c) mod p that every
    sequence follows. sequences has shape (n, T) and holds integers mod p. You may assume that the rule exists and
    is unique."""
    
    #brute force for all a,b,c values
    x = sequences
    x_1, x_2, x_0 = x[:, 1:-1], x[:, :-2], x[:, 2:]   
    for a in range(p):
        for b in range(p):
            c = (x_0 - a * x_1 - b * x_2) % p         
            if np.all(c == c.flat[0]):                  
                return a, b, int(c.flat[0])