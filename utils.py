import os
import random
import numpy as np
import torch
import logging
from torch_geometric.data import Batch

CHARPROTSET = {
    "A": 1,
    "C": 2,
    "B": 3,
    "E": 4,
    "D": 5,
    "G": 6,
    "F": 7,
    "I": 8,
    "H": 9,
    "K": 10,
    "M": 11,
    "L": 12,
    "O": 13,
    "N": 14,
    "Q": 15,
    "P": 16,
    "S": 17,
    "R": 18,
    "U": 19,
    "T": 20,
    "W": 21,
    "V": 22,
    "Y": 23,
    "X": 24,
    "Z": 25,
}

CHARPROTLEN = 25


def set_seed(seed=1000):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def graph_collate_func(x):
    d, p, y = zip(*x)
    max_protein_lenth = max(i.size(0) for i in p)

    padded_protein_feat = []
    protein_masks = []

    for feat in p:
        num_protein_pad = max_protein_lenth - feat.size(0)
        mask = torch.ones(max_protein_lenth, dtype=torch.bool)

        if num_protein_pad > 0:
            feat = torch.nn.functional.pad(feat, (0, 0, 0, num_protein_pad), value=0)
            mask[:-num_protein_pad] = 0  # 标记填充的部分为True
        else:
            mask = ~mask

        feat = feat.unsqueeze(0)
        padded_protein_feat.append(feat)
        protein_masks.append(mask)
    d = Batch.from_data_list(d)
    padding_protein_mask = torch.stack(protein_masks)
    return d, torch.cat(padded_protein_feat, dim=0), torch.tensor(y), padding_protein_mask


def mkdir(path):
    path = path.strip()
    path = path.rstrip("\\")
    is_exists = os.path.exists(path)
    if not is_exists:
        os.makedirs(path)


def integer_label_protein(sequence):
    """
    Integer encoding for protein string sequence.
    Args:
        sequence (str): Protein string sequence.
        max_length: Maximum encoding length of input protein string.
    """
    encoding = np.zeros(len(sequence))
    for idx, letter in enumerate(sequence):
        try:
            letter = letter.upper()
            encoding[idx] = CHARPROTSET[letter]
        except KeyError:
            logging.warning(
                f"character {letter} does not exists in sequence category encoding, skip and treat as " f"padding."
            )
    return encoding
