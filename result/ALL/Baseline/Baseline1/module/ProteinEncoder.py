import torch.nn as nn
import torch
from .Transformer import TransformerLayer
import math
from torch.autograd import Variable
"""
ESM Feature For Protein 
"""
class ESM_MLP(nn.Module):
    def __init__(self, embedding_dim=320, hidden_dim=320, target_dim=128):
        super(ESM_MLP, self).__init__()
        self.output_layer = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, target_dim),
            nn.LayerNorm(target_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.output_layer(x)
        return x
    
# class ESM_MLP(nn.Module):
#     def __init__(self, embedding_dim=320, hidden_dim=320, target_dim=128):
#         super(ESM_MLP, self).__init__()
#         self.output_layer = nn.Linear(embedding_dim, target_dim)

#     def forward(self, x):
#         x = self.output_layer(x)
#         return x

"""
Protein CNN For Feature Extraction
"""
class ProteinCNN(nn.Module):
    def __init__(self, embedding_dim, num_filters, kernel_size, padding=True):
        super(ProteinCNN, self).__init__()
        if padding:
            self.embedding = nn.Embedding(26, embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(26, embedding_dim)
        in_ch = [embedding_dim] + num_filters
        self.in_ch = in_ch[-1]
        kernels = kernel_size
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=in_ch[0], out_channels=in_ch[1], kernel_size=kernels[0]),
            nn.BatchNorm1d(in_ch[1]),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=in_ch[1], out_channels=in_ch[2], kernel_size=kernels[1]),
            nn.BatchNorm1d(in_ch[2]),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=in_ch[2], out_channels=in_ch[3], kernel_size=kernels[2]),
            nn.BatchNorm1d(in_ch[3]),
            nn.ReLU()
        )

    def forward(self, v):
        v = self.embedding(v.long())
        v = v.transpose(2, 1)
        v = self.conv1(v)
        v = self.conv2(v)
        v = self.conv3(v)
        v = v.view(v.size(0), v.size(2), -1)
        return v




"""
Custom Protein Transformer For Feature Extraction
"""
class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_seq_len=1200, device='cuda'):
        super().__init__()
        self.d_model = d_model
        self.device = device
        pe = torch.zeros(max_seq_len, d_model)
        for pos in range(max_seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = math.sin(pos / (10000 ** (2 * i / d_model)))
                pe[pos, i + 1] = math.cos(pos / (10000 ** ((2 * i) / d_model)))
        pe = pe.unsqueeze(0).to(device)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x * math.sqrt(self.d_model)
        seq_len = x.size(1)
        pe = self.pe[:, :seq_len]
        x = x + Variable(pe, requires_grad=False)
        return x
            
class ProteinTransformer(nn.Module):
    def __init__(self, embedding_dim=128, num_head=2, padding=True):
        super(ProteinTransformer, self).__init__()
        if padding:
            self.embedding = nn.Embedding(26, embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(26, embedding_dim)

        self.pe = PositionalEncoder(d_model=embedding_dim)
        
        self.trans1 = TransformerLayer(dim_model=embedding_dim, n_head=num_head)
        self.trans2 = TransformerLayer(dim_model=embedding_dim, n_head=num_head)
        self.trans3 = TransformerLayer(dim_model=embedding_dim, n_head=num_head)

    def forward(self, x):
        x = x.long()
        padding_mask = x==0
        x = self.embedding(x)
        x = self.pe(x)
        x, _ = self.trans1(x, padding_mask)
        x, _ = self.trans2(x, padding_mask)
        x, _ = self.trans3(x, padding_mask)
        return x




    