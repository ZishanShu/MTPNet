import torch.nn as nn
import torch
import torch.nn.functional as F
from .Transformer import *
from timm.models.layers import trunc_normal_
import math

class MLP(nn.Module):
    def __init__(self, dim_model=128, dim_hidden=512, dim_out=128, drop_rate=0.1):
        super(MLP, self).__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_hidden),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(dim_hidden, dim_out),
            nn.Dropout(drop_rate)
        )
    def forward(self, x):
        x = self.ffn(x)
        return x

    
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        
class TPM(nn.Module):
    def __init__(self, dim_model=300, n_head=4, drop_rate=0.1):
        super(TPM, self).__init__()
        self.dim_model = dim_model
        self.ffn = MLP(dim_model=dim_model, dim_hidden=dim_model*2, dim_out=dim_model)
        self.s_attn = MultiHeadAttention(dim_model=dim_model, n_head=n_head, drop_rate=drop_rate)
        self.c_attn = MultiHeadAttention(dim_model=dim_model, n_head=n_head, drop_rate=drop_rate)

        self.norm1 = nn.LayerNorm(dim_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim_model, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(dim_model, elementwise_affine=False, eps=1e-6)

        self.norm_p = nn.LayerNorm(dim_model)

        self.w_p = nn.Linear(dim_model, dim_model, bias=False)

        self.adaLN_modulation = nn.Sequential(
            nn.ReLU(),
            nn.Linear(dim_model, 6 * dim_model)
        )

        self.pool = MaskedAveragePooling(keepdim=False)
        
        self.apply(self._init_weights)


    def forward(self, x_d, x_p, d_mask, p_mask):

        x_p = self.w_p(x_p)
        g_p = self.pool(x_p, p_mask)

        shift_msa, scale_msa, shift_ca, scale_ca, shift_mlp, scale_mlp = self.adaLN_modulation(g_p).chunk(6, dim=1)

        x = x_d

        x_sa = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + self.s_attn(x_sa, x_sa, x_sa, d_mask)

        x_ca = modulate(self.norm2(x), shift_ca, scale_ca)
        x_p = self.norm_p(x_p)
        
        x = x + self.c_attn(x_ca, x_p, x_p, p_mask)
          
        x = x + self.ffn(modulate(self.norm3(x), shift_mlp, scale_mlp))
        
        return x

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)


class MaskedAveragePooling(nn.Module):
    def __init__(self, keepdim=False):
        super(MaskedAveragePooling, self).__init__()
        self.keepdim = keepdim

    def forward(self, x, mask):
        """
        x: 输入序列，形状为 [batch, seq, dim]
        mask: padding mask，形状为 [batch, seq]，其中 True 代表 padding token
        """
        mask_expanded = mask.unsqueeze(-1)
        x_masked = x.masked_fill(mask_expanded, 0)
        seq_lengths = mask.size(1) - mask.float().sum(dim=1, keepdim=True)
        seq_lengths = torch.clamp(seq_lengths, min=1)
        avg_pool = x_masked.sum(dim=1) / seq_lengths

        if self.keepdim:
            avg_pool = avg_pool.unsqueeze(1)

        return avg_pool




    