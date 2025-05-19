import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.utils.weight_norm import weight_norm
from module.Transformer import CrossTransformerLayer, TransformerLayer
from module.ProteinEncoder import *
from module.TPM import *
from module.DrugEncoder import GNN_graphpred, Smile_MLP

class ESI_Pred(nn.Module):
    def __init__(self, **config):
        super(ESI_Pred, self).__init__()
        
        self.use_tpm = config["DRUG"]["USE_TAP"]
        
        drug_in_dim = config["DRUG"]["NODE_IN_EMBEDDING"]

        protein_in_dim = config["PROTEIN"]["IN_DIM"]
        protein_hidden_dim = config["PROTEIN"]["HIDDEN_DIM"]
        protein_target_dim = config["PROTEIN"]["TARGET_DIM"]
        
        mlp_in_dim = config["DECODER"]["IN_DIM"]
        mlp_hidden_dim = config["DECODER"]["HIDDEN_DIM"]
        mlp_out_dim = config["DECODER"]["OUT_DIM"]
        out_binary = config["DECODER"]["BINARY"]
        
        self.ptm_layer = config["DRUG"]["TAP_LAYER"]
        
        # Align with mole-bert
        self.drug_extractor = GNN_graphpred(num_layer=5, emb_dim=drug_in_dim, drop_ratio=0.1, gnn_type='gin')

        self.ptm_list = nn.ModuleList()
        
        if self.use_tpm:
            for _ in range(self.ptm_layer):
                self.ptm_list.append(TPM(dim_model=300, n_head=4, drop_rate=0.1))
                self.protein_extractor = ESM_MLP(protein_in_dim, protein_hidden_dim, protein_target_dim)
                
        self.mlp_classifier = MLPDecoder(mlp_in_dim, mlp_hidden_dim, mlp_out_dim, binary=out_binary)
        

    def forward(self, bg_d, v_p, v_p_mask):
        v_d, v_d_mask = self.drug_extractor(bg_d)

        if self.use_tpm:
            v_p = self.protein_extractor(v_p)
            for layer in self.ptm_list:
                v_d = layer(v_d, v_p, v_d_mask, v_p_mask)

        v_d = torch.mean(v_d, dim=1)

        score = self.mlp_classifier(v_d)

        return v_d, v_p, score

class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, binary=1):
        super(MLPDecoder, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.fc3 = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )
        self.fc4 = nn.Linear(out_dim, binary)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        return x

def binary_cross_entropy(pred_output, labels):
    loss_fct = torch.nn.BCELoss()
    m = nn.Sigmoid()
    n = torch.squeeze(m(pred_output), 1)
    loss = loss_fct(n, labels)
    return n, loss

def cross_entropy_logits(linear_output, label, weights=None):
    class_output = F.log_softmax(linear_output, dim=1)
    n = F.softmax(linear_output, dim=1)[:, 1]
    max_class = class_output.max(1)
    y_hat = max_class[1]  # get the index of the max log-probability
    if weights is None:
        loss = nn.NLLLoss()(class_output, label.type_as(y_hat).view(label.size(0)))
    else:
        losses = nn.NLLLoss(reduction="none")(class_output, label.type_as(y_hat).view(label.size(0)))
        loss = torch.sum(weights * losses) / torch.sum(weights)
    return n, loss


def entropy_logits(linear_output):
    p = F.softmax(linear_output, dim=1)
    loss_ent = -torch.sum(p * (torch.log(p + 1e-5)), dim=1)
    return loss_ent

class FeatureConcatenation(nn.Module):
    def __init__(self):
        super().__init__()
        self.avgpool = MaskedAveragePooling()

    def forward(self, v_d, v_p, v_d_mask, v_p_mask):
        # Apply average pooling
        tensor1_pooled = self.avgpool(v_d, v_d_mask)
        tensor2_pooled = self.avgpool(v_p, v_p_mask)  # Shape: [16, 128]

        # Concatenate the two tensors along the last dimension
        concatenated = torch.cat([tensor1_pooled, tensor2_pooled], dim=-1)

        return concatenated
    

    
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