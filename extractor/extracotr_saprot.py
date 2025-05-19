from foldseek_util import get_struc_seq
from transformers import EsmTokenizer, EsmForMaskedLM
import os
import pandas as pd
import torch
from tqdm import tqdm

model_path = "./Cystine_GearNet/extractor/extractor_saprot/SaProt_650M_AF2"
tokenizer = EsmTokenizer.from_pretrained(model_path)
model = EsmForMaskedLM.from_pretrained(model_path)

if __name__ == '__main__':
    dataset = 'CYP3A4'
    
    path = f'./data/'
    dataset_dir = f'./data/'
    feat_dir = os.path.join(dataset_dir, 'saprot_feat')
    pdb_folder =  os.path.join(path, 'pdb')

    df = pd.read_csv(os.path.join(path, f'{dataset}.csv'))
    df = df.dropna(subset=['Dataset'])
    uid_set = df['Dataset'].drop_duplicates().reset_index(drop=True).to_list()

    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(feat_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    for index, pdb in tqdm(enumerate(uid_set)):
        pdb_path = os.path.join(pdb_folder, f'{pdb}.pdb')
        parsed_seqs = get_struc_seq("./Cystine_GearNet/extractor/extractor_saprot/bin/foldseek", pdb_path, ["A"], plddt_mask=False)["A"]
        _, _, seq = parsed_seqs
        
        seq = seq[:2046]
        tokens = tokenizer.tokenize(seq)
        inputs = tokenizer(seq, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        inputs["output_hidden_states"] = True
        with torch.no_grad():
            outputs = model(**inputs)
        feat = outputs["hidden_states"][-1]
        feat = feat.squeeze(dim=0)
        feat = feat[1:len(seq)//2 + 1, :]
        feat = feat.cpu().detach()
        torch.save(feat, os.path.join(feat_dir, f'{pdb}.pt'))

    df['SA_Protein_Path'] = df['Dataset'].apply(lambda x: f'{feat_dir}/{x}.pt')
    df.to_csv(os.path.join(path, f'{dataset}_saprot.csv'), index=False)
