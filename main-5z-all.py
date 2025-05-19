from models import ESI_Pred
from time import time
from utils import set_seed, graph_collate_func, mkdir
from configs import get_cfg_defaults
from dataloader import ACDataset
from torch.utils.data import DataLoader
from run.trainer import Trainer
from run.trainer_DDP import Trainer_DDP
from run.trainer_reg import Trainer_Reg
from run.trainer_reg_DDP import Trainer_Reg_DDP
import torch
import argparse
import warnings, os, re
import pandas as pd
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from sklearn.model_selection import StratifiedKFold
from run.tester import Tester
from run.tester_reg import Tester_Reg

def add_folds_to_dataframe(df, n_folds=5, task='binary', random_state=42):
    """
    在 DataFrame 中添加交叉验证的折标记列
    :param df: DataFrame，包含需要划分的数据
    :param n_folds: 折数
    :param task: 任务类型，'binary' 或其他
    :param random_state: 随机种子
    :return: 添加了折标记列的 DataFrame
    """
    if 'Score' not in df.columns:
        raise ValueError("The DataFrame must contain a 'Score' column.")

    if task == 'binary':
        df['binary_label'] = (df['Score'] > df['Score'].median()).astype(int)
    else:
        median_value = df['Score'].median()
        df['binary_label'] = (df['Score'] > median_value).astype(int)

    fold_columns = [f'fold-{i}' for i in range(n_folds)]
    for col in fold_columns:
        df[col] = 'none'

    for dataset_name in df['Dataset'].unique():
        subset = df[df['Dataset'] == dataset_name]
        labels = subset['binary_label'].values

        ss = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        for fold_idx, (train_idx, val_idx) in enumerate(ss.split(subset, labels)):
            df.loc[subset.iloc[train_idx].index, f'fold-{fold_idx}'] = 'train'
            df.loc[subset.iloc[val_idx].index, f'fold-{fold_idx}'] = 'val'

    return df


def load_pre_trained_weights(model, fine_tune_from='pretrained_gcn'):
    try:
        checkpoints_folder = os.path.join('./ckpt', fine_tune_from, 'checkpoints')
        state_dict = torch.load(os.path.join(checkpoints_folder, 'model.pth'), map_location='cpu')
        # model.load_state_dict(state_dict)
        model.load_my_state_dict(state_dict)
        print("Loaded pre-trained model with success.")
    except FileNotFoundError:
        print("Pre-trained weights not found. Training from scratch.")
    return model

if torch.cuda.device_count() > 1:
    torch.distributed.init_process_group(backend="nccl")
    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    is_main_process = (local_rank == 0)
else:
    device = torch.device("cuda:0" if torch.cuda.is_available() else 'cpu')
    is_main_process = True
    
parser = argparse.ArgumentParser(description="ACNet for AC prediction")
parser.add_argument('--model', required=True, help="path to model config file", type=str)
parser.add_argument('--data', required=True, help="path to data config file", type=str)
parser.add_argument('--dataset', required=True, help="dataset name: [DATASET] or [ALL]", type=str)
parser.add_argument('--task', required=True, help="task type: regression, binary", choices=['regression', 'binary'], type=str)
parser.add_argument('--specific_dataset', help="specify a single dataset to run", type=str, default=None)

args = parser.parse_args()

def create_experiment_directory(result, dataset):
    # DDP initialized; is main process?
    if dist.is_initialized():
        rank = dist.get_rank()
        is_main_process = (rank == 0)
    else:
        # DDP not initialized
        is_main_process = True

    base_path = os.path.join(result, dataset)
    new_exp_path = ""
    if not os.path.exists(base_path):
        try:
            os.makedirs(base_path)
        except FileExistsError:
            pass
            
    if dist.is_initialized():
        dist.barrier()

    exp_folders = [d for d in os.listdir(base_path) if d.startswith('exp') and os.path.isdir(os.path.join(base_path, d))]
    exp_numbers = [int(re.search(r'exp(\d+)', folder).group(1)) for folder in exp_folders if re.search(r'exp(\d+)', folder)]
    max_exp_number = max(exp_numbers) if exp_numbers else -1
    new_exp_number = max_exp_number + 1
    new_exp_folder = f'exp{new_exp_number}'
    new_exp_path = os.path.join(base_path, new_exp_folder)

    if is_main_process:
        if not os.path.exists(new_exp_path):
            os.makedirs(new_exp_path)
        os.system(f'cp -r ./module {new_exp_path}/')
        os.system(f'cp ./models.py {new_exp_path}/')

    if dist.is_initialized():
        dist.barrier()
    return new_exp_path

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def main():
    torch.cuda.empty_cache()
    warnings.filterwarnings("ignore", message="invalid value encountered in divide")
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.model)
    cfg.merge_from_file(args.data)
    
    set_seed(cfg.SOLVER.SEED)
    
    print(f"Model Config: {args.model}")
    print(f"Data Config: {args.data}")
    print(f"Hyperparameters: {dict(cfg)}")
    print(f"Running on: {device}", end="\n\n")

    df = pd.read_csv('./data/MoleculeACE_saprot.csv') 
    if args.specific_dataset:
        df = df[df['Dataset'] == args.specific_dataset]
    elif args.dataset != 'ALL':
        df = df[df['Dataset'] == args.dataset]

    # split data into train and test
    df_train = df[df['split'] == 'train'].reset_index(drop=True)
    df_test = df[df['split'] == 'test'].reset_index(drop=True)
    test_dataset = ACDataset(df_test.index.values, df_test, args.task)

    # 5-fold cross-validation
    n_folds = 5
    
    df_with_folds = add_folds_to_dataframe(df_train, n_folds=n_folds, task=args.task, random_state=cfg.SOLVER.SEED)

    
    best_model_weights = None
    all_results = []

    output_dir = create_experiment_directory(cfg.RESULT.OUTPUT_DIR, args.dataset)
    print(f"Output directory: {output_dir}")
    # Save Training Config
    if is_main_process:
        os.system(f'cp -r {args.data} {output_dir}/')
        os.system(f'cp -r {args.model} {output_dir}/')   

    for fold_idx in range(n_folds):
        if is_main_process:
            print(f"Processing Fold {fold_idx + 1}/{n_folds}...")

        df_train = df_with_folds[df_with_folds[f'fold-{fold_idx}'] == 'train'].reset_index(drop=True)
        df_val = df_with_folds[df_with_folds[f'fold-{fold_idx}'] == 'val'].reset_index(drop=True)

        train_dataset = ACDataset(df_train.index.values, df_train, args.task)
        val_dataset = ACDataset(df_val.index.values, df_val, args.task)
        test_dataset = ACDataset(df_test.index.values, df_test, args.task)

        if torch.cuda.device_count() > 1:
            params = {'batch_size': cfg.SOLVER.BATCH_SIZE, 'shuffle': False, 'num_workers': cfg.SOLVER.NUM_WORKERS,
                    'drop_last': True, 'collate_fn': graph_collate_func}
        
            training_generator = DataLoader(train_dataset, sampler=DistributedSampler(train_dataset), **params)
            params['drop_last'] = False
            
            val_generator = DataLoader(val_dataset, sampler=DistributedSampler(val_dataset), **params)
            test_generator = DataLoader(test_dataset, sampler=DistributedSampler(test_dataset), **params)
            
        else:
            params = {'batch_size': cfg.SOLVER.BATCH_SIZE, 'shuffle': True, 'num_workers': cfg.SOLVER.NUM_WORKERS,
                'drop_last': True, 'collate_fn': graph_collate_func}

            training_generator = DataLoader(train_dataset, **params)
            params['shuffle'] = False
            params['drop_last'] = False
        
            val_generator = DataLoader(val_dataset, **params)
            test_generator = DataLoader(test_dataset, **params)

        model = ESI_Pred(**cfg)

        # Mole-BERT Pretrain Model
        model.drug_extractor.from_pretrained('./Mole-BERT.pth')

        model.to(device)
        
        if torch.cuda.device_count() > 1:
            if is_main_process:
                print("Let's use", torch.cuda.device_count(), "GPUs!")
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(model,
                                                            device_ids=[local_rank],
                                                            output_device=local_rank,
                                                            find_unused_parameters=False)

        opt = torch.optim.Adam(model.parameters(), lr=cfg.SOLVER.LR)

        torch.backends.cudnn.benchmark = True

        #Initialize Trainer
        if torch.cuda.device_count() > 1:
            if args.task == 'binary':
                trainer = Trainer_DDP(model, opt, device, training_generator, val_generator, test_generator, val_sampler=DistributedSampler(val_dataset), test_sampler=DistributedSampler(test_dataset), output=output_dir, **cfg)
            else:
                trainer = Trainer_Reg_DDP(model, opt, device, training_generator, val_generator, test_generator, val_sampler=DistributedSampler(val_dataset), test_sampler=DistributedSampler(test_dataset), output=output_dir, **cfg)
        else:
            if args.task == 'binary':
                trainer = Trainer(model, opt, device, training_generator, val_generator, test_generator, output=output_dir, **cfg)
            else:
                trainer = Trainer_Reg(model, opt, device, training_generator, val_generator, test_generator, output=output_dir, **cfg)

        result = trainer.train()
        print()
        
        all_results.append(result)
            
    avg_results = {key: sum([r[key] for r in all_results]) / len(all_results) for key in all_results[0].keys()}
    all_results.append(avg_results)
    result_df = pd.DataFrame(all_results)
    result_df.to_csv(os.path.join(output_dir, 'average_results.csv'), index=False)
        
    if best_model_weights is not None:
        torch.save(best_model_weights, os.path.join(output_dir, 'best_model.pth'))
    print(f"Directory for saving result: {output_dir}")

    return result


if __name__ == '__main__':
    s = time()
    result = main()
    e = time()
    print(f"Total running time: {round(e - s, 2)}s")
