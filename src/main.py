import argparse
import dill
import numpy as np
import torch
import os
from transformers import T5Tokenizer, T5EncoderModel
# 引用 Structure Learning 版本
from modules.MSCMR import MSCMR
from modules.causal_construction import CausaltyGraph4Visit
from training import Test, Train
from util import buildPrjSmiles


def set_seed():
    torch.manual_seed(1203)
    np.random.seed(2048)


def parse_args():
    parser = argparse.ArgumentParser()
    # mode
    parser.add_argument("--debug", default=False,
                        help="debug mode, the number of samples, "
                             "the number of generations run are very small, "
                             "designed to run on cpu, the development of the use of")
    parser.add_argument("--Test", default=False, help="test mode")

    # environment
    parser.add_argument('--dataset', default='mimic3', help='mimic3/mimic4')
    parser.add_argument('--resume_path', default="../saved/mimic3/trained_model_0.5546", type=str,
                        help='path of well trained model, only for evaluating the model, needs to be replaced manually')
    parser.add_argument('--device', type=int, default=0, help='gpu id to run on, negative for cpu')

    # parameters
    parser.add_argument('--dim', default=128, type=int, help='model dimension')
    parser.add_argument('--batch_size', default=1, type=int, help='batch size for gradient accumulation')
    parser.add_argument('--lr', default=5e-4, type=float, help='learning rate')
    parser.add_argument('--dp', default=0.7, type=float, help='dropout ratio')
    parser.add_argument("--regular", type=float, default=0.005, help="regularization parameter")
    parser.add_argument('--target_ddi', type=float, default=0.06, help='expected ddi for training')
    parser.add_argument('--coef', default=2.5, type=float, help='coefficient for DDI Loss Weight Annealing')
    parser.add_argument('--epochs', default=25, type=int, help='the epochs for training')

    args = parser.parse_args()
    if args.Test and args.resume_path is None:
        raise FileNotFoundError('Can\'t Load Model Weight From Empty Dir')

    return args

def get_molT5_embed(smiles_list, Molt5_model):
    if isinstance(smiles_list, dict):
        smiles_list = smiles_list["smiles"]

    tokenizer = T5Tokenizer.from_pretrained(Molt5_model)
    model = T5EncoderModel.from_pretrained(Molt5_model)

    N_smiles = len(smiles_list)

    if len(set(smiles_list)) == 1:
        sm = smiles_list[0]
        input_ids = tokenizer(sm, return_tensors="pt").input_ids
        outputs = model(input_ids=input_ids)
        last_hidden_states = outputs.last_hidden_state
        embed = torch.mean(last_hidden_states[0][:-1, :], axis=0).detach().cpu().numpy()
        final_values = np.concatenate([embed.reshape(1, -1)] * N_smiles, axis=0)

    else:
        final_values = []
        for sm in smiles_list:
            input_ids = tokenizer(sm, return_tensors="pt").input_ids
            outputs = model(input_ids=input_ids)
            last_hidden_states = outputs.last_hidden_state
            embed = torch.mean(last_hidden_states[0][:-1, :], axis=0).detach().cpu().numpy()
            final_values.append(embed.reshape(1, -1))

        final_values = np.concatenate(final_values, axis=0)
        return torch.from_numpy(final_values).float()


if __name__ == '__main__':
    set_seed()
    args = parse_args()
    print(args)
    # device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() and args.device >= 0 else "cpu")
    # For compatibility with user's current environment
    device = torch.device("cpu")
    
    data_path = f'../data/{args.dataset}/output/records_final.pkl'
    voc_path = f'../data/{args.dataset}/output/voc_final.pkl'
    ddi_adj_path = f'../data/{args.dataset}/output/ddi_A_final.pkl'
    ddi_mask_path = f'../data/{args.dataset}/output/ddi_mask_H.pkl'
    molecule_path = f'../data/{args.dataset}/input/idx2drug.pkl'
    relevance_diag_med_path = f'../data/{args.dataset}/graphs/Diag_Med_relevance.pkl'
    relevance_proc_med_path = f'../data/{args.dataset}/graphs/Proc_Med_relevance.pkl'
    
    # 向量路径
    biobert_diag_path = f'../data/{args.dataset}/embeddings/biobert_diag_emb.pt'
    biobert_proc_path = f'../data/{args.dataset}/embeddings/biobert_proc_emb.pt'

    with open(ddi_adj_path, 'rb') as Fin:
        ddi_adj = torch.from_numpy(dill.load(Fin)).to(device)
    with open(ddi_mask_path, 'rb') as Fin:
        ddi_mask_H = torch.from_numpy(dill.load(Fin)).to(device)
    with open(data_path, 'rb') as Fin:
        data = dill.load(Fin)
        adm_id = 0
        for patient in data:
            for adm in patient:
                adm.append(adm_id)
                adm_id += 1
        if args.debug:
            data = data[:5]
    with open(voc_path, 'rb') as Fin:
        voc = dill.load(Fin)
    with open(molecule_path, 'rb') as Fin:
        molecule = dill.load(Fin)
    with open(relevance_proc_med_path, 'rb') as Fin:
        relevance_proc_med = dill.load(Fin)
    with open(relevance_diag_med_path, 'rb') as Fin:
        relevance_diag_med = dill.load(Fin)

    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    voc_size = [
        len(diag_voc.idx2word),
        len(pro_voc.idx2word),
        len(med_voc.idx2word)
    ]

    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]

    binary_projection, average_projection, smiles_list = buildPrjSmiles(molecule, med_voc.idx2word)

    relevance_diag_mole = np.dot(relevance_diag_med.to_numpy(), binary_projection)
    relevance_proc_mole = np.dot(relevance_proc_med.to_numpy(), binary_projection)
    relevance_med_mole = average_projection
    mole_relevance = [relevance_diag_mole, relevance_proc_mole, relevance_med_mole, binary_projection]

    mole_forward = {'smiles': smiles_list}
    MolT5_model = "molt5-base-smiles2caption"
    smiles_embed = get_molT5_embed(mole_forward, MolT5_model)
    voc_size.append(relevance_med_mole.shape[1])
    causal_graph = CausaltyGraph4Visit(data, data_train, voc_size[0], voc_size[1], voc_size[2], args.dataset)

    # 加载预训练 BioBERT 向量
    pretrained_diag_emb = None
    pretrained_proc_emb = None
    
    if os.path.exists(biobert_diag_path):
        print(f"Loading pretrained diagnosis embeddings from {biobert_diag_path}...")
        pretrained_diag_emb = torch.load(biobert_diag_path, map_location=device)
    else:
        print("Warning: BioBERT diagnosis embeddings not found. Run generate_biobert_emb.py first.")
        
    if os.path.exists(biobert_proc_path):
        print(f"Loading pretrained procedure embeddings from {biobert_proc_path}...")
        pretrained_proc_emb = torch.load(biobert_proc_path, map_location=device)
    else:
        print("Warning: BioBERT procedure embeddings not found. Run generate_biobert_emb.py first.")

    model = MSCMR(
        causal_graph=causal_graph,
        mole_relevance=mole_relevance,
        smiles_embed=smiles_embed,
        tensor_ddi_adj=ddi_adj,
        dropout=args.dp,
        emb_dim=args.dim,
        voc_size=voc_size,
        device=device,
        # 传入 BioBERT 向量
        pretrained_diag_emb=pretrained_diag_emb,
        pretrained_proc_emb=pretrained_proc_emb
    ).to(device)

    print("1.Training Phase")
    if args.Test:
        print("Test mode, skip training phase")
        with open(args.resume_path, 'rb') as Fin:
            model.load_state_dict(torch.load(Fin, map_location=device))
    else:
        model = Train(model, device, data_train, data_eval, voc_size, args)


    print("2.Testing Phase")
    Test(model, device, data_test, voc_size)
