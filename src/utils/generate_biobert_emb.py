import dill
import os
# 设置 Hugging Face 镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 清除代理
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    if key in os.environ:
        del os.environ[key]

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import sys
import builtins

# 兼容性设置
sys.modules['__builtin__'] = builtins

# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../..")) # src/utils/ -> src/ -> root
MIMIC_DIR = os.path.join(PROJECT_ROOT, 'CIDGMed-main/data/mimic3')
VOC_FILE = os.path.join(MIMIC_DIR, 'output/voc_final.pkl')
TEXT_CSV_FILE = os.path.join(MIMIC_DIR, 'output/records_final_diag_proc_med_text.csv')
OUTPUT_DIR = os.path.join(MIMIC_DIR, 'embeddings')

# 模型路径: src/utils/biobert
MODEL_PATH = os.path.join(CURRENT_DIR, "biobert")

def load_vocab(voc_file):
    print(f"Loading vocabulary from {voc_file}...")
    with open(voc_file, 'rb') as f:
        try:
            data = dill.load(f, encoding='latin1')
        except TypeError:
            f.seek(0)
            data = dill.load(f)
    return data['diag_voc'], data['pro_voc'], data['med_voc']

def build_description_map(csv_file):
    """
    从 CSV 文件中构建 code -> description 的映射字典
    """
    print(f"Reading descriptions from {csv_file}...")
    df = pd.read_csv(csv_file)
    
    diag_map = {}
    proc_map = {}
    med_map = {}
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Parsing CSV"):
        # 处理诊断
        if pd.notna(row['diagnoses']) and pd.notna(row['diagnoses_text']):
            codes = str(row['diagnoses']).split(';')
            texts = str(row['diagnoses_text']).split(';')
            if len(codes) == len(texts):
                for c, t in zip(codes, texts):
                    c = c.strip()
                    t = t.strip()
                    if c and t:
                        diag_map[c] = t
        
        # 处理手术
        if pd.notna(row['procedures']) and pd.notna(row['procedures_text']):
            codes = str(row['procedures']).split(';')
            texts = str(row['procedures_text']).split(';')
            if len(codes) == len(texts):
                for c, t in zip(codes, texts):
                    c = c.strip()
                    t = t.strip()
                    if c and t:
                        proc_map[c] = t

        # 处理药物
        if pd.notna(row['medications']) and pd.notna(row['medications_text']):
            codes = str(row['medications']).split(';')
            texts = str(row['medications_text']).split(';')
            if len(codes) == len(texts):
                for c, t in zip(codes, texts):
                    c = c.strip()
                    t = t.strip()
                    if c and t:
                        med_map[c] = t
                        
    print(f"Found {len(diag_map)} diagnosis descriptions, {len(proc_map)} procedure descriptions, and {len(med_map)} medication descriptions.")
    return diag_map, proc_map, med_map

def generate_embeddings(vocab, model_path, desc_map, entity_type="Diagnosis"):
    print(f"Loading model from {model_path} for {entity_type}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path)
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        print("尝试使用默认名称 emilyalsentzer/Bio_ClinicalBERT ...")
        model_name = "emilyalsentzer/Bio_ClinicalBERT"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

    model.eval()
    
    embeddings = []
    vocab_size = len(vocab.idx2word)
    print(f"Generating embeddings for {vocab_size} {entity_type} codes...")
    
    missing_count = 0
    
    with torch.no_grad():
        for idx in tqdm(range(vocab_size)):
            code = vocab.idx2word[idx]
            
            # 获取文本描述
            if code in desc_map:
                text = desc_map[code]
            else:
                # Fallback
                text = f"{entity_type} code {code}"
                missing_count += 1
                
            # Tokenize
            # BioBERT max length usually 512, but descriptions are short. 128 is safe.
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            
            # Forward
            outputs = model(**inputs)
            
            # 取 [CLS] token 的 embedding
            cls_emb = outputs.last_hidden_state[:, 0, :] # [1, 768]
            embeddings.append(cls_emb)
            
    if missing_count > 0:
        print(f"Warning: {missing_count} codes used fallback descriptions (not found in CSV).")
            
    return torch.cat(embeddings, dim=0)

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Using Model Path: {MODEL_PATH}")

    # 1. 构建描述映射
    diag_desc_map, proc_desc_map, med_desc_map = build_description_map(TEXT_CSV_FILE)
    
    # 2. 加载词表
    try:
        diag_voc, proc_voc, med_voc = load_vocab(VOC_FILE)
    except Exception as e:
        print(f"Error loading vocabulary: {e}")
        exit(1)

    # 3. 生成 Diagnosis Embeddings
    diag_emb = generate_embeddings(diag_voc, MODEL_PATH, diag_desc_map, entity_type="Diagnosis")
    save_path_diag = os.path.join(OUTPUT_DIR, 'biobert_diag_emb.pt')
    torch.save(diag_emb, save_path_diag)
    print(f"Saved diagnosis embeddings to {save_path_diag}")
    
    # 4. 生成 Procedure Embeddings
    proc_emb = generate_embeddings(proc_voc, MODEL_PATH, proc_desc_map, entity_type="Procedure")
    save_path_proc = os.path.join(OUTPUT_DIR, 'biobert_proc_emb.pt')
    torch.save(proc_emb, save_path_proc)
    print(f"Saved procedure embeddings to {save_path_proc}")
    
    # 5. 生成 Medication Embeddings (Optional usage)
    med_emb = generate_embeddings(med_voc, MODEL_PATH, med_desc_map, entity_type="Medication")
    save_path_med = os.path.join(OUTPUT_DIR, 'biobert_med_emb.pt')
    torch.save(med_emb, save_path_med)
    print(f"Saved medication embeddings to {save_path_med}")
    
    print("All done!")
