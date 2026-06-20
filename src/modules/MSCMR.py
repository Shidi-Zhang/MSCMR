import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINConv

from .homo_relation_graph import homo_relation_graph
# 使用带有上下文感知的新 Structure Learner
from .structure_learner_context import StructureLearner

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausaltyReview(nn.Module):
    """
    升级版因果审核模块: Dynamic Causal Review Module
    结合了 Causal Attention (因果注意力聚合) 和 Causal Gating (动态因果门控)
    取代了 Baseline 粗暴的 max-pooling 和硬阈值 (Hard Threshold) 加减分机制。
    """

    def __init__(self, casual_graph, num_diag, num_proc, num_med, hidden_dim=16):
        super(CausaltyReview, self).__init__()

        self.num_med = num_med
        self.c1 = casual_graph  # 保持与原有名称兼容，或改名为 causal_graph

        # =========================================================
        # 1. 诊断因果注意力网络 (Diag Causal Attention Net)
        # 将单一的因果标量映射到隐空间，计算其对当前药物的注意力权重
        # =========================================================
        self.diag_attn_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # =========================================================
        # 2. 手术因果注意力网络 (Proc Causal Attention Net)
        # =========================================================
        self.proc_attn_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # =========================================================
        # 3. 动态因果门控网络 (Causal Gating MLP)
        # 输入维度为 2: [聚合后的诊断因果值, 聚合后的手术因果值]
        # 输出维度为 1: 经过 Tanh 激活的连续修正系数 Delta (范围 [-1, 1])
        # =========================================================
        self.gating_net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()  # 关键：将修正信号平滑限制在 [-1, 1] 之间，负数代表惩罚，正数代表奖励
        )

        # =========================================================
        # 4. 可学习的缩放因子 (Learnable Causal Lambda)
        # 决定因果干预在最终概率中占据的比重，代替原有的固定 0.01 权重
        # =========================================================
        self.causal_lambda = nn.Parameter(torch.tensor(0.02))

    def forward(self, pre_prob, diags, procs):
        """
        :param pre_prob: 神经网络预测的初始概率, shape [1, num_med]
        :param diags: 当前 visit 的诊断索引列表 (list)
        :param procs: 当前 visit 的手术索引列表 (list)
        """
        reviewed_prob = pre_prob.clone()
        device = pre_prob.device

        # 如果当前患者既没有诊断也没有手术（极端边界情况），直接返回原概率
        if len(diags) == 0 and len(procs) == 0:
            return reviewed_prob

        # 遍历所有候选药物进行动态审查
        for m in range(self.num_med):

            # --- 步骤 A: 提取当前药物 m 与所有并发症的因果效应 ---
            # 这部分保留了 baseline 的知识库查询方式
            cdm_list = [self.c1.get_effect(d, m, "Diag", "Med") for d in diags]
            cpm_list = [self.c1.get_effect(p, m, "Proc", "Med") for p in procs]

            # --- 步骤 B: 使用 Attention 聚合诊断的综合因果效应 ---
            if len(cdm_list) > 0:
                # 转换为 tensor: shape [num_diags, 1]
                cdm_tensor = torch.tensor(cdm_list, dtype=torch.float32, device=device).unsqueeze(1)

                # 计算注意力权重: alpha = Softmax(MLP(cdm))
                attn_weights_d = F.softmax(self.diag_attn_net(cdm_tensor), dim=0)

                # 加权求和得到综合诊断因果效应: C_diag
                agg_cdm = torch.sum(attn_weights_d * cdm_tensor)
            else:
                agg_cdm = torch.tensor(0.0, device=device)

            # --- 步骤 C: 使用 Attention 聚合手术的综合因果效应 ---
            if len(cpm_list) > 0:
                cpm_tensor = torch.tensor(cpm_list, dtype=torch.float32, device=device).unsqueeze(1)
                attn_weights_p = F.softmax(self.proc_attn_net(cpm_tensor), dim=0)
                agg_cpm = torch.sum(attn_weights_p * cpm_tensor)
            else:
                agg_cpm = torch.tensor(0.0, device=device)

            # --- 步骤 D: 动态门控与概率修正 ---
            # 拼接因果特征: shape [2]
            causal_features = torch.stack([agg_cdm, agg_cpm])

            # 计算因果扰动系数 Delta_m (范围在 -1 到 1 之间)
            delta_m = self.gating_net(causal_features)

            # 软性干预机制: 原概率 + 自适应惩罚/奖励
            # delta_m < 0 时自动扣分，delta_m > 0 时自动加分
            reviewed_prob[0, m] = reviewed_prob[0, m] + self.causal_lambda * delta_m

        return reviewed_prob


class GIN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(GIN, self).__init__()
        # 定义一个两层的MLP（多层感知机）作为GIN中的聚合函数
        nn = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )
        # 使用GINConv来定义GIN层
        self.conv = GINConv(nn)

    def forward(self, x, edge_index, weights):
        # 应用GIN层
        x = self.conv(x, edge_index)

        # 确保weights的形状与x匹配
        weights = weights.unsqueeze(dim=-1)

        # 使用weights对每个节点嵌入进行加权
        x = x * weights

        # 对所有节点嵌入进行加和
        x_sum = x.sum(dim=0)
        x_sum = x_sum.unsqueeze(dim=0).unsqueeze(dim=0)

        return x_sum


class MSCMR(torch.nn.Module):
    def __init__(
            self,
            causal_graph,
            mole_relevance,
            smiles_embed,
            tensor_ddi_adj,
            emb_dim,
            voc_size,
            dropout,
            device=torch.device('cuda:0'),
            pretrained_diag_emb=None,
            pretrained_proc_emb=None
    ):
        super(MSCMR, self).__init__()
        self.device = device
        self.emb_dim = emb_dim
        self.smiles_embed = smiles_embed
        self.molt = torch.nn.Sequential(
            torch.nn.ReLU(),
            torch.nn.Linear(self.smiles_embed.shape[1], self.emb_dim)
        )
        # Embedding of all entities
        self.embeddings = torch.nn.ModuleList([
            torch.nn.Embedding(voc_size[0], emb_dim),
            torch.nn.Embedding(voc_size[1], emb_dim),
            torch.nn.Embedding(voc_size[2], emb_dim),  # 这里不用embedding【2】
            torch.nn.Embedding(voc_size[3], emb_dim)
        ])

        # [创新点实现] 如果提供了 LLM 预训练向量，则加载并(可选)冻结
        # 这样 Structure Learner 就真正变成了 "LLM-Guided" —— 利用 LLM 的语义空间来计算图结构

        self.diag_proj = None
        self.proc_proj = None

        if pretrained_diag_emb is not None:
            pretrained_diag_emb = torch.tensor(pretrained_diag_emb)
            # 如果维度不匹配 (例如 BioBERT 768 vs Model 64)，使用投影层
            if pretrained_diag_emb.shape[1] != emb_dim:
                self.diag_proj = nn.Linear(pretrained_diag_emb.shape[1], emb_dim)
                # 使用 Embedding 存储原始高维向量，或者直接用投影后的 (为了内存考虑，我们这里选择存储原始的并投影)
                # 但是 pytorch Embedding 只能存固定维度的，所以我们替换掉原来的 Embedding 层
                self.embeddings[0] = nn.Embedding.from_pretrained(pretrained_diag_emb, freeze=True)
            else:
                self.embeddings[0].weight.data.copy_(pretrained_diag_emb)
                self.embeddings[0].weight.requires_grad = False

        if pretrained_proc_emb is not None:
            pretrained_proc_emb = torch.tensor(pretrained_proc_emb)
            if pretrained_proc_emb.shape[1] != emb_dim:
                self.proc_proj = nn.Linear(pretrained_proc_emb.shape[1], emb_dim)
                self.embeddings[1] = nn.Embedding.from_pretrained(pretrained_proc_emb, freeze=True)
            else:
                self.embeddings[1].weight.data.copy_(pretrained_proc_emb)
                self.embeddings[1].weight.requires_grad = False

        if dropout > 0 and dropout < 1:
            self.rnn_dropout = torch.nn.Dropout(p=dropout)
        else:
            self.rnn_dropout = torch.nn.Sequential()

        self.causal_graph = causal_graph

        # self.mole_relevance = mole_relevance

        # [创新点修改] 将静态的 mole_relevance 替换为 LLMStructureLearner
        # 原来的 mole_relevance 是 numpy 数组列表，我们取出来作为先验 (prior)
        # 注册为 buffer，不参与梯度更新，但作为 StructureLearner 的输入
        self.register_buffer('prior_diag_med', torch.tensor(mole_relevance[0], dtype=torch.float32))
        self.register_buffer('prior_proc_med', torch.tensor(mole_relevance[1], dtype=torch.float32))

        # 实例化结构学习器
        # 假设 dim_entity = emb_dim (因为我们暂时用 embedding layer 的输出)
        # dim_mole = 64 (MolT5 projection 后的维度)
        self.structure_learner_diag = StructureLearner(
            dim_entity=emb_dim,
            dim_mole=emb_dim,  # 注意：这里我们传入的是 emb_mole_feat (已经投影到 emb_dim)
            hidden_dim=emb_dim // 2
        )
        self.structure_learner_proc = StructureLearner(
            dim_entity=emb_dim,
            dim_mole=emb_dim,
            hidden_dim=emb_dim // 2
        )

        # 这里只是分子与药物的相关性
        self.mole_med_relevance = torch.tensor(mole_relevance[2])
        self.mole_med_weights = nn.Parameter(torch.ones(mole_relevance[2].shape[1]))

        self.gin_model = GIN(emb_dim, emb_dim)

        self.homo_graph = nn.ModuleList([
            homo_relation_graph(emb_dim, device),
            homo_relation_graph(emb_dim, device),
            homo_relation_graph(emb_dim, device)
        ])



        # Isomeric and isomeric addition parameters
        self.rho = nn.Parameter(torch.ones(3, 2))



        # Convert patient information to drug score
        self.query = torch.nn.Sequential(
            torch.nn.ReLU(),
            torch.nn.Linear(emb_dim * 3, voc_size[2])
        )

        self.review = CausaltyReview(self.causal_graph, voc_size[0], voc_size[1], voc_size[2])

        self.tensor_ddi_adj = tensor_ddi_adj
        self.nhead = 4
        self.num_layers = 6
        self.encoders = nn.ModuleList(
            [nn.TransformerEncoderLayer(emb_dim, self.nhead, self.num_layers, batch_first=True, dropout=0.2) for _ in
             range(3)]
        )

        self.init_weights()

    def init_weights(self):
        """Initialize weights."""
        initrange = 0.1
        for item in self.embeddings:
            item.weight.data.uniform_(-initrange, initrange)

    def create_graph_data(self, molecule_embeddings):
        num_molecules = molecule_embeddings.size(0)

        if num_molecules > 1:
            # Vectorized fully connected graph construction
            # indices: [0, 1, ..., N-1]
            indices = torch.arange(num_molecules, device=molecule_embeddings.device)

            # src: [0, 0, ..., 1, 1, ...]
            src = indices.repeat_interleave(num_molecules)
            # dst: [0, 1, ..., 0, 1, ...]
            dst = indices.repeat(num_molecules)

            # Remove self-loops (i != j)
            mask = src != dst
            src, dst = src[mask], dst[mask]

            # Safety check: ensure indices are within bounds
            if src.max() >= num_molecules or dst.max() >= num_molecules:
                # print(f"Error: Edge indices out of bounds! Max src: {src.max()}, Max dst: {dst.max()}, Num molecules: {num_molecules}")
                valid_mask = (src < num_molecules) & (dst < num_molecules)
                src, dst = src[valid_mask], dst[valid_mask]

            edge_index = torch.stack([src, dst], dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=molecule_embeddings.device)

        # 创建图数据对象
        data = Data(x=molecule_embeddings, edge_index=edge_index)

        return data

    def med_embedding(self, idx_list, emb_mole):
        emb_mole = emb_mole.squeeze(0)
        # 存储所有药物的嵌入表示
        all_drug_embeddings = []

        # 遍历所有药物的索引
        for idx in idx_list:
            # 获取药物与所有分子之间的相关性
            relevance = self.mole_med_relevance[idx, :].to(self.device)
            # 创建一个掩码，标识非零元素的位置
            mask = relevance != 0
            # 将零元素设置为负无穷大，以便在softmax中保持其值为零
            relevance_masked = relevance.masked_fill(~mask, -float('inf'))
            # 对掩码后的relevance使用softmax进行归一化
            relevance_normalized = F.softmax(relevance_masked, dim=0)

            # 找到每个药物与之相关的分子的位置
            relevant_molecule_indices = torch.nonzero(relevance_normalized, as_tuple=True)[0]

            if len(relevant_molecule_indices) == 0:
                # No relevant molecules found, append zero embedding
                all_drug_embeddings.append(torch.zeros((1, self.emb_dim), device=self.device))
                continue

            relevant_molecule_embeddings = emb_mole[relevant_molecule_indices]
            weights = self.mole_med_weights[relevant_molecule_indices]
            weights_normalized = F.softmax(weights, dim=0)

            # 使用GIN构建分子图网络并获取药物表示
            graph_data = self.create_graph_data(relevant_molecule_embeddings)

            # 使用GIN模型得到药物的嵌入表示
            try:
                drug_embedding = self.gin_model(graph_data.x, graph_data.edge_index, weights_normalized)
                all_drug_embeddings.append(drug_embedding)
            except Exception as e:
                # print(f"MedEmbedding Error: {e}")
                # Return zero embedding instead of crashing
                all_drug_embeddings.append(torch.zeros((1, self.emb_dim), device=self.device))

        # 将所有药物的嵌入表示按顺序堆叠在一起
        if not all_drug_embeddings:
            return torch.zeros((1, self.emb_dim), device=self.device)

        all_drug_embeddings = torch.cat(all_drug_embeddings, dim=1)
        return all_drug_embeddings

    def forward(self, patient_data, calc_cf=True):
        seq_diag, seq_proc, seq_med = [], [], []

        # Optimize: Compute molecule embeddings once per batch
        emb_mole_raw = self.smiles_embed.to(self.device)  # [284, molT5_dim]
        emb_mole_feat = self.molt(emb_mole_raw)  # [284, emb_dim=64]
        emb_mole_batch = emb_mole_feat.unsqueeze(0)  # [1, 284, 64]

        for adm_id, adm in enumerate(patient_data):
            # Use precomputed embeddings
            emb_mole = emb_mole_batch

            idx_diag = torch.LongTensor(adm[0]).to(self.device)
            idx_proc = torch.LongTensor(adm[1]).to(self.device)

            # [创新点修改] 动态计算 relevance
            # 1. 获取所有 Entity 的 Embedding (作为 Structure Learner 的输入)
            # 为了节省显存，我们只计算当前 batch 涉及到的实体的相关性，或者直接计算全量
            # 这里的 emb_mole 已经是 [1, Num_Moles, Emb_Dim]
            # 我们需要全量的 Diag/Proc Embedding 来生成全量的邻接矩阵行
            # 或者更高效地：只计算当前 adm 中出现的 Diag/Proc 对应的行

            # 方案 A: 只取对应的行 (高效)
            # relevance_diag_static = self.mole_relevance[0][adm[0], :] -> 旧代码

            # 新代码：
            # 获取当前 visit 中诊断的 embedding: [Num_Diags_In_Visit, Emb_Dim]
            if self.diag_proj:
                current_diag_emb = self.diag_proj(self.embeddings[0](idx_diag))
            else:
                current_diag_emb = self.embeddings[0](idx_diag)

            current_mole_emb = emb_mole.squeeze(0)  # [Num_Moles, Emb_Dim]

            # 获取对应的先验图部分
            current_prior_diag = self.prior_diag_med[idx_diag, :]  # [Num_Diags_In_Visit, Num_Moles]

            # 动态学习结构
            relevance_diag = self.structure_learner_diag(
                current_diag_emb,
                current_mole_emb,
                static_graph=current_prior_diag
            )

            # emb_diag1 = self.hetero_graph[0](current_diag_emb.unsqueeze(0), emb_mole, relevance_diag)
            # ====== ⭐ STEP 1: semantic injection（唯一语义入口） ======

            # relevance: [num_diag, num_mole]
            weight_diag = F.softmax(relevance_diag, dim=1)

            # Mole → Entity 语义传播
            semantic_diag = torch.matmul(weight_diag, emb_mole.squeeze(0))  # [num_diag, dim]
            semantic_diag = F.normalize(semantic_diag, dim=-1)

            # 残差融合（关键！）
            enhanced_diag_emb = current_diag_emb + semantic_diag

            # ✅ 直接用语义增强后的 embedding
            emb_diag1 = enhanced_diag_emb.unsqueeze(0)

            # 同理处理 Proc
            if self.proc_proj:
                current_proc_emb = self.proc_proj(self.embeddings[1](idx_proc))
            else:
                current_proc_emb = self.embeddings[1](idx_proc)

            current_prior_proc = self.prior_proc_med[idx_proc, :]

            relevance_proc = self.structure_learner_proc(
                current_proc_emb,
                current_mole_emb,
                static_graph=current_prior_proc
            )

            # emb_proc1 = self.hetero_graph[1](current_proc_emb.unsqueeze(0), emb_mole, relevance_proc)

            weight_proc = F.softmax(relevance_proc, dim=1)
            semantic_proc = torch.matmul(weight_proc, emb_mole.squeeze(0))
            semantic_proc = F.normalize(semantic_proc, dim=-1)

            enhanced_proc_emb = current_proc_emb + semantic_proc
            # ✅ 直接用语义增强后的 embedding
            emb_proc1 = enhanced_proc_emb.unsqueeze(0)

            graph_diag = self.causal_graph.get_graph(adm[3], "Diag")
            graph_proc = self.causal_graph.get_graph(adm[3], "Proc")
            emb_diag2 = self.homo_graph[0](graph_diag,emb_diag1 )
            emb_proc2 = self.homo_graph[1](graph_proc, emb_proc1)

            # 对上次药物包的学习
            if adm == patient_data[0]:
                emb_med2 = torch.zeros(1, 1, self.emb_dim).to(self.device)
            else:
                adm_last = patient_data[adm_id - 1]
                emb_med1 = self.rnn_dropout(self.med_embedding(adm_last[2], emb_mole))

                med_graph = self.causal_graph.get_graph(adm_last[3], "Med")
                emb_med2 = self.homo_graph[2](med_graph, emb_med1)

            seq_diag.append(torch.sum(emb_diag2, keepdim=True, dim=1))
            seq_proc.append(torch.sum(emb_proc2, keepdim=True, dim=1))
            seq_med.append(torch.sum(emb_med2, keepdim=True, dim=1))

        seq_diag = torch.cat(seq_diag, dim=1)
        seq_proc = torch.cat(seq_proc, dim=1)
        seq_med = torch.cat(seq_med, dim=1)
        output_diag = self.encoders[0](seq_diag)
        output_proc = self.encoders[1](seq_proc)
        output_med = self.encoders[2](seq_med)

        patient_representations = torch.cat([output_diag, output_proc, output_med], dim=-1).squeeze(
            dim=0
        )  # (seq, dim*4)
        queries = self.query(patient_representations)  # (seq, dim)

        query = queries[-1:]

        score = query

        # 用来review的
        score = self.review(score, patient_data[-1][0], patient_data[-1][1])

        neg_pred_prob = torch.sigmoid(score)
        neg_pred_prob = torch.matmul(neg_pred_prob.t(), neg_pred_prob)
        batch_neg = 0.0005 * neg_pred_prob.mul(self.tensor_ddi_adj).sum()

        return score, batch_neg
