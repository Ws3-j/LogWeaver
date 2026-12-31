"""Prototype graph message passing (LogWeaver graph stream).

论文公式 (4): p_r^(l+1) = σ(Σ_{u∈N(r)∪{r}} α̃_{ru} W^(l) p_u^(l))

修复:
  1. 所有节点加自环；
  2. 邻接矩阵对称化；
  3. adj_matrix 注册为 buffer，随 .to(device) 自动迁移；
  4. GAT 每层加残差，保住节点自身身份，抗坍缩。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeGAT(nn.Module):
    def __init__(self, n_prototypes=11, d_proto=64, n_heads=4, n_layers=2):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.d_proto = d_proto
        self.n_heads = n_heads

        # 节点: 0=SUCCESS, 1=FAILURE, 2=TIMEOUT, 3=EXCEPTION, 4=RETRY,
        #       5=RECOVERY, 6=THRESHOLD, 7=RESOURCE_OP, 8=STATE_CHANGE, 9=OTHER, 10=PAD
        self._build_adjacency()

        self.gat_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.gat_layers.append(
                nn.MultiheadAttention(d_proto, n_heads, batch_first=True)
            )

        self.read_attention = nn.MultiheadAttention(d_proto, n_heads, batch_first=True)

        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(d_proto) for _ in range(n_layers)
        ])

    def _build_adjacency(self):
        edges = [
            (1, 4), (1, 5),   # FAILURE -> RETRY, FAILURE -> RECOVERY
            (2, 1), (3, 1),   # TIMEOUT -> FAILURE, EXCEPTION -> FAILURE
            (6, 1),           # THRESHOLD -> FAILURE
            (4, 1),           # RETRY -> FAILURE (重试耗尽)
            (0, 7),           # SUCCESS -> RESOURCE_OP
            (0, 1), (1, 0),   # SUCCESS <-> FAILURE (对立)
            (1, 1), (2, 2),   # 自环
            (5, 1),           # RECOVERY -> FAILURE  恢复源于失败
            (5, 0),           # RECOVERY -> SUCCESS  恢复回到成功
            (2, 4),           # TIMEOUT  -> RETRY    超时触发重试
            (7, 6),           # RESOURCE_OP -> THRESHOLD 资源操作触发阈值
        ]

        adj = torch.zeros(self.n_prototypes, self.n_prototypes)
        for src, tgt in edges:
            adj[src, tgt] = 1.0
        adj.fill_diagonal_(1.0)                              # ① 全节点自环
        adj = torch.clamp(adj + adj.t(), 0, 1)               # ② 对称化

        self.edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        self.register_buffer('adj_matrix', adj)

    def forward(self, z, alpha, prototypes):
        device = z.device
        batch_size = z.size(0)

        proto_state = prototypes.clone().unsqueeze(0)        # (1, R, d)
        attn_mask = (1 - self.adj_matrix.to(device)) * -1e9  # 0=允许, -1e9=禁止

        for i, layer in enumerate(self.gat_layers):
            resid = proto_state
            proto_state = layer(proto_state, proto_state, proto_state,
                                attn_mask=attn_mask)[0]
            proto_state = self.norm_layers[i](resid + proto_state)   # ④ 残差
            proto_state = F.elu(proto_state)

        proto_enhanced = proto_state.squeeze(0)              # (R, d)

        z_unsqueezed = z.unsqueeze(1)                        # (batch, 1, d)
        proto_expanded = proto_enhanced.unsqueeze(0).expand(batch_size, -1, -1)

        h_proto, attn_weights = self.read_attention(
            z_unsqueezed, proto_expanded, proto_expanded
        )
        h_proto = h_proto.squeeze(1)                         # (batch, d)

        return h_proto, proto_enhanced, attn_weights
