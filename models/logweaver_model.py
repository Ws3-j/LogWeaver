"""LogWeaver graph-sequence dual-stream detection network."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.prototype_router import PrototypeRouter
from models.prototype_gat import PrototypeGAT


class LogWeaverModel(nn.Module):
    def __init__(self, vocab, n_prototypes=11, d_proto=64, d_hidden=100,
                 n_gat_heads=4, n_gat_layers=2, anchor_vecs=None):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.d_proto = d_proto
        self.d_hidden = d_hidden

        self.word_embed = nn.Embedding(
            vocab.vocab_size, vocab.word_dim, padding_idx=vocab.PAD)
        self.word_embed.weight.data.copy_(torch.from_numpy(vocab.embeddings))
        self.word_embed.weight.requires_grad = False

        self.router = PrototypeRouter(
            n_prototypes=n_prototypes, d_proto=d_proto,
            d_res=d_proto, d_embed=vocab.word_dim, d_sem=300)

        if anchor_vecs is not None:
            self.router.init_anchors(anchor_vecs)

        self.gru = nn.GRU(input_size=vocab.word_dim + 2 * d_proto,
                          hidden_size=d_hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)

        self.proto_gat = PrototypeGAT(
            n_prototypes=n_prototypes, d_proto=d_proto,
            n_heads=n_gat_heads, n_layers=n_gat_layers)

        self.gate = nn.Sequential(
            nn.Linear(2 * d_proto, 128), nn.ReLU(),
            nn.Linear(128, 1), nn.Sigmoid())

        self.seq_proj = nn.Linear(2 * d_hidden, d_proto)
        self.proto_proj = nn.Linear(d_proto, d_proto)
        self.classifier = nn.Linear(d_proto, 2)

        # Hyperparams.
        self.lambda_align = 0.1
        self.lambda_h = 0.01
        self.lambda_g = 0.05
        self.lambda_rep = 0.02
        self.proto_margin = 1.0
        self.h_target_ratio = 0.5

        self.last_alpha_max = 0.0
        self.last_used_proto = 0
        self.last_proto_std = 0.0
        self.last_proto_mindist = 0.0
        self.last_fallback_rate = 0.0
        self.last_gate = 0.0
        self.last_cluster = 0.0
        self.last_rep = 0.0
        self.last_entropy = 0.0
        self.last_h_target = 0.0
        self.last_h_bonus = 0.0
        self.last_prior_agree = 1.0
        self.gate_pen = None

    def init_anchors(self, anchor_vecs):
        """Initialize prototype anchors from schema anchor vectors."""
        self.router.init_anchors(anchor_vecs)

    def forward(self, event_ids, tmpl_embs, action_vecs, state_vecs, masks):
        batch_size, seq_len = event_ids.size()
        word_embeds = self.word_embed(event_ids)

        tmpl_flat = tmpl_embs.view(-1, tmpl_embs.size(-1))
        action_flat = action_vecs.view(-1, action_vecs.size(-1))
        state_flat = state_vecs.view(-1, state_vecs.size(-1))

        z_flat, alpha_flat, _, anchor_flat, u_t_flat, _ = self.router(
            tmpl_flat, action_flat, state_flat)

        z = z_flat.view(batch_size, seq_len, -1)
        alpha = alpha_flat.view(batch_size, seq_len, -1)
        anchor = anchor_flat.view(batch_size, seq_len, -1)
        u_t = u_t_flat.view(batch_size, seq_len, 1)

        # GRU with padding ignored.
        lengths = masks.long().sum(dim=1).clamp(min=1)
        gru_in = torch.cat([word_embeds, z], dim=-1)
        packed = nn.utils.rnn.pack_padded_sequence(
            gru_in, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len)

        m = masks.unsqueeze(-1)
        h_seq = (gru_out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-8)
        h_seq_proj = self.seq_proj(h_seq)

        valid_mask = masks * (1 - u_t.squeeze(-1))
        me = valid_mask.unsqueeze(-1)
        denom = me.sum(dim=1).clamp(min=1e-8)
        z_pooled = (z * me).sum(dim=1) / denom
        alpha_pooled = (alpha * me).sum(dim=1) / denom

        prototypes = self.router.get_prototypes()
        h_proto, _, _ = self.proto_gat(
            z_pooled[:, :self.d_proto], alpha_pooled, prototypes)
        h_proto_proj = self.proto_proj(h_proto)

        gate_weight = self.gate(torch.cat([h_seq_proj, h_proto_proj], dim=-1))
        h_fused = gate_weight * h_seq_proj + (1 - gate_weight) * h_proto_proj
        self.gate_pen = ((gate_weight - 0.5) ** 2).mean()

        logits = self.classifier(h_fused)
        loss_align = self.compute_alignment_loss(alpha, anchor, prototypes, masks)

        with torch.no_grad():
            _m = masks.bool()
            self.last_alpha_max = float(alpha.max(dim=-1).values[_m].mean())
            self.last_used_proto = int(torch.unique(alpha.argmax(dim=-1)[_m]).numel())
            self.last_proto_std = float(prototypes.std())
            d = torch.cdist(prototypes.detach(), prototypes.detach())
            iu = torch.triu_indices(self.n_prototypes, self.n_prototypes, offset=1)
            self.last_proto_mindist = float(d[iu[0], iu[1]].min())
            self.last_fallback_rate = float(u_t.mean())
            self.last_gate = float(gate_weight.mean())
            self.last_prior_agree = self.router.last_prior_agree

        return logits, alpha, loss_align

    def compute_alignment_loss(self, alpha, anchor, prototypes, masks):
        me = masks.unsqueeze(-1)
        alpha_masked = alpha * me
        anchor_masked = anchor * me

        anchor_exp = anchor_masked.unsqueeze(2)
        proto_exp = prototypes.detach().unsqueeze(0).unsqueeze(0)
        dist = torch.sum((anchor_exp - proto_exp) ** 2, dim=-1)
        cluster_loss = torch.sum(alpha_masked * dist) / (me.sum() + 1e-8)

        avg_alpha = alpha_masked.sum(dim=(0, 1))
        avg_alpha = avg_alpha / (avg_alpha.sum() + 1e-8)
        entropy = -torch.sum(avg_alpha * torch.log(avg_alpha + 1e-8))

        h_target = math.log(self.n_prototypes) * self.h_target_ratio
        h_bonus = -self.lambda_h * torch.clamp(entropy, max=h_target)

        d = torch.cdist(prototypes, prototypes)
        iu = torch.triu_indices(self.n_prototypes, self.n_prototypes,
                                offset=1, device=d.device)
        pw = d[iu[0], iu[1]]
        rep_loss = F.relu(self.proto_margin - pw).mean()

        loss_align = (self.lambda_align * cluster_loss
                      + h_bonus
                      + self.lambda_rep * rep_loss)

        self.last_cluster = float(cluster_loss.detach())
        self.last_entropy = float(entropy.detach())
        self.last_h_target = float(h_target)
        self.last_h_bonus = float(h_bonus.detach())
        self.last_rep = float(rep_loss.detach())
        return loss_align

    @torch.no_grad()
    def reset_dead_prototypes(self, threshold=0.002, max_reset=2):
        """Reset low-usage prototypes using category anchors."""
        return self.router.reset_dead_prototypes(
            threshold=threshold, max_reset=max_reset)
