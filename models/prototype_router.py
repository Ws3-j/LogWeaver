"""Differentiable cross-system prototype router for LogWeaver.

The router maps each heterogeneous event onto a shared prototype table. Two
behavioural switches are off by default so that the original few-shot
behaviour is preserved; the zero-label experiment enables them explicitly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeRouter(nn.Module):
    def __init__(self, n_prototypes=11, d_proto=64, d_res=64, d_embed=300,
                 d_sem=300, tau_init=1.0, corr_scale=0.3, prior_scale=1.0):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.d_proto = d_proto
        self.d_res = d_res
        self.d_sem = d_sem
        self.corr_scale = corr_scale
        self.prior_scale = prior_scale

        self.prototypes = nn.Parameter(torch.randn(n_prototypes, d_proto) * 0.1)

        # Prior from action/state glove vectors.
        self.prior_proj = nn.Linear(2 * d_sem, n_prototypes)
        # Correction from template residual.
        self.correction_mlp = nn.Sequential(
            nn.Linear(d_res + d_proto, 64), nn.ReLU(), nn.Linear(64, 1)
        )
        self.res_proj = nn.Linear(d_embed, d_res)
        # Semantic anchor projection for alignment loss.
        self.anchor_mlp = nn.Sequential(
            nn.Linear(2 * d_sem, 64), nn.ReLU(), nn.Linear(64, d_proto)
        )

        self.register_buffer('temperature', torch.tensor(tau_init))
        # Inference-time routing temperature; kept in sync with temperature
        # unless explicitly fixed (see :meth:`fix_eval_tau`).
        self.register_buffer('eval_tau', torch.tensor(tau_init))
        self._eval_tau_fixed = False
        self.register_buffer('usage', torch.ones(n_prototypes) / n_prototypes)
        self.register_buffer('category_anchors', torch.zeros(n_prototypes, d_sem))

        # --- Optional switches (default off, original behaviour) ---
        # Standardize the prior across prototypes before scaling.
        self.prior_standardize = False
        # Index of the PAD prototype excluded from routing logits (None = off).
        self.pad_idx = None

        self.last_prior_agree = 1.0
        self.last_z = None

    def init_anchors(self, anchor_vecs):
        """Initialize prototypes from category anchor vectors [N_ACTIONS, d_sem]."""
        with torch.no_grad():
            dev = self.prototypes.device
            anchor_vecs = anchor_vecs.to(dev)
            assert anchor_vecs.size(0) == self.n_prototypes
            self.category_anchors.copy_(anchor_vecs.detach())
            zero_state = torch.zeros_like(anchor_vecs)
            ve = torch.cat([anchor_vecs, zero_state], dim=-1)
            self.prototypes.copy_(self.anchor_mlp(ve).detach())

    def set_temperature(self, tau):
        self.temperature.fill_(float(tau))
        if not self._eval_tau_fixed:
            self.eval_tau.fill_(float(tau))

    def fix_eval_tau(self, tau):
        """Fix the inference-time routing temperature independently of training tau."""
        self.eval_tau.fill_(float(tau))
        self._eval_tau_fixed = True

    def set_corr_scale(self, s):
        self.corr_scale = float(s)

    def get_prototypes(self):
        return self.prototypes

    @torch.no_grad()
    def _update_usage(self, alpha):
        hard = alpha.argmax(dim=-1)
        frac = torch.bincount(hard, minlength=self.n_prototypes).float()
        frac = frac / frac.sum().clamp(min=1.0)
        self.usage.mul_(0.99).add_(0.01 * frac)

    @torch.no_grad()
    def reset_dead_prototypes(self, threshold=0.002, max_reset=2):
        """Reset low-usage prototypes to far category anchors."""
        dead = (self.usage < threshold).nonzero(as_tuple=True)[0]
        if dead.numel() == 0 or self.category_anchors.abs().sum() == 0:
            return 0
        k = min(int(dead.numel()), int(max_reset))
        if k <= 0:
            return 0
        zero_state = torch.zeros_like(self.category_anchors)
        anchors_proj = self.anchor_mlp(
            torch.cat([self.category_anchors, zero_state], dim=-1))
        d = torch.cdist(anchors_proj.detach(), self.prototypes.detach())
        far = d.min(dim=1).values.topk(k).indices
        for i, r in enumerate(dead.tolist()[:k]):
            self.prototypes[r] = anchors_proj[far[i]].detach()
        self.usage[dead[:k]] = 1.0 / self.n_prototypes
        return int(k)

    def forward(self, tmpl_emb, action_vec, state_vec, hard=False):
        batch_size = tmpl_emb.size(0)
        tau = self.temperature

        ve = torch.cat([action_vec, state_vec], dim=-1)
        prior = self.prior_proj(ve)
        if self.prior_standardize and self.n_prototypes > 2:
            mu = prior.mean(-1, keepdim=True)
            sd = prior.std(-1, keepdim=True).clamp(min=1e-6)
            prior = (prior - mu) / sd
        prior = prior * self.prior_scale

        res = self.res_proj(tmpl_emb)
        proto_expanded = self.prototypes.unsqueeze(0).expand(batch_size, -1, -1)
        res_expanded = res.unsqueeze(1).expand(-1, self.n_prototypes, -1)
        combined = torch.cat([res_expanded, proto_expanded], dim=-1)
        correction = torch.tanh(
            self.correction_mlp(combined).squeeze(-1)) * self.corr_scale

        logits = prior + correction
        if self.pad_idx is not None:
            logits[:, self.pad_idx] = -1e9

        if hard:
            alpha = F.one_hot(torch.argmax(logits, dim=-1),
                              num_classes=self.n_prototypes).float()
        elif self.training:
            gumbels = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8))
            alpha = F.softmax((logits + gumbels) / tau, dim=-1)
        else:
            alpha = F.softmax(logits / self.eval_tau, dim=-1)

        with torch.no_grad():
            self.last_prior_agree = float(
                (prior.argmax(dim=-1) == logits.argmax(dim=-1)).float().mean())

        max_alpha, _ = torch.max(alpha, dim=-1)
        u_t = (max_alpha < 1.5 / self.n_prototypes).float().unsqueeze(-1)

        z_full = torch.cat([torch.matmul(alpha, self.prototypes), res], dim=-1)
        zero_proto = torch.zeros(batch_size, self.d_proto, device=res.device)
        z = torch.where(u_t > 0,
                        torch.cat([zero_proto, res], dim=-1), z_full)
        self.last_z = z

        anchor = self.anchor_mlp(ve)
        if self.training:
            self._update_usage(alpha)
        return z, alpha, logits, anchor, u_t, alpha.mean(dim=0)
