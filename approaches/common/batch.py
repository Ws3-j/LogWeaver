"""Batch preparation utilities."""
import torch
import numpy as np


def prepare_batch(batch, vocab):
    """Build a batch tensor tuple with action/state glove vectors."""
    seq_len = max(len(inst.sequence) for inst in batch)
    bsz = len(batch)
    event_ids = torch.zeros(bsz, seq_len, dtype=torch.long)
    masks = torch.zeros(bsz, seq_len, dtype=torch.float)
    action_vecs = torch.zeros(bsz, seq_len, 300, dtype=torch.float)
    state_vecs = torch.zeros(bsz, seq_len, 300, dtype=torch.float)
    for b, inst in enumerate(batch):
        loader = inst.loader
        offset = inst.offset
        for t, eid in enumerate(inst.sequence):
            gid = eid + offset
            if gid >= vocab.vocab_size or gid < 0:
                gid = 0
            event_ids[b, t] = gid
            masks[b, t] = 1.0
            action_vecs[b, t] = torch.from_numpy(loader.get_action_vec(eid))
            state_vecs[b, t] = torch.from_numpy(loader.get_state_vec(eid))
    return event_ids, masks, action_vecs, state_vecs


def make_tmpl_embs(event_ids, device, emb_t):
    """Lookup template embeddings from precomputed embedding matrix."""
    return emb_t[event_ids.to(device)]
