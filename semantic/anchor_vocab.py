# semantic/schema.py
import os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GLOVE_PATH = os.path.join(PROJECT_ROOT, "dataset", "glove.6B.300d.txt")

ACTION_CATEGORIES = [
    ("SUCCESS",    ["success", "succeed", "complete", "done", "ok", "finished"]),
    ("FAILURE",    ["error", "fail", "failure", "exception", "crash", "panic", "denied", "refused"]),
    ("TIMEOUT",    ["timeout", "expired", "timed", "expire"]),
    ("RETRY",      ["retry", "resend", "reattempt", "resync", "retrying"]),
    ("RECOVERY",   ["recover", "restart", "repair", "restore", "resume", "reboot"]),
    ("RESOURCE_OP",["allocate", "mount", "access", "release", "free", "use"]),
    ("DATA_OP",    ["read", "write", "receive", "transmit", "send", "serve", "transfer", "fetch",
                    "delete", "close", "open", "reopen", "create"]),
    ("STATE_CHANGE",["start", "stop", "enable", "disable", "activate", "terminate", "begin", "end",
                     "configure", "setup", "initialize", "prepare", "set"]),
    ("THRESHOLD",  ["threshold", "limit", "exceed", "overflow", "over"]),
    ("MONITOR",    ["check", "verify", "detect", "status", "summary", "scan", "monitor", "report"]),
    ("PAD",        []),
]

N_ACTIONS = len(ACTION_CATEGORIES)


def load_glove(glove_path=DEFAULT_GLOVE_PATH, dim=300):
    word_vec = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != dim + 1:
                continue
            word = parts[0]
            vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            word_vec[word] = vec
    return word_vec


def anchor_vectors(glove_path=DEFAULT_GLOVE_PATH, dim=300):
    glove = load_glove(glove_path, dim)
    names = []
    anchors = []
    for name, words in ACTION_CATEGORIES:
        names.append(name)
        vecs = [glove[w] for w in words if w in glove]
        if len(vecs) == 0:
            anchors.append(np.random.randn(dim).astype(np.float32) * 0.01)
            print(f"[schema] Warning: no GloVe vectors for {name}, using random init")
        else:
            anchors.append(np.mean(vecs, axis=0).astype(np.float32))
    return names, np.stack(anchors)
