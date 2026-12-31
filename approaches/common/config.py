"""Shared experiment configuration."""
import os

SEED = int(os.environ.get("SEED", 1))
LSTM_HIDDENS = 100
BATCH_SIZE = 64
EPOCHS = 20
D_PROTO = 64
N_PROTOTYPES = 11
N_GAT_HEADS = 4
N_GAT_LAYERS = 2
LR = 2e-3
TAU_START = 1.0
CORR_SCALE_MAX = 0.2
CORR_WARMUP_EPOCHS = 3

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
