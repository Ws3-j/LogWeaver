"""Dataset train/dev/test splitting.

The previous implementation duplicated near-identical split functions for
every ratio and anomaly-filter setting. The generic :func:`cut` below keeps
the original behaviour; the named aliases preserve the historical import
names used across experiments.
"""
import random
from functools import partial

import numpy as np


def split_instances(instances, train_frac, dev_frac=0.1):
    """Split a time-ordered instance list into train/dev/test by prefixes.

    The train portion is shuffled in place; dev and test keep their order.
    """
    n = len(instances)
    dev_split = int(dev_frac * n)
    train_split = int(train_frac * n)
    train = instances[:(train_split + dev_split)]
    np.random.shuffle(train)
    dev = train[train_split:]
    train = train[:train_split]
    test = instances[(train_split + dev_split):]
    return train, dev, test


def cut(instances, train_frac, dev_frac=0.1, anomaly_keep=None):
    """Generic split.

    Args:
        instances: List of :class:`Instance`.
        train_frac: Fraction used for the train split.
        dev_frac: Fraction used for the dev split.
        anomaly_keep: When set, anomalous train instances are retained with
            this probability (others dropped). ``None`` keeps all instances.
    """
    train, dev, test = split_instances(instances, train_frac, dev_frac)
    if anomaly_keep is not None:
        kept = []
        for ins in train:
            if ins.label == 'Anomalous' and random.random() > anomaly_keep:
                continue
            kept.append(ins)
        train = kept
    return train, dev, test


def cut_all(instances):
    """Shuffle and return everything as train; empty dev/test."""
    np.random.shuffle(instances)
    return instances, [], []


# --- Historical aliases (original ratios / filter settings) -----------------
cut_by_613 = partial(cut, train_frac=0.6, dev_frac=0.1)
cut_by_316 = partial(cut, train_frac=0.3, dev_frac=0.1)
cut_by_415 = partial(cut, train_frac=0.4, dev_frac=0.1)
cut_by_514 = partial(cut, train_frac=0.5, dev_frac=0.1)
cut_by_217 = partial(cut, train_frac=0.2, dev_frac=0.1)

cut_by_316_filter = partial(cut, train_frac=0.3, dev_frac=0.1, anomaly_keep=0.01)
cut_by_415_filter = partial(cut, train_frac=0.4, dev_frac=0.1, anomaly_keep=0.01)
cut_by_226_filter = partial(cut, train_frac=0.2, dev_frac=0.2, anomaly_keep=0.01)
cut_by_514_filter = partial(cut, train_frac=0.5, dev_frac=0.1, anomaly_keep=0.01)
cut_by_613_filter = partial(cut, train_frac=0.6, dev_frac=0.1, anomaly_keep=0.01)
cut_by_172_filter = partial(cut, train_frac=0.1, dev_frac=0.7, anomaly_keep=0.01)
cut_by_253_filter = partial(cut, train_frac=0.2, dev_frac=0.5, anomaly_keep=0.01)
