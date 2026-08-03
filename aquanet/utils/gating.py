"""Soft probabilistic gating for the hierarchical head."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftProbabilisticGating(nn.Module):
    """Combine a binary and a type head into one normalised 7-class distribution.

        P(clean)    = P_binary(clean)
        P(class_k)  = P_binary(contaminated) * P_type(k),  k in 1..6

    The product sums to one by construction and passes gradient to both heads. Note the
    consequence exploited in the paper's lambda-mix sanity check: when the hierarchical
    objective is switched off entirely, inference still routes through this product, so
    untrained heads produce a near-constant prediction rather than falling back to the
    flat logits.
    """

    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, binary_logits, type_logits):
        if binary_logits.dim() == 2 and binary_logits.size(1) == 1:
            p_contam = torch.sigmoid(binary_logits / self.temperature)
            p_clean = 1.0 - p_contam
        else:
            b = F.softmax(binary_logits / self.temperature, dim=1)
            p_clean, p_contam = b[:, 0:1], b[:, 1:2]
        p_type = F.softmax(type_logits / self.temperature, dim=1)
        return torch.cat([p_clean, p_contam * p_type], dim=1)
