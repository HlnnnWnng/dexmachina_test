# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class RetargetMLP(nn.Module):
    """
    Human-vector -> robot joint targets
    in_dim  = 3 * K_vec
    out_dim = ndof
    """
    def __init__(self, in_dim: int, out_dim: int, hidden=(256, 256), act=nn.SiLU, dropout=0.0):
        super().__init__()
        hs = list(hidden)
        layers = []
        last = in_dim
        for h in hs:
            layers += [nn.Linear(last, h), act()]
            if dropout > 0:
                layers += [nn.Dropout(dropout)]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, h_vec: torch.Tensor) -> torch.Tensor:
        """
        h_vec: (B, in_dim) - concatenated fingertip-to-wrist vectors
        return: (B, out_dim) - joint targets
        """      

        return self.net(h_vec)

    @staticmethod
    def loss(pred: torch.Tensor, target: torch.Tensor):
        # robust regression
        return F.smooth_l1_loss(pred, target)
