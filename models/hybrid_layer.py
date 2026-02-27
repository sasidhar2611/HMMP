import torch
import torch.nn as nn

class HybridLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(HybridLayer, self).__init__()

        # MAC path
        self.mac = nn.Linear(in_features, out_features)

        # MAM path
        self.weight_mam = nn.Parameter(torch.randn(out_features, in_features))
        self.bias_mam = nn.Parameter(torch.zeros(out_features))

        # Learnable alpha
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):

        # MAC output
        mac_out = self.mac(x)

        # MAM output
        xw = x.unsqueeze(1) * self.weight_mam
        mam_out, _ = torch.max(xw, dim=2)
        mam_out = mam_out + self.bias_mam

        # Hybrid output
        return self.alpha * mac_out + (1 - self.alpha) * mam_out
