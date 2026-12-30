import torch.nn as nn

from data_load import *


class FetDNNModel(nn.Module):
    """DNN forward surrogate model.
    (B, X_DIM) -> (B, Y_DIM)
    """
    # TODO tune this.
    dim_hidden = 10

    def __init__(self):
        super().__init__()

        mlps = []
        for _ in range(Y_DIM):
            mlps.append(self.create_mlp())
        self.mlps = nn.ModuleList(mlps)

    def create_mlp(self):
        mlp = nn.Sequential(
            nn.Linear(X_DIM, self.dim_hidden),
            nn.SiLU(),

            nn.Linear(self.dim_hidden, self.dim_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(self.dim_hidden, self.dim_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(self.dim_hidden, 1),
        )
        return mlp

    def forward(self, x):
        outputs = []
        for mlp in self.mlps:
            outputs.append(mlp(x))
        outputs = torch.cat(outputs, dim=1)
        return outputs
