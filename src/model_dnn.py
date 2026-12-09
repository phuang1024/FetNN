import torch.nn as nn

from data_load import *


class FetDNNModel(nn.Module):
    """DNN forward surrogate model.
    (B, X_DIM) -> (B, Y_DIM)
    """
    # TODO tune this.
    dim_hidden = 24

    def __init__(self):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(X_DIM, self.dim_hidden),
            nn.SiLU(),

            nn.Linear(self.dim_hidden, self.dim_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(self.dim_hidden, self.dim_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),

            nn.Linear(self.dim_hidden, Y_DIM),
        )

    def forward(self, x):
        return self.mlp(x)
