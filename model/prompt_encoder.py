from torch import nn
from torch.nn import functional as F


class PromptEncoder(nn.Module):
    """Predicts the average score of a prompt from its text vector."""

    def __init__(self, text_dim, hidden_dim=512, input_dropout=0.3, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(text_dim)
        self.input_dropout = nn.Dropout(input_dropout)
        self.gate = nn.Linear(text_dim, hidden_dim)
        self.value = nn.Linear(text_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(hidden_dim, text_dim)
        self.readout = nn.Linear(text_dim, 1)

        # With a zero readout, the first prediction is the average score of the training set.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def encode(self, text):
        """Returns the text vector after the gated residual block. The noise encoder uses it too."""
        text = self.norm(text)

        # Dropout is applied to the gated branch only, so the skip connection keeps the full text vector.
        dropped_text = self.input_dropout(text)
        gated = F.silu(self.gate(dropped_text)) * self.value(dropped_text)
        correction = self.up(self.dropout(gated))

        return text + correction

    def forward(self, text):
        return self.readout(self.encode(text)).squeeze(-1)
