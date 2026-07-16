"""
Model definitions: Linear SSM, Selective SSM, LSTM classifier, and
Transformer encoder classifier — all for sequence classification.
"""
import torch
import torch.nn as nn


class LinearSSM(nn.Module):
    """
    Linear State Space Model for sequence classification.
    Recurrence:  h_t = A h_{t-1} + B x_t
    Output:      y   = C h_T  -> fc -> logits
    """

    def __init__(self, d_in, d_hidden, num_classes):
        super().__init__()
        self.A = nn.Parameter(torch.randn(d_hidden, d_hidden) * 0.1)
        self.B = nn.Linear(d_in, d_hidden, bias=False)
        self.C = nn.Linear(d_hidden, d_hidden, bias=False)
        self.fc = nn.Linear(d_hidden, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, d_in)
        batch, seq_len, _ = x.shape

        # Initialize hidden state to zeros
        h = torch.zeros(batch, self.A.shape[0], device=x.device)

        for t in range(seq_len):
            x_t = x[:, t]                    # (batch, d_in)
            # Recurrence: h = A h + B x_t
            h = h @ self.A.T + self.B(x_t)   # (batch, d_hidden)

        # Apply C to final hidden state, then classify
        y = self.C(h)          # (batch, d_hidden)
        out = self.fc(y)       # (batch, num_classes)
        return out


class SelectiveSSM(nn.Module):
    """
    Selective State Space Model.
    Recurrence:  h_t = A h_{t-1} + B x_t
    Gate:        g_t = sigmoid(W_g x_t)
    Output:      y_t = g_t * (C h_t)  -> classification from final y
    """

    def __init__(self, d_in, d_hidden, num_classes):
        super().__init__()
        self.A = nn.Parameter(torch.randn(d_hidden, d_hidden) * 0.1)
        self.B = nn.Linear(d_in, d_hidden, bias=False)
        self.C = nn.Linear(d_hidden, d_hidden, bias=False)
        self.W_g = nn.Linear(d_in, d_hidden, bias=True)   # gating network
        self.fc = nn.Linear(d_hidden, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, d_in)
        batch, seq_len, _ = x.shape

        # Initialize hidden state
        h = torch.zeros(batch, self.A.shape[0], device=x.device)

        y = None
        for t in range(seq_len):
            x_t = x[:, t]                    # (batch, d_in)

            # Update state
            h = h @ self.A.T + self.B(x_t)   # (batch, d_hidden)

            # Compute input-dependent gate
            g = torch.sigmoid(self.W_g(x_t))   # (batch, d_hidden)

            # Selective output: element-wise gate on C*h
            y = g * self.C(h)                 # (batch, d_hidden)

        # Classify from the final gated output
        out = self.fc(y)       # (batch, num_classes)
        return out


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)              # (batch, seq_len, embed_dim)
        _, (h_n, _) = self.lstm(emb)         # h_n: (1, batch, hidden)
        out = self.fc(h_n.squeeze(0))        # (batch, num_classes)
        return out


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, nhead, num_layers,
                 num_classes, max_len=1024, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_enc = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead,
            dim_feedforward=embed_dim * 2,
            batch_first=True, dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        emb = self.embedding(x) + self.pos_enc(positions)   # (batch, seq, embed)
        enc = self.encoder(emb)                              # (batch, seq, embed)
        # Use the [CLS] token representation (position 0)
        out = self.fc(enc[:, 0, :])                          # (batch, num_classes)
        return out


class SSMWrapper(nn.Module):
    """Wraps an SSM module so it can follow an nn.Embedding layer in a Sequential."""

    def __init__(self, ssm):
        super().__init__()
        self.ssm = ssm

    def forward(self, x):
        return self.ssm(x)
