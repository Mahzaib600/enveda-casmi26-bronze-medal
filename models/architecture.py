import torch
import torch.nn as nn


class NeutralLossResMLP(nn.Module):
    """36,015-dim fragment + neutral-loss residual MLP for molecular fingerprint prediction."""

    def __init__(self, in_dim: int = 36015, hidden_dim: int = 1536, out_dim: int = 2048):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x_spec: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([x_spec, x_meta], dim=1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h)


class MultiScale1DCNN(nn.Module):
    """24-channel multi-scale 1D-CNN over binned MS/MS fragments and neutral losses."""

    def __init__(self, out_dim: int = 2048):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(24, 128, 7, stride=2, padding=3),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 256, 5, stride=2, padding=2),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 384, 5, stride=3, padding=2),
            nn.BatchNorm1d(384),
            nn.GELU(),
        )
        self.conv_k3 = nn.Conv1d(384, 192, 3, padding=1)
        self.conv_k9 = nn.Conv1d(384, 192, 9, padding=4)
        self.head = nn.Sequential(
            nn.Linear(783, 1536),
            nn.LayerNorm(1536),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(1536, out_dim),
        )

    def forward(self, x_spec: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        batch_size = x_spec.size(0)
        frag = x_spec[:, :24000].view(batch_size, 1500, 16).permute(0, 2, 1)
        nl = x_spec[:, 24000:].view(batch_size, 1500, 8).permute(0, 2, 1)
        h = self.stem(torch.cat([frag, nl], dim=1))
        h = torch.relu(torch.cat([self.conv_k3(h), self.conv_k9(h)], dim=1))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1), x_meta], dim=1))
