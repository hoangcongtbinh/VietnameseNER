from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    """
    Trích xuất vector đặc trưng ký tự của từ bằng 1D Convolution + Max-Pooling.
    Hỗ trợ cả đơn cửa sổ (kernel_size=3, mặc định) và đa cửa sổ (kernel_sizes=[2, 3, 4]).
    Input: [B, T, L]
    Output: [B, T, out_dim]
    """

    def __init__(
        self,
        n_chars: int,
        char_dim: int = 30,
        num_filters: int = 50,
        kernel_size: int = 3,
        kernel_sizes: Sequence[int] | None = None,
        dropout: float = 0.5,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        if kernel_sizes is not None and len(kernel_sizes) > 0:
            self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
            self.convs = nn.ModuleList(
                [nn.Conv1d(char_dim, num_filters, k, padding=k // 2) for k in self.kernel_sizes]
            )
            self.conv = None
            self.out_dim = num_filters * len(self.kernel_sizes)
        else:
            self.kernel_sizes = None
            self.conv = nn.Conv1d(char_dim, num_filters, kernel_size, padding=kernel_size // 2)
            self.convs = None
            self.out_dim = num_filters

    def forward(self, chars: torch.Tensor) -> torch.Tensor:
        # chars: [B, T, L]
        B, T, L = chars.shape
        flat_chars = chars.view(B * T, L)
        char_mask = flat_chars != self.pad_idx
        has_char = char_mask.any(dim=1)

        x = self.emb(flat_chars)  # [BT, L, char_dim]
        x = self.drop(x).transpose(1, 2)  # [BT, char_dim, L]

        if self.convs is not None:
            pooled_branches = []
            for conv in self.convs:
                h = torch.relu(conv(x))[:, :, :L]  # cắt về đúng L khi kernel chẵn (k=2, 4)
                h = h.masked_fill(~char_mask.unsqueeze(1), -1e9)
                pooled_branches.append(h.max(dim=2).values)
            pooled = torch.cat(pooled_branches, dim=1)
        else:
            assert self.conv is not None
            h = torch.relu(self.conv(x))[:, :, :L]  # [BT, num_filters, L]
            h = h.masked_fill(~char_mask.unsqueeze(1), -1e9)
            pooled = h.max(dim=2).values  # max-pool theo chiều ký tự -> [BT, num_filters]

        pooled = pooled * has_char.unsqueeze(1).to(pooled.dtype)
        return pooled.view(B, T, -1)


class CharBiLSTM(nn.Module):
    """
    Trích xuất vector ký tự bằng BiLSTM 2 chiều trên chuỗi ký tự của từng từ (dùng cho ablation).
    Input: [B, T, L]
    Output: [B, T, out_dim]
    """

    def __init__(
        self,
        n_chars: int,
        char_dim: int = 30,
        hidden_dim: int = 25,
        dropout: float = 0.5,
        pad_idx: int = 0,
    ):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=pad_idx)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            char_dim,
            hidden_dim,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.out_dim = hidden_dim * 2

    def forward(self, chars: torch.Tensor) -> torch.Tensor:
        B, T, L = chars.shape
        flat_chars = chars.view(B * T, L)
        has_char = (flat_chars != self.pad_idx).any(dim=-1)
        # Độ dài từ thực tế (bỏ qua pad)
        word_lens = (flat_chars != self.pad_idx).sum(dim=-1).clamp(min=1).cpu()

        x = self.drop(self.emb(flat_chars))  # [BT, L, char_dim]
        packed = pack_padded_sequence(x, word_lens, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)  # h_n: [2, BT, hidden_dim]

        # Nối hidden cuối của chiều xuôi (h_n[0]) và ngược (h_n[1])
        char_rep = torch.cat([h_n[0], h_n[1]], dim=-1)  # [BT, 2*hidden_dim]
        char_rep = char_rep * has_char.unsqueeze(-1).to(char_rep.dtype)
        return char_rep.view(B, T, -1)
