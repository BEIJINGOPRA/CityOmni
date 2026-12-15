import numpy as np
import torch
import torch.nn as nn


class Poly2VecBase(nn.Module):
    def __init__(self, min_freq=0.1, max_freq=10.0, num_freqs=10, embed_dim=32):
        super().__init__()
        self.min_freq = float(min_freq)
        self.max_freq = float(max_freq)
        self.num_freqs = int(num_freqs)
        self.embed_dim = int(embed_dim)

        if self.num_freqs > 1:
            ratio = (self.max_freq / self.min_freq) ** (1.0 / (self.num_freqs - 1))
            freq_bands = self.min_freq * (
                ratio ** torch.arange(self.num_freqs, dtype=torch.float32)
            )
        else:
            freq_bands = torch.tensor([self.min_freq], dtype=torch.float32)

        zero_freq = torch.zeros(1, dtype=torch.float32)
        u_list = torch.cat([freq_bands, -freq_bands, zero_freq])
        v_list = torch.cat([freq_bands, -freq_bands, zero_freq])

        u_grid, v_grid = torch.meshgrid(u_list, v_list, indexing="ij")

        self.register_buffer("u", u_grid.flatten())
        self.register_buffer("v", v_grid.flatten())
        self.num_features = int(self.u.shape[0])
        self.output_dim = self.num_features * 2


class PointEncoder(Poly2VecBase):
    def __init__(self, min_freq=0.1, max_freq=10.0, num_freqs=10, embed_dim=32):
        super().__init__(
            min_freq=min_freq,
            max_freq=max_freq,
            num_freqs=num_freqs,
            embed_dim=embed_dim,
        )

    def forward(self, points):
        if isinstance(points, (list, tuple, np.ndarray)):
            points_tensor = torch.as_tensor(
                points, dtype=torch.float32, device=self.u.device
            )
        else:
            points_tensor = points.to(device=self.u.device, dtype=torch.float32)

        if points_tensor.numel() == 0:
            return torch.zeros(
                (0, self.num_features * 2),
                dtype=torch.float32,
                device=self.u.device,
            )

        if points_tensor.dim() == 1:
            points_tensor = points_tensor.unsqueeze(0)

        arg = -2.0 * np.pi * (
            torch.outer(points_tensor[:, 0], self.u)
            + torch.outer(points_tensor[:, 1], self.v)
        )
        real = torch.cos(arg)
        imag = torch.sin(arg)
        return torch.cat([real, imag], dim=-1)
