import numpy as np
import torch

from .point import Poly2VecBase


class PolylineEncoder(Poly2VecBase):
    def __init__(self, min_freq=0.1, max_freq=10.0, num_freqs=10, embed_dim=32):
        super().__init__(
            min_freq=min_freq,
            max_freq=max_freq,
            num_freqs=num_freqs,
            embed_dim=embed_dim,
        )

    def forward(self, polylines_list):
        device = self.u.device
        output_dim = self.num_features * 2
        if len(polylines_list) == 0:
            return torch.zeros((0, output_dim), dtype=torch.float32, device=device)

        batch_embeddings = []

        for pl in polylines_list:
            if isinstance(pl, (list, tuple, np.ndarray)):
                pl_tensor = torch.as_tensor(pl, dtype=torch.float32, device=device)
            else:
                pl_tensor = pl.to(device=device, dtype=torch.float32)

            if pl_tensor.dim() != 2 or pl_tensor.shape[0] < 2:
                batch_embeddings.append(
                    torch.zeros(output_dim, dtype=torch.float32, device=device)
                )
                continue

            q = pl_tensor[:-1]
            r = pl_tensor[1:]

            diff = r - q
            diff_x = diff[:, 0]
            diff_y = diff[:, 1]
            seg_len = torch.sqrt(diff_x ** 2 + diff_y ** 2)

            mid = 0.5 * (q + r)
            sinc_arg = torch.outer(diff_x, self.u) + torch.outer(diff_y, self.v)
            term_sinc = torch.sinc(sinc_arg)

            exp_arg = -2.0 * np.pi * (
                torch.outer(mid[:, 0], self.u) + torch.outer(mid[:, 1], self.v)
            )
            term_cos = torch.cos(exp_arg)
            term_sin = torch.sin(exp_arg)

            f_real = seg_len.unsqueeze(1) * term_sinc * term_cos
            f_imag = seg_len.unsqueeze(1) * term_sinc * term_sin

            total_real = torch.sum(f_real, dim=0)
            total_imag = torch.sum(f_imag, dim=0)

            batch_embeddings.append(torch.cat([total_real, total_imag], dim=-1))

        return torch.stack(batch_embeddings, dim=0)
