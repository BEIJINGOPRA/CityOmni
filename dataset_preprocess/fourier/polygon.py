import numpy as np
import torch
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import triangulate

from .point import Poly2VecBase


class PolygonEncoder(Poly2VecBase):
    def __init__(self, min_freq=0.1, max_freq=10.0, num_freqs=10, embed_dim=32):
        super().__init__(
            min_freq=min_freq,
            max_freq=max_freq,
            num_freqs=num_freqs,
            embed_dim=embed_dim,
        )
        canonical_matrix = torch.tensor(
            [
                [0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("canonical_inv", torch.linalg.inv(canonical_matrix))

    def _canonical_triangle_ft(self, u, v):
        orig_dtype = u.dtype
        u64 = u.to(torch.float64)
        v64 = v.to(torch.float64)
        two_pi = 2.0 * np.pi
        eps = 1e-6
        eps_both = 1e-4

        u_small = torch.abs(u64) <= eps
        v_small = torch.abs(v64) <= eps
        uv_small = torch.abs(u64 + v64) <= eps
        both_small = (torch.abs(u64) <= eps_both) & (torch.abs(v64) <= eps_both)

        denom = 4.0 * (np.pi ** 2) * u64 * v64 * (u64 + v64)
        general_mask = (
            (~both_small)
            & (~u_small)
            & (~v_small)
            & (~uv_small)
            & (torch.abs(denom) > 1e-12)
        )
        safe_denom = torch.where(general_mask, denom, torch.ones_like(denom))

        arg1 = -two_pi * u64
        arg2 = -two_pi * (u64 + v64)
        num_re = (u64 + v64) * torch.cos(arg1) - u64 * torch.cos(arg2) - v64
        num_im = (u64 + v64) * torch.sin(arg1) - u64 * torch.sin(arg2)

        f_re = num_re / safe_denom
        f_im = num_im / safe_denom

        def _f_zero_arg(w):
            th = two_pi * w
            small_th = torch.abs(th) < 1e-3
            safe_th = torch.where(small_th, torch.ones_like(th), th)
            th2 = safe_th * safe_th
            re_std = (1.0 - torch.cos(safe_th)) / th2
            im_std = (torch.sin(safe_th) - safe_th) / th2
            re_tay = 0.5 - (th * th) / 24.0
            im_tay = -th / 6.0 + (th * th * th) / 120.0
            return torch.where(small_th, re_tay, re_std), torch.where(small_th, im_tay, im_std)

        re_u0, im_u0 = _f_zero_arg(v64)
        re_uv0, im_uv0 = _f_zero_arg(u64)

        th_u = two_pi * u64
        small_thu = torch.abs(th_u) < 1e-3
        safe_thu = torch.where(small_thu, torch.ones_like(th_u), th_u)
        thu2 = safe_thu * safe_thu
        re_v0_std = (torch.cos(safe_thu) + safe_thu * torch.sin(safe_thu) - 1.0) / thu2
        im_v0_std = (safe_thu * torch.cos(safe_thu) - torch.sin(safe_thu)) / thu2
        re_v0_tay = 0.5 - (th_u * th_u) / 8.0
        im_v0_tay = -th_u / 3.0 + (th_u * th_u * th_u) / 30.0
        re_v0 = torch.where(small_thu, re_v0_tay, re_v0_std)
        im_v0 = torch.where(small_thu, im_v0_tay, im_v0_std)

        au = two_pi * u64
        bv = two_pi * v64
        re_both = 0.5 - (3.0 * au * au + 3.0 * au * bv + bv * bv) / 24.0
        im_both = -(2.0 * au + bv) / 6.0

        f_re = torch.where(uv_small & (~both_small), re_uv0, f_re)
        f_im = torch.where(uv_small & (~both_small), im_uv0, f_im)

        f_re = torch.where(v_small & (~both_small), re_v0, f_re)
        f_im = torch.where(v_small & (~both_small), im_v0, f_im)

        f_re = torch.where(u_small & (~both_small), re_u0, f_re)
        f_im = torch.where(u_small & (~both_small), im_u0, f_im)

        f_re = torch.where(both_small, re_both, f_re)
        f_im = torch.where(both_small, im_both, f_im)

        return f_re.to(orig_dtype), f_im.to(orig_dtype)

    def forward(self, polygons_list):
        device = self.u.device
        output_dim = self.num_features * 2
        if len(polygons_list) == 0:
            return torch.zeros((0, output_dim), dtype=torch.float32, device=device)

        batch_embeddings = []
        uv_vec = torch.stack([self.u, self.v], dim=0)
        ones = torch.ones((1, 3), dtype=torch.float32, device=device)

        for poly_coords in polygons_list:
            try:
                poly_shape = ShapelyPolygon(poly_coords)
                if not poly_shape.is_valid:
                    poly_shape = poly_shape.buffer(0)
                if poly_shape.is_empty:
                    batch_embeddings.append(
                        torch.zeros(output_dim, dtype=torch.float32, device=device)
                    )
                    continue
                triangles = triangulate(poly_shape)
            except Exception:
                batch_embeddings.append(
                    torch.zeros(output_dim, dtype=torch.float32, device=device)
                )
                continue

            total_real = torch.zeros_like(self.u)
            total_imag = torch.zeros_like(self.u)

            for tri in triangles:
                if not poly_shape.contains(tri.representative_point()):
                    continue
                coords = np.asarray(tri.exterior.coords, dtype=np.float32)[:3]
                if coords.shape != (3, 2):
                    continue
                q, r, s = torch.as_tensor(coords, dtype=torch.float32, device=device)

                area = 0.5 * torch.abs(
                    q[0] * (r[1] - s[1])
                    + r[0] * (s[1] - q[1])
                    + s[0] * (q[1] - r[1])
                )
                if area < 1e-6:
                    continue

                m_arb = torch.cat(
                    [torch.stack([q, r, s], dim=1), ones],
                    dim=0,
                )
                a_inv = torch.matmul(m_arb, self.canonical_inv)

                t_mat = a_inv[:2, :2]
                tau = a_inv[:2, 2]

                uv_prime = torch.matmul(t_mat.t(), uv_vec)
                u_prime, v_prime = uv_prime[0], uv_prime[1]
                f_can_re, f_can_im = self._canonical_triangle_ft(u_prime, v_prime)

                phase_arg = -2.0 * np.pi * (self.u * tau[0] + self.v * tau[1])
                cos_shift = torch.cos(phase_arg)
                sin_shift = torch.sin(phase_arg)
                det_t = torch.abs(torch.linalg.det(t_mat))

                term_re = det_t * (f_can_re * cos_shift - f_can_im * sin_shift)
                term_im = det_t * (f_can_re * sin_shift + f_can_im * cos_shift)

                total_real = total_real + term_re
                total_imag = total_imag + term_im

            batch_embeddings.append(torch.cat([total_real, total_imag], dim=-1))

        return torch.stack(batch_embeddings, dim=0)
