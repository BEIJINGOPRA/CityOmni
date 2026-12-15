import json
import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class Omni_Head_Config:
    def __init__(
        self,
        hidden_dim: int = 1024,
        num_st_queries: int = 512,
        num_temporal_queries: int = 512,
        num_flow_queries: int = 512,
        num_layers: int = 2,
        num_attention_heads: int = 8,
        ffn_dim: int = 2048,
        node_embed_dim: int = 128,
        enable_pointer: bool = True,
        memory_scale: float = 0.01,
        flow_dim: int = 12,
    ):
        self.hidden_dim = hidden_dim
        self.num_st_queries = num_st_queries
        self.num_temporal_queries = num_temporal_queries
        self.num_flow_queries = num_flow_queries
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.ffn_dim = ffn_dim
        self.node_embed_dim = node_embed_dim
        self.enable_pointer = enable_pointer
        self.memory_scale = memory_scale
        self.flow_dim = flow_dim

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def __str__(self) -> str:
        return self.__repr__()


class Omni_Head_Decoder(nn.Module):
    def __init__(self, config: Omni_Head_Config):
        super().__init__()
        self.config = config
        self.st_query = nn.Embedding(config.num_st_queries, config.hidden_dim)
        self.temporal_query = nn.Embedding(config.num_temporal_queries, config.hidden_dim)
        self.flow_query = nn.Embedding(config.num_flow_queries, config.hidden_dim)

        self.backbone_norm = nn.LayerNorm(config.hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_attention_heads,
            dim_feedforward=config.ffn_dim,
            batch_first=True,
            norm_first=True,
        )
        decoder_final_norm = nn.LayerNorm(config.hidden_dim)
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.num_layers,
            norm=decoder_final_norm,
        )

        self.st_head = nn.Linear(config.hidden_dim, 2)
        self.temporal_head = nn.Linear(config.hidden_dim, 1)
        self.flow_head = nn.Linear(config.hidden_dim, config.flow_dim)
        self.sp_query = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.sp_key = nn.Linear(config.node_embed_dim, config.hidden_dim)

    def forward(
        self,
        backbone_output: torch.Tensor,
        query_padding_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
        node_embeddings: Optional[torch.Tensor] = None,
        cand_index: Optional[torch.Tensor] = None,
    ):
        query_length = query_padding_mask.shape[1]
        base_st_queries = self.st_query.weight[:query_length]
        base_temporal_queries = self.temporal_query.weight[:query_length]
        base_flow_queries = self.flow_query.weight[:query_length]

        batch_size = backbone_output.shape[0]
        st_queries = base_st_queries.unsqueeze(0).expand(batch_size, -1, -1)
        temporal_queries = base_temporal_queries.unsqueeze(0).expand(batch_size, -1, -1)
        flow_queries = base_flow_queries.unsqueeze(0).expand(batch_size, -1, -1)
        input_queries = torch.cat([st_queries, temporal_queries, flow_queries], dim=1)

        backbone_output = backbone_output.to(input_queries.dtype)
        backbone_output = self.backbone_norm(backbone_output) * self.config.memory_scale
        query_padding_mask = ~query_padding_mask.bool()
        key_padding_mask = ~key_padding_mask.bool()
        tgt_padding_mask = torch.cat(
            [query_padding_mask, query_padding_mask, query_padding_mask], dim=1
        )

        decoder_output = self.decoder(
            tgt=input_queries,
            memory=backbone_output,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=key_padding_mask,
        )

        st_output = decoder_output[:, :query_length, :]
        temporal_output = decoder_output[:, query_length:2 * query_length, :]
        flow_output = decoder_output[:, 2 * query_length:, :]

        st_result = self.st_head(st_output)
        temporal_result = self.temporal_head(temporal_output)
        flow_result = self.flow_head(flow_output)

        node_scores = None
        if (
            self.config.enable_pointer
            and node_embeddings is not None
            and cand_index is not None
        ):
            q = self.sp_query(st_output)
            k = self.sp_key(node_embeddings.to(q.dtype))
            scores = torch.einsum('bqh,bnh->bqn', q, k) / math.sqrt(q.shape[-1])
            raw_idx = cand_index.to(scores.device).long()
            n_nodes = scores.shape[2]
            valid_mask = (raw_idx >= 0) & (raw_idx < n_nodes)
            safe_idx = raw_idx.clamp(min=0, max=max(n_nodes - 1, 0))
            node_scores = scores.gather(2, safe_idx)
            node_scores = node_scores.masked_fill(~valid_mask, -1e4)

        return st_result, temporal_result, flow_result, node_scores
