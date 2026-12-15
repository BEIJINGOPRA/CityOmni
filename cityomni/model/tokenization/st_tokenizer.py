from typing import Optional

import torch
import torch.nn as nn

from .configuration import ST_TokenizerConfig

ACTIVATION_FUNCTIONS = {
    'relu': nn.ReLU,
    'gelu': nn.GELU,
}


class TransformerLayer(nn.Module):
    def __init__(self, config: ST_TokenizerConfig):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            batch_first=True,
        )
        self.layer_norm1 = nn.LayerNorm(config.hidden_dim)
        self.layer_norm2 = nn.LayerNorm(config.hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_dim, config.ffn_dim),
            ACTIVATION_FUNCTIONS[config.activation_function](),
            nn.Dropout(config.ffn_dropout),
            nn.Linear(config.ffn_dim, config.hidden_dim),
            nn.Dropout(config.ffn_dropout),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed_hidden = self.layer_norm1(hidden_states)
        attn_output, _ = self.self_attention(
            query=normed_hidden,
            key=normed_hidden,
            value=normed_hidden,
            attn_mask=attention_mask,
            need_weights=False,
        )
        hidden_states = hidden_states + attn_output
        normed_hidden = self.layer_norm2(hidden_states)
        ffn_output = self.ffn(normed_hidden)
        hidden_states = hidden_states + ffn_output
        return hidden_states


class ST_Tokenizer(nn.Module):
    def __init__(self, config: ST_TokenizerConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.input_dim, config.hidden_dim)
        self.layers = nn.ModuleList(
            [TransformerLayer(config) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.output_projection = nn.Linear(config.hidden_dim, config.output_dim)
        self.spatial_embeddings = nn.Embedding(
            config.max_path_distance,
            config.num_attention_heads,
            padding_idx=0,
        )

    def forward(
        self,
        node_sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        spd_bias: torch.Tensor,
    ) -> torch.Tensor:
        node_sequence = node_sequence.to(self.input_projection.weight.dtype)
        hidden_states = self.input_projection(node_sequence)
        spd_bias = torch.clamp(
            spd_bias.long(),
            min=0,
            max=self.config.max_path_distance - 1,
        )
        spatial_bias = self.spatial_embeddings(spd_bias).to(hidden_states.dtype)
        spatial_bias = spatial_bias.permute(0, 3, 1, 2)

        attn_bias = torch.zeros_like(attention_mask, dtype=hidden_states.dtype)
        attn_bias = attn_bias.masked_fill(~attention_mask.bool(), -1e4)
        attn_bias = attn_bias.unsqueeze(1).expand(
            -1, self.config.num_attention_heads, -1, -1
        )

        full_attention_bias = attn_bias + spatial_bias
        batch_size, num_heads, num_nodes, _ = full_attention_bias.shape
        full_attention_bias = full_attention_bias.reshape(
            batch_size * num_heads, num_nodes, num_nodes
        )

        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=full_attention_bias)

        hidden_states = self.final_norm(hidden_states)
        final_embedding = self.output_projection(hidden_states)
        return final_embedding
