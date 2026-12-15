import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from swift.llm import (
    Model,
    ModelGroup,
    ModelInfo,
    ModelMeta,
    get_model_tokenizer_with_flash_attn,
    register_model,
)
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast

from ...plugin.output import STPreTrainOutput
from ..omni_head.omni_head import Omni_Head_Config, Omni_Head_Decoder
from ..tokenization.configuration import ST_TokenizerConfig
from ..tokenization.st_tokenizer import ST_Tokenizer


class ST_Omni_Config(Qwen3Config):
    model_type = 'st-omni-qwen'

    def __init__(
        self,
        graph_config: Optional[Dict[str, Any]] = None,
        decoder_config: Optional[Dict[str, Any]] = None,
        static_feature_dim: int = 134,
        static_proj_dim: Optional[int] = None,
        flow_dim: int = 12,
        tokenizer_config: Optional[Dict[str, Any]] = None,
        tokenizer_num_layers: Optional[int] = None,
        decoder_num_layers: Optional[int] = None,
        disable_fourier: bool = False,
        disable_category: bool = False,
        disable_st_tokenizer: bool = False,
        disable_generator: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        raw_graph_config = graph_config if graph_config is not None else tokenizer_config
        if isinstance(raw_graph_config, ST_TokenizerConfig):
            self.graph_config = raw_graph_config
        elif isinstance(raw_graph_config, dict):
            self.graph_config = ST_TokenizerConfig(**raw_graph_config)
        else:
            self.graph_config = ST_TokenizerConfig()

        if tokenizer_num_layers is not None:
            self.tokenizer_num_layers = tokenizer_num_layers

        if static_proj_dim is not None:
            self.static_proj_dim = int(static_proj_dim)
            self.graph_config.input_dim = self.static_proj_dim
        else:
            self.static_proj_dim = int(self.graph_config.input_dim)

        if isinstance(decoder_config, Omni_Head_Config):
            self.decoder_config = decoder_config
        elif isinstance(decoder_config, dict):
            merged_decoder = {
                'hidden_dim': self.hidden_size,
                'node_embed_dim': self.static_proj_dim,
                'flow_dim': flow_dim,
            }
            merged_decoder.update(decoder_config)
            self.decoder_config = Omni_Head_Config(**merged_decoder)
        else:
            self.decoder_config = Omni_Head_Config(
                hidden_dim=self.hidden_size,
                node_embed_dim=self.static_proj_dim,
                flow_dim=flow_dim,
            )

        if decoder_num_layers is not None:
            self.decoder_num_layers = decoder_num_layers

        self.static_feature_dim = static_feature_dim
        self.flow_dim = flow_dim
        self.disable_fourier = bool(disable_fourier)
        self.disable_category = bool(disable_category)
        self.disable_st_tokenizer = bool(disable_st_tokenizer)
        self.disable_generator = bool(disable_generator)
        self.model_type = 'st-omni-qwen'

    @property
    def tokenizer_num_layers(self) -> int:
        return int(self.graph_config.num_layers)

    @tokenizer_num_layers.setter
    def tokenizer_num_layers(self, value: Optional[int]) -> None:
        if value is None:
            return
        if int(value) < 1:
            raise ValueError(
                f'tokenizer_num_layers must be >= 1, got {value}'
            )
        self.graph_config.num_layers = int(value)

    @property
    def decoder_num_layers(self) -> int:
        return int(self.decoder_config.num_layers)

    @decoder_num_layers.setter
    def decoder_num_layers(self, value: Optional[int]) -> None:
        if value is None:
            return
        if int(value) < 1:
            raise ValueError(
                f'decoder_num_layers must be >= 1, got {value}'
            )
        self.decoder_config.num_layers = int(value)

    @property
    def tokenizer_config(self) -> ST_TokenizerConfig:
        return self.graph_config

    @tokenizer_config.setter
    def tokenizer_config(self, value: ST_TokenizerConfig) -> None:
        if isinstance(value, dict):
            value = ST_TokenizerConfig(**value)
        self.graph_config = value
        self.static_proj_dim = int(value.input_dim)

    def set_extra_config(
        self,
        graph_config: ST_TokenizerConfig,
        decoder_config: Omni_Head_Config,
    ):
        self.graph_config = graph_config
        self.static_proj_dim = int(graph_config.input_dim)
        self.decoder_config = decoder_config

    def to_dict(self) -> Dict[str, Any]:
        output = super().to_dict()
        output['graph_config'] = self.graph_config.to_dict()
        output['decoder_config'] = self.decoder_config.to_dict()
        output['static_feature_dim'] = self.static_feature_dim
        output['static_proj_dim'] = self.static_proj_dim
        output['flow_dim'] = self.flow_dim
        output['tokenizer_num_layers'] = int(self.graph_config.num_layers)
        output['decoder_num_layers'] = int(self.decoder_config.num_layers)
        output['disable_fourier'] = bool(self.disable_fourier)
        output['disable_category'] = bool(self.disable_category)
        output['disable_st_tokenizer'] = bool(self.disable_st_tokenizer)
        output['disable_generator'] = bool(self.disable_generator)
        return output


class ST_Omni_Model(Qwen3ForCausalLM):
    def __init__(self, config: ST_Omni_Config):
        super().__init__(config)
        if config.disable_st_tokenizer:
            self.st_tokenizer = None
            self.direct_st_proj = nn.Linear(
                config.graph_config.input_dim, config.graph_config.output_dim
            )
        else:
            self.st_tokenizer = ST_Tokenizer(config.graph_config)
            self.direct_st_proj = None

        if config.disable_generator:
            self.omni_decoder = None
            self.direct_norm = nn.LayerNorm(config.hidden_size)
            self.direct_query_pos = nn.Embedding(
                max(int(config.decoder_config.num_st_queries), 512),
                config.hidden_size,
            )
            self.direct_st_head = nn.Linear(config.hidden_size, 2)
            self.direct_temporal_head = nn.Linear(config.hidden_size, 1)
            self.direct_flow_head = nn.Linear(config.hidden_size, config.flow_dim)
            self.direct_sp_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.direct_sp_key = nn.Linear(
                config.decoder_config.node_embed_dim, config.hidden_size
            )
        else:
            self.omni_decoder = Omni_Head_Decoder(config.decoder_config)
            self.direct_norm = None
            self.direct_query_pos = None
            self.direct_st_head = None
            self.direct_temporal_head = None
            self.direct_flow_head = None
            self.direct_sp_query = None
            self.direct_sp_key = None

        self.static_feature_projection = nn.Linear(
            config.static_feature_dim, config.graph_config.input_dim
        )
        self.st_to_llm = nn.Linear(
            config.graph_config.output_dim + config.flow_dim, config.hidden_size
        )

        self.post_init()
        if hasattr(self, 'lm_head'):
            del self.lm_head

    def _forward_direct_heads(
        self,
        backbone_output: torch.Tensor,
        query_padding_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
        node_embeddings: Optional[torch.Tensor] = None,
        cand_index: Optional[torch.Tensor] = None,
        aligned_middle: Optional[torch.Tensor] = None,
        aligned_mask: Optional[torch.Tensor] = None,
    ):
        bsz = backbone_output.shape[0]
        q_len = int(query_padding_mask.shape[1])
        head_dtype = self.direct_st_head.weight.dtype
        normed = self.direct_norm(backbone_output.to(head_dtype))
        key_mask = key_padding_mask.to(head_dtype).unsqueeze(-1)
        denom = key_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (normed * key_mask).sum(dim=1, keepdim=True) / denom
        pos_ids = torch.arange(q_len, device=backbone_output.device).clamp(
            max=self.direct_query_pos.num_embeddings - 1
        )
        pos_emb = self.direct_query_pos(pos_ids).to(head_dtype).unsqueeze(0)
        query_states = pooled.expand(bsz, q_len, -1) + pos_emb

        if aligned_middle is not None and aligned_mask is not None:
            aligned_normed = self.direct_norm(aligned_middle.to(head_dtype))
            use_aligned = aligned_mask.to(head_dtype).unsqueeze(-1)
            query_states = query_states + use_aligned * aligned_normed

        st_result = self.direct_st_head(query_states)
        temporal_result = self.direct_temporal_head(query_states)
        flow_result = self.direct_flow_head(query_states)

        node_scores = None
        if (
            self.config.decoder_config.enable_pointer
            and node_embeddings is not None
            and cand_index is not None
        ):
            q = self.direct_sp_query(query_states)
            k = self.direct_sp_key(node_embeddings.to(q.dtype))
            scores = torch.einsum('bqh,bnh->bqn', q, k) / math.sqrt(q.shape[-1])
            raw_idx = cand_index.to(scores.device).long()
            n_nodes = scores.shape[2]
            valid_mask = (raw_idx >= 0) & (raw_idx < n_nodes)
            safe_idx = raw_idx.clamp(min=0, max=max(n_nodes - 1, 0))
            node_scores = scores.gather(2, safe_idx)
            node_scores = node_scores.masked_fill(~valid_mask, -1e4)

        return st_result, temporal_result, flow_result, node_scores

    def get_output_embeddings(self):
        return None

    def set_output_embeddings(self, new_embeddings):
        return None

    def tie_weights(self, *args, **kwargs):
        return None

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        labels: Optional[Any] = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_type: str = '',
        **kwargs,
    ) -> STPreTrainOutput:
        raw_static_tensor = kwargs['static_tensor']
        raw_atten_mask = kwargs['atten_mask']
        raw_spd_bias = kwargs['spd_bias']

        input_prefix_index = kwargs['input_prefix_index']
        input_suffix_index = kwargs['input_suffix_index']
        input_middle_index = kwargs.get('input_middle_index')

        bsz, n_nodes = raw_static_tensor.shape[0], raw_static_tensor.shape[1]
        device = raw_static_tensor.device
        max_spd = self.config.graph_config.max_path_distance - 1

        effective_static_tensor = raw_static_tensor
        if self.config.disable_fourier or self.config.disable_category:
            effective_static_tensor = raw_static_tensor.clone()
            if self.config.disable_fourier:
                effective_static_tensor[..., :16] = 0.0
            if self.config.disable_category:
                effective_static_tensor[..., 16:126] = 0.0

        proj_dtype = self.static_feature_projection.weight.dtype
        raw_static_proj = self.static_feature_projection(
            effective_static_tensor.to(proj_dtype)
        )

        graph_static_tensor = effective_static_tensor
        graph_atten_mask = raw_atten_mask
        graph_spd_bias = raw_spd_bias
        valid_mid_per_batch = []
        mask_spatial_flags = []

        if input_middle_index is not None:
            graph_static_tensor = effective_static_tensor.clone()
            graph_atten_mask = raw_atten_mask.clone()
            graph_spd_bias = raw_spd_bias.clone()
            for b in range(bsz):
                if loss_mask is None:
                    should_mask = True
                elif loss_mask.ndim == 1:
                    should_mask = float(loss_mask[0].item()) > 0.5
                else:
                    should_mask = float(loss_mask[b, 0].item()) > 0.5
                mask_spatial_flags.append(should_mask)
                mid_pos = input_middle_index[b].long()
                valid_mid = mid_pos[(mid_pos >= 0) & (mid_pos < n_nodes)]
                valid_mid_per_batch.append(valid_mid)
                if should_mask and valid_mid.numel() > 0:
                    graph_static_tensor[b, valid_mid, :] = 0.0
                    graph_atten_mask[b, valid_mid, :] = 0
                    graph_atten_mask[b, :, valid_mid] = 0
                    graph_spd_bias[b, valid_mid, :] = max_spd
                    graph_spd_bias[b, :, valid_mid] = max_spd

        graph_static_proj = self.static_feature_projection(
            graph_static_tensor.to(proj_dtype)
        )
        if self.config.disable_st_tokenizer:
            graph_tokens = self.direct_st_proj(
                graph_static_proj.to(self.direct_st_proj.weight.dtype)
            )
        else:
            graph_tokens = self.st_tokenizer(
                node_sequence=graph_static_proj,
                attention_mask=graph_atten_mask,
                spd_bias=graph_spd_bias,
            )

        flow_dim = self.config.flow_dim
        prefix_flow_tensor = kwargs.get('input_prefix_flow')
        if prefix_flow_tensor is None:
            prefix_flow_tensor = torch.zeros(
                (bsz, input_prefix_index.shape[1], flow_dim),
                device=device,
                dtype=graph_tokens.dtype,
            )
        suffix_flow_tensor = kwargs.get('input_suffix_flow')
        if suffix_flow_tensor is None:
            suffix_flow_tensor = torch.zeros(
                (bsz, input_suffix_index.shape[1], flow_dim),
                device=device,
                dtype=graph_tokens.dtype,
            )
        output_flow_gt = kwargs.get('output_flow_gt')
        if output_flow_gt is None:
            q_len = kwargs['output_gt_mask'].shape[1]
            output_flow_gt = torch.zeros(
                (bsz, q_len, flow_dim),
                device=device,
                dtype=graph_tokens.dtype,
            )

        if output_type == 'align':
            memory_tokens = graph_tokens.clone()
            flow_full = torch.zeros(
                (bsz, n_nodes, flow_dim),
                device=device,
                dtype=graph_tokens.dtype,
            )
            for b in range(bsz):
                p_idx = input_prefix_index[b].long()
                p_valid = (p_idx >= 0) & (p_idx < n_nodes)
                if p_valid.any():
                    flow_full[b, p_idx[p_valid]] = prefix_flow_tensor[b, p_valid].to(
                        flow_full.dtype
                    )
                s_idx = input_suffix_index[b].long()
                s_valid = (s_idx >= 0) & (s_idx < n_nodes)
                if s_valid.any():
                    flow_full[b, s_idx[s_valid]] = suffix_flow_tensor[b, s_valid].to(
                        flow_full.dtype
                    )

            memory_mask = (graph_atten_mask.abs().sum(dim=-1) > 0).to(
                graph_tokens.dtype
            )
            if input_middle_index is not None:
                for b, (should_mask, valid_mid) in enumerate(
                    zip(mask_spatial_flags, valid_mid_per_batch)
                ):
                    if valid_mid.numel() > 0:
                        flow_full[b, valid_mid] = 0.0
                        if should_mask:
                            memory_tokens[b, valid_mid] = 0.0
                            memory_mask[b, valid_mid] = 0.0

            memory_input = torch.cat([memory_tokens, flow_full], dim=2).to(
                self.st_to_llm.weight.dtype
            )
            memory = self.st_to_llm(memory_input)
            memory = memory * memory_mask.unsqueeze(-1).to(memory.dtype)
            output_gt_mask = kwargs['output_gt_mask']
            if self.config.disable_generator:
                q_len = int(output_gt_mask.shape[1])
                aligned_middle = torch.zeros(
                    (bsz, q_len, memory.shape[-1]),
                    device=device,
                    dtype=memory.dtype,
                )
                aligned_mask = torch.zeros(
                    (bsz, q_len),
                    device=device,
                    dtype=memory.dtype,
                )
                if input_middle_index is not None:
                    for b, (should_mask, valid_mid) in enumerate(
                        zip(mask_spatial_flags, valid_mid_per_batch)
                    ):
                        if (not should_mask) and valid_mid.numel() > 0:
                            n_use = min(int(valid_mid.numel()), q_len)
                            aligned_middle[b, :n_use] = memory[b, valid_mid[:n_use]]
                            aligned_mask[b, :n_use] = 1.0
                st_output, temporal_output, flow_output, node_scores = (
                    self._forward_direct_heads(
                        backbone_output=memory,
                        query_padding_mask=output_gt_mask,
                        key_padding_mask=memory_mask,
                        node_embeddings=raw_static_proj,
                        cand_index=kwargs.get('output_cand_index'),
                        aligned_middle=aligned_middle,
                        aligned_mask=aligned_mask,
                    )
                )
            else:
                st_output, temporal_output, flow_output, node_scores = self.omni_decoder(
                    backbone_output=memory,
                    query_padding_mask=output_gt_mask,
                    key_padding_mask=memory_mask,
                    node_embeddings=raw_static_proj,
                    cand_index=kwargs.get('output_cand_index'),
                )
            return STPreTrainOutput(
                sp_logits=st_output,
                sp_node_scores=node_scores,
                temporal_logits=temporal_output,
                flow_logits=flow_output,
                sp_ground_truth=kwargs.get('output_sp_gt'),
                temporal_ground_truth=kwargs.get(
                    'output_tm_gt', torch.zeros_like(temporal_output)
                ),
                flow_ground_truth=output_flow_gt,
                padding_loss_mask=output_gt_mask,
                loss_mask=loss_mask,
            )

        batch_indices = torch.arange(bsz, device=device).unsqueeze(1)
        safe_prefix_index = input_prefix_index.long().clamp(min=0, max=n_nodes - 1)
        safe_suffix_index = input_suffix_index.long().clamp(min=0, max=n_nodes - 1)
        prefix_static_tensor = graph_tokens[batch_indices, safe_prefix_index]
        suffix_static_tensor = graph_tokens[batch_indices, safe_suffix_index]

        prefix_tensor = torch.cat(
            [prefix_static_tensor, prefix_flow_tensor.to(graph_tokens.dtype)], dim=2
        )
        suffix_tensor = torch.cat(
            [suffix_static_tensor, suffix_flow_tensor.to(graph_tokens.dtype)], dim=2
        )

        st_dtype = self.st_to_llm.weight.dtype
        input_prefix_tensor = self.st_to_llm(prefix_tensor.to(st_dtype))
        input_suffix_tensor = self.st_to_llm(suffix_tensor.to(st_dtype))

        input_middle_tensor = None
        if input_middle_index is not None:
            safe_middle_index = input_middle_index.long().clamp(min=0, max=n_nodes - 1)
            middle_static_tensor = graph_tokens[batch_indices, safe_middle_index]
            middle_flow_tensor = torch.zeros(
                (bsz, input_middle_index.shape[1], flow_dim),
                device=device,
                dtype=graph_tokens.dtype,
            )
            middle_tensor = torch.cat([middle_static_tensor, middle_flow_tensor], dim=2)
            input_middle_tensor = self.st_to_llm(middle_tensor.to(st_dtype))

        input_text_tensor = self.model.embed_tokens(input_ids).clone()
        data_location = kwargs.get('data_location') or {}
        for name, tensor in (
            ('prefix', input_prefix_tensor),
            ('middle', input_middle_tensor),
            ('suffix', input_suffix_tensor),
        ):
            loc = data_location.get(name)
            if loc is None or tensor is None:
                continue
            loc_batches, start_indices, lengths = loc
            tensor = tensor.to(input_text_tensor.dtype)
            for k in range(len(lengths)):
                n = int(lengths[k])
                if n <= 0:
                    continue
                b = int(loc_batches[k])
                start = int(start_indices[k])
                input_text_tensor[b, start:start + n] = tensor[b, :n]

        if attention_mask is None:
            attention_mask = torch.ones(
                input_ids.shape, device=device, dtype=torch.float32
            )

        outputs: BaseModelOutputWithPast = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=None,
            inputs_embeds=input_text_tensor,
            use_cache=False,
        )

        hidden_states = outputs.last_hidden_state.float()
        output_gt_mask = kwargs['output_gt_mask']

        if self.config.disable_generator:
            q_len = int(output_gt_mask.shape[1])
            aligned_middle = torch.zeros(
                (bsz, q_len, hidden_states.shape[-1]),
                device=device,
                dtype=hidden_states.dtype,
            )
            aligned_mask = torch.zeros(
                (bsz, q_len),
                device=device,
                dtype=hidden_states.dtype,
            )
            mid_loc = data_location.get('middle')
            if mid_loc is not None:
                loc_batches, start_indices, lengths = mid_loc
                for k in range(len(lengths)):
                    b = int(loc_batches[k])
                    if (
                        mask_spatial_flags
                        and b < len(mask_spatial_flags)
                        and mask_spatial_flags[b]
                    ):
                        continue
                    n_use = min(int(lengths[k]), q_len)
                    if n_use <= 0:
                        continue
                    start = int(start_indices[k])
                    end = min(start + n_use, int(hidden_states.shape[1]))
                    span = end - start
                    if span > 0:
                        aligned_middle[b, :span] = hidden_states[b, start:end]
                        aligned_mask[b, :span] = 1.0
            st_output, temporal_output, flow_output, node_scores = (
                self._forward_direct_heads(
                    backbone_output=hidden_states,
                    query_padding_mask=output_gt_mask,
                    key_padding_mask=attention_mask,
                    node_embeddings=raw_static_proj,
                    cand_index=kwargs.get('output_cand_index'),
                    aligned_middle=aligned_middle,
                    aligned_mask=aligned_mask,
                )
            )
        else:
            st_output, temporal_output, flow_output, node_scores = self.omni_decoder(
                backbone_output=hidden_states,
                query_padding_mask=output_gt_mask,
                key_padding_mask=attention_mask,
                node_embeddings=raw_static_proj,
                cand_index=kwargs.get('output_cand_index'),
            )

        return STPreTrainOutput(
            sp_logits=st_output,
            sp_node_scores=node_scores,
            temporal_logits=temporal_output,
            flow_logits=flow_output,
            sp_ground_truth=kwargs.get('output_sp_gt'),
            temporal_ground_truth=kwargs.get(
                'output_tm_gt', torch.zeros_like(temporal_output)
            ),
            flow_ground_truth=output_flow_gt,
            padding_loss_mask=output_gt_mask,
            loss_mask=loss_mask,
        )


def get_model_tokenizer_st_omni(
    model_dir: str,
    model_info: ModelInfo,
    model_kwargs: Dict[str, Any],
    load_model: bool = True,
    **kwargs,
):
    st_config_keys = (
        'disable_fourier',
        'disable_category',
        'disable_st_tokenizer',
        'disable_generator',
        'tokenizer_num_layers',
        'decoder_num_layers',
    )
    st_config_kwargs: Dict[str, Any] = {}
    for key in st_config_keys:
        if key in kwargs:
            val = kwargs.pop(key)
            if val is not None:
                st_config_kwargs[key] = val

    qwen_model, tokenizer = get_model_tokenizer_with_flash_attn(
        model_dir=model_dir,
        model_info=model_info,
        model_kwargs=model_kwargs,
        load_model=load_model,
        **kwargs,
    )

    if not load_model:
        return qwen_model, tokenizer

    config = ST_Omni_Config.from_pretrained(model_dir, **st_config_kwargs)
    model = ST_Omni_Model(config)
    model.model = qwen_model.model
    del qwen_model
    return model, tokenizer


register_model(
    ModelMeta(
        model_type='st-omni-qwen',
        model_groups=[
            ModelGroup(
                models=[
                    Model('Qwen/Qwen3-0.6B-Base'),
                ]
            )
        ],
        template='st_omni_template',
        get_function=get_model_tokenizer_st_omni,
        architectures=['ST_Omni_Model'],
    ),
    exist_ok=True,
)
