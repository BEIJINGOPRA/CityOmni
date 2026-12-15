from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from swift.llm.template.base import Template
from swift.llm.template.register import register_template
from swift.llm.template.template.qwen import QwenTemplateMeta
from swift.llm.template.template_inputs import StdTemplateInputs


@dataclass
class ST_StdTemplateInputs(StdTemplateInputs):
    geo_features: dict = None
    attention_masks: dict = None
    llm_input_content: dict = None
    llm_data_mask: dict = None
    temporal_features: dict = None
    data_type: str = ''
    llm_output_content: dict = None
    extra_fields: dict = None

    def __init__(self, std_inputs, extra_kwargs):
        super().__init__(std_inputs.messages)
        self.geo_features = extra_kwargs.get('geo_features')
        self.attention_masks = extra_kwargs.get('attention_masks')
        self.llm_input_content = extra_kwargs.get('llm_input_content')
        self.llm_data_mask = extra_kwargs.get('llm_data_mask')
        self.temporal_features = extra_kwargs.get('temporal_features')
        self.data_type = extra_kwargs.get('data_type')
        self.llm_output_content = extra_kwargs.get('llm_output_content')

    def set_extra_fields(self, extra_fields):
        self.extra_fields = extra_fields
        self.geo_features = None
        self.attention_masks = None
        self.llm_input_content = None
        self.llm_data_mask = None
        self.temporal_features = None
        self.data_type = None
        self.llm_output_content = None


class ST_PretrainTemplate(Template):
    use_instruction: bool = False
    static_feature_dim: int = 134

    INSTRUCTIONS = {
        'flow': (
            'The following graph tokens describe traffic regions. '
            'Predict the masked future traffic flow. '
        ),
        'traj': (
            'The following graph tokens describe trajectory points. '
            'Predict the masked next locations. '
        ),
        'poi': (
            'The following graph tokens describe POI check-ins. '
            'Predict the masked POI locations. '
        ),
    }

    def set_special_token_ids(self, token2ids):
        self.ST_Start = token2ids['<|ST_Start|>']
        self.ST_end = token2ids['<|ST_End|>']
        self.flow_mask_start = token2ids['<|flow_mask_start|>']
        self.flow_mask_end = token2ids['<|flow_mask_end|>']
        self.time_mask_start = token2ids['<|time_mask_start|>']
        self.time_mask_end = token2ids['<|time_mask_end|>']
        self.sp_mask_start = token2ids['<|sp_mask|>']
        self.st_pad = token2ids['<|ST_pad|>']

    def get_geo_tensor(self, geo_features):
        coords_feature = geo_features['coords_feature']
        coords_shape = geo_features['coords_shape']
        coords_tensor = np.frombuffer(coords_feature, dtype=np.float32).reshape(coords_shape)
        coords_tensor = torch.from_numpy(coords_tensor.copy())

        geo_feature = geo_features['geo_feature']
        geo_shape = geo_features['geo_shape']
        geo_tensor = np.frombuffer(geo_feature, dtype=np.float32).reshape(geo_shape)
        geo_tensor = torch.from_numpy(geo_tensor.copy())

        structure_feature = geo_features['structure_feature']
        structure_shape = geo_features['structure_shape']
        structure_tensor = np.frombuffer(structure_feature, dtype=np.float32).reshape(
            structure_shape
        )
        structure_tensor = torch.from_numpy(structure_tensor.copy())

        out = torch.cat([coords_tensor, geo_tensor, structure_tensor], dim=-1)
        target_dim = int(self.static_feature_dim)
        if target_dim > 0:
            cur_dim = int(out.shape[-1])
            if cur_dim < target_dim:
                pad_shape = list(out.shape[:-1]) + [target_dim - cur_dim]
                pad_tensor = torch.zeros(pad_shape, dtype=out.dtype, device=out.device)
                out = torch.cat([out, pad_tensor], dim=-1)
            elif cur_dim > target_dim:
                out = out[..., :target_dim].contiguous()
        return out

    def get_input_index_tensor(self, llm_input_content):
        input_prefix = llm_input_content['input_prefix']
        input_prefix_shape = llm_input_content['input_prefix_shape']
        input_prefix_tensor = np.frombuffer(input_prefix, dtype=np.int32).reshape(
            input_prefix_shape
        )
        input_prefix_tensor = torch.from_numpy(input_prefix_tensor.copy())

        input_middle = llm_input_content['input_middle']
        input_middle_shape = llm_input_content['input_middle_shape']
        input_middle_tensor = np.frombuffer(input_middle, dtype=np.int32).reshape(
            input_middle_shape
        )
        input_middle_tensor = torch.from_numpy(input_middle_tensor.copy())

        input_suffix = llm_input_content['input_suffix']
        input_suffix_shape = llm_input_content['input_suffix_shape']
        input_suffix_tensor = np.frombuffer(input_suffix, dtype=np.int32).reshape(
            input_suffix_shape
        )
        input_suffix_tensor = torch.from_numpy(input_suffix_tensor.copy())

        return input_prefix_tensor, input_middle_tensor, input_suffix_tensor

    def get_output_gt_tensor(self, llm_output_content):
        output_sp_gt = llm_output_content['output_sp_gt']
        output_sp_gt_shape = llm_output_content['output_sp_gt_shape']
        output_sp_gt_tensor = np.frombuffer(output_sp_gt, dtype=np.float32).reshape(
            output_sp_gt_shape
        )
        output_sp_gt_tensor = torch.from_numpy(output_sp_gt_tensor.copy())

        if llm_output_content.get('output_flow_gt') is not None:
            output_flow_gt = llm_output_content['output_flow_gt']
            output_flow_gt_shape = llm_output_content['output_flow_gt_shape']
            output_flow_gt_tensor = np.frombuffer(output_flow_gt, dtype=np.float32).reshape(
                output_flow_gt_shape
            )
            output_flow_gt_tensor = torch.from_numpy(output_flow_gt_tensor.copy())
            return output_sp_gt_tensor, output_flow_gt_tensor.T

        return output_sp_gt_tensor, None

    def get_cand_index_tensor(self, llm_output_content):
        if llm_output_content.get('output_cand_index') is None:
            return None
        cand_bytes = llm_output_content['output_cand_index']
        shape = llm_output_content['output_cand_index_shape']
        arr = np.frombuffer(cand_bytes, dtype=np.int32).reshape(shape).copy()
        return torch.from_numpy(arr)

    def get_input_temporal_tensor(self, temporal_features):
        input_timestamp = temporal_features['input_timestamp']
        if temporal_features.get('input_prefix_flow') is not None:
            input_prefix_flow = temporal_features['input_prefix_flow']
            input_prefix_flow_shape = temporal_features['input_prefix_flow_shape']
            input_prefix_flow_tensor = np.frombuffer(
                input_prefix_flow, dtype=np.float32
            ).reshape(input_prefix_flow_shape)
            input_prefix_flow_tensor = torch.from_numpy(input_prefix_flow_tensor.copy())

            input_suffix_flow = temporal_features['input_suffix_flow']
            input_suffix_flow_shape = temporal_features['input_suffix_flow_shape']
            input_suffix_flow_tensor = np.frombuffer(
                input_suffix_flow, dtype=np.float32
            ).reshape(input_suffix_flow_shape)
            input_suffix_flow_tensor = torch.from_numpy(input_suffix_flow_tensor.copy())

            return input_timestamp, input_prefix_flow_tensor.T, input_suffix_flow_tensor.T

        return input_timestamp, None, None

    def get_atten_mask_tensor(self, attention_masks):
        spd_bias = attention_masks['spd_bias']
        spd_bias_shape = attention_masks['spd_bias_shape']
        spd_bias_tensor = np.frombuffer(spd_bias, dtype=np.float32).reshape(spd_bias_shape)
        spd_bias_tensor = torch.from_numpy(spd_bias_tensor.copy())

        atten_mask = attention_masks['atten_mask']
        atten_mask_shape = attention_masks['atten_mask_shape']
        atten_mask_tensor = np.frombuffer(atten_mask, dtype=np.float32).reshape(
            atten_mask_shape
        )
        atten_mask_tensor = torch.from_numpy(atten_mask_tensor.copy())

        return spd_bias_tensor, atten_mask_tensor

    def tag_llm_input(self, extra_fields, data_type):
        if data_type not in ('flow', 'traj', 'poi'):
            raise ValueError(f'unknown data_type: {data_type}')
        prefix_content = ['<|ST_pad|>']
        suffix_content = ['<|ST_pad|>']
        if extra_fields['loss_mask'][0] == 1:
            middle_content = [
                '<|flow_mask_start|>',
                '<|time_mask_start|>',
                '<|sp_mask|>',
                '<|time_mask_end|>',
                '<|flow_mask_end|>',
            ]
        else:
            middle_content = [
                '<|flow_mask_start|>',
                '<|ST_pad|>',
                '<|flow_mask_end|>',
            ]
        user_content = (
            ['<|ST_Start|>']
            + prefix_content
            + middle_content
            + suffix_content
            + ['<|ST_End|>']
        )
        if self.use_instruction:
            user_content = [self.INSTRUCTIONS[data_type]] + user_content
        return ''.join(user_content)

    def _preprocess_inputs(self, inputs):
        extra_fields = {}

        static_tensor = self.get_geo_tensor(inputs.geo_features)
        input_timestamp, input_prefix_flow_tensor, input_suffix_flow_tensor = (
            self.get_input_temporal_tensor(inputs.temporal_features)
        )
        extra_fields['static_tensor'] = static_tensor
        extra_fields['input_timestamp'] = input_timestamp
        extra_fields['input_prefix_flow_tensor'] = input_prefix_flow_tensor
        extra_fields['input_suffix_flow_tensor'] = input_suffix_flow_tensor

        input_prefix_tensor, input_middle_tensor, input_suffix_tensor = (
            self.get_input_index_tensor(inputs.llm_input_content)
        )
        output_sp_gt_tensor, output_flow_gt_tensor = self.get_output_gt_tensor(
            inputs.llm_output_content
        )
        extra_fields['output_cand_index'] = self.get_cand_index_tensor(
            inputs.llm_output_content
        )
        extra_fields['input_prefix_tensor'] = input_prefix_tensor
        extra_fields['input_middle_tensor'] = input_middle_tensor
        extra_fields['input_suffix_tensor'] = input_suffix_tensor
        extra_fields['output_sp_gt_tensor'] = output_sp_gt_tensor
        extra_fields['output_flow_gt_tensor'] = output_flow_gt_tensor

        spd_bias_tensor, atten_mask_tensor = self.get_atten_mask_tensor(
            inputs.attention_masks
        )
        extra_fields['spd_bias_tensor'] = spd_bias_tensor
        extra_fields['atten_mask_tensor'] = atten_mask_tensor

        extra_fields['loss_mask'] = inputs.llm_data_mask['loss_mask']
        data_type = inputs.data_type
        extra_fields['data_type'] = data_type

        inputs.messages[0]['content'] = self.tag_llm_input(extra_fields, data_type)
        inputs.set_extra_fields(extra_fields)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        extra_fields = inputs.extra_fields
        encoded = super()._encode(inputs)
        encoded.update(extra_fields)
        return encoded

    def _data_collator(
        self,
        batch: List[Dict[str, Any]],
        *,
        padding_to: Optional[int] = None,
    ) -> Dict[str, Any]:
        static_tensor_list = []
        atten_mask_tensor_list = []
        spd_bias_tensor_list = []
        input_prefix_flow_list = []
        input_suffix_flow_list = []
        output_sp_gt_tensor_list = []
        output_flow_gt_tensor_list = []
        input_prefix_tensor_list = []
        input_middle_tensor_list = []
        input_suffix_tensor_list = []
        loss_mask = []

        flow_dim = 12
        for sample in batch:
            for key in (
                'input_prefix_flow_tensor',
                'input_suffix_flow_tensor',
                'output_flow_gt_tensor',
            ):
                flow_tensor = sample.get(key)
                if flow_tensor is not None:
                    flow_dim = int(flow_tensor.shape[-1])
                    break
            else:
                continue
            break

        for sample in batch:
            static_tensor_list.append(sample['static_tensor'])
            atten_mask_tensor_list.append(sample['atten_mask_tensor'])
            spd_bias_tensor_list.append(sample['spd_bias_tensor'])

            prefix_idx = sample['input_prefix_tensor']
            middle_idx = sample['input_middle_tensor']
            suffix_idx = sample['input_suffix_tensor']
            input_prefix_tensor_list.append(prefix_idx)
            input_middle_tensor_list.append(middle_idx)
            input_suffix_tensor_list.append(suffix_idx)

            prefix_flow = sample.get('input_prefix_flow_tensor')
            if prefix_flow is None:
                prefix_flow = torch.zeros(
                    (int(prefix_idx.shape[0]), flow_dim), dtype=torch.float32
                )
            suffix_flow = sample.get('input_suffix_flow_tensor')
            if suffix_flow is None:
                suffix_flow = torch.zeros(
                    (int(suffix_idx.shape[0]), flow_dim), dtype=torch.float32
                )
            output_flow = sample.get('output_flow_gt_tensor')
            if output_flow is None:
                output_flow = torch.zeros(
                    (int(middle_idx.shape[0]), flow_dim), dtype=torch.float32
                )
            input_prefix_flow_list.append(prefix_flow)
            input_suffix_flow_list.append(suffix_flow)
            output_flow_gt_tensor_list.append(output_flow)

            output_sp_gt_tensor_list.append(sample['output_sp_gt_tensor'])
            loss_mask.append(sample['loss_mask'])

        padding_static_tensor = torch.nn.utils.rnn.pad_sequence(
            static_tensor_list, batch_first=True, padding_value=0.0
        )
        bsz, max_nodes = padding_static_tensor.shape[0], padding_static_tensor.shape[1]
        padding_atten_mask = torch.zeros((bsz, max_nodes, max_nodes), dtype=torch.float32)
        padding_spd_bias = torch.full((bsz, max_nodes, max_nodes), 100, dtype=torch.long)
        for index, (atten_mask_item, spd_bias_item) in enumerate(
            zip(atten_mask_tensor_list, spd_bias_tensor_list)
        ):
            r, c = atten_mask_item.shape[0], atten_mask_item.shape[1]
            padding_atten_mask[index, :r, :c] = atten_mask_item.float()
            padding_spd_bias[index, :r, :c] = spd_bias_item.long()

        padding_input_prefix_flow = torch.nn.utils.rnn.pad_sequence(
            input_prefix_flow_list, batch_first=True, padding_value=0.0
        )
        padding_input_suffix_flow = torch.nn.utils.rnn.pad_sequence(
            input_suffix_flow_list, batch_first=True, padding_value=0.0
        )
        padding_output_flow_gt = torch.nn.utils.rnn.pad_sequence(
            output_flow_gt_tensor_list, batch_first=True, padding_value=0.0
        )

        padding_output_sp_gt = torch.nn.utils.rnn.pad_sequence(
            output_sp_gt_tensor_list, batch_first=True, padding_value=0.0
        )
        cand_items = [sample.get('output_cand_index') for sample in batch]
        padding_output_cand_index = None
        if any(item is not None for item in cand_items):
            max_q = padding_output_sp_gt.shape[1]
            max_c = max(int(item.shape[1]) for item in cand_items if item is not None)
            padding_output_cand_index = torch.full((bsz, max_q, max_c), -1, dtype=torch.long)
            for index, item in enumerate(cand_items):
                if item is not None:
                    padding_output_cand_index[
                        index, :item.shape[0], :item.shape[1]
                    ] = item.long()

        output_mask_length = torch.tensor([len(item) for item in output_sp_gt_tensor_list])
        output_gt_mask = (
            torch.arange(padding_output_sp_gt.shape[1]) < output_mask_length.unsqueeze(1)
        ).float()

        padding_input_prefix_index = torch.nn.utils.rnn.pad_sequence(
            input_prefix_tensor_list, batch_first=True, padding_value=-1
        )
        padding_input_suffix_index = torch.nn.utils.rnn.pad_sequence(
            input_suffix_tensor_list, batch_first=True, padding_value=-1
        )
        padding_input_middle_index = torch.nn.utils.rnn.pad_sequence(
            input_middle_tensor_list, batch_first=True, padding_value=-1
        )

        text_batch = []
        prefix_data_index = []
        middle_data_index = []
        suffix_data_index = []
        for index, sample in enumerate(batch):
            n_prefix = int(sample['input_prefix_tensor'].shape[0])
            n_middle = int(sample['input_middle_tensor'].shape[0])
            n_suffix = int(sample['input_suffix_tensor'].shape[0])
            ids = list(sample['input_ids'])
            st_locations = [i for i, tok in enumerate(ids) if tok == self.st_pad]
            if len(st_locations) < 2:
                raise ValueError(
                    f'expected >=2 <|ST_pad|> tokens, got {len(st_locations)}'
                )

            prefix_location = st_locations[0]
            prefix_data = [self.st_pad] * n_prefix
            prefix_data_index.append([index, prefix_location, n_prefix])

            if sample['loss_mask'][0] == 1:
                suffix_location = st_locations[1]
                suffix_data = [self.st_pad] * n_suffix
                new_input_ids = (
                    ids[:prefix_location]
                    + prefix_data
                    + ids[prefix_location + 1:suffix_location]
                    + suffix_data
                    + ids[suffix_location + 1:]
                )
                suffix_start = suffix_location - 1 + n_prefix
                suffix_data_index.append([index, suffix_start, n_suffix])
            else:
                middle_location = st_locations[1]
                suffix_location = st_locations[2]
                middle_data = [self.st_pad] * n_middle
                suffix_data = [self.st_pad] * n_suffix
                new_input_ids = (
                    ids[:prefix_location]
                    + prefix_data
                    + ids[prefix_location + 1:middle_location]
                    + middle_data
                    + ids[middle_location + 1:suffix_location]
                    + suffix_data
                    + ids[suffix_location + 1:]
                )
                middle_start = middle_location - 1 + n_prefix
                middle_data_index.append([index, middle_start, n_middle])
                suffix_start = suffix_location - 2 + n_prefix + n_middle
                suffix_data_index.append([index, suffix_start, n_suffix])

            new_labels = [-100] * len(new_input_ids)
            text_item = {
                'input_ids': new_input_ids,
                'labels': new_labels,
            }
            if 'messages' in sample:
                text_item['messages'] = sample['messages']
            text_batch.append(text_item)

        res = super()._data_collator(text_batch, padding_to=padding_to)
        effective_padding_side = self.padding_side if self.is_training else 'left'
        if effective_padding_side == 'left':
            padded_len = int(res['input_ids'].shape[1])
            seq_lens = [len(item['input_ids']) for item in text_batch]
            for loc_list in (prefix_data_index, middle_data_index, suffix_data_index):
                for entry in loc_list:
                    entry[1] += padded_len - seq_lens[entry[0]]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        res['attention_mask'] = (res['input_ids'] != pad_id).float()

        res['static_tensor'] = padding_static_tensor
        res['atten_mask'] = padding_atten_mask
        res['spd_bias'] = padding_spd_bias

        res['input_prefix_flow'] = padding_input_prefix_flow
        res['input_suffix_flow'] = padding_input_suffix_flow
        res['output_flow_gt'] = padding_output_flow_gt

        res['output_sp_gt'] = padding_output_sp_gt
        res['output_gt_mask'] = output_gt_mask

        res['input_prefix_index'] = padding_input_prefix_index
        res['input_suffix_index'] = padding_input_suffix_index
        res['input_middle_index'] = padding_input_middle_index
        res['data_location'] = {
            'prefix': self.get_insert_location(prefix_data_index),
            'suffix': self.get_insert_location(suffix_data_index),
        }
        if len(middle_data_index) > 0:
            res['data_location']['middle'] = self.get_insert_location(middle_data_index)

        res['loss_mask'] = torch.tensor(loss_mask)
        data_types = [s['data_type'] for s in batch]
        res['data_types'] = data_types
        unique_types = set(data_types)
        res['data_type'] = data_types[0] if len(unique_types) == 1 else 'mixed'
        if padding_output_cand_index is not None:
            res['output_cand_index'] = padding_output_cand_index

        return res

    def get_insert_location(self, location_list):
        if not location_list:
            return None
        location_tensor = torch.tensor(location_list, dtype=torch.long)
        batch_indexs = location_tensor[:, 0]
        start_indexs = location_tensor[:, 1]
        lengths = location_tensor[:, 2]
        return batch_indexs, start_indexs, lengths

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_training or 'input_ids' not in inputs:
            return inputs
        input_ids = inputs['input_ids']
        base_model = self.get_base_model(model)
        if hasattr(base_model.model, 'embed_tokens'):
            inputs_embeds = base_model.model.embed_tokens(input_ids)
        else:
            inputs_embeds = base_model.model.language_model.embed_tokens(input_ids)
        out = dict(inputs)
        out['inputs_embeds'] = inputs_embeds
        return out


def register_pretrain_template(
    template_type: str = 'st_omni_template',
    use_instruction: bool = False,
    static_feature_dim: int = 134,
    exist_ok: bool = True,
):
    if use_instruction or int(static_feature_dim) != ST_PretrainTemplate.static_feature_dim:
        class _ConfiguredSTPretrainTemplate(ST_PretrainTemplate):
            pass

        _ConfiguredSTPretrainTemplate.use_instruction = bool(use_instruction)
        _ConfiguredSTPretrainTemplate.static_feature_dim = int(static_feature_dim)
        template_cls = _ConfiguredSTPretrainTemplate
    else:
        template_cls = ST_PretrainTemplate

    register_template(
        QwenTemplateMeta(template_type, template_cls=template_cls),
        exist_ok=exist_ok,
    )
