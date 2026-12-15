import json
from typing import Any, Dict


class ST_TokenizerConfig:
    model_type = 'ST_tokenizer'

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 512,
        ffn_dim: int = 2048,
        output_dim: int = 768,
        num_layers: int = 8,
        num_attention_heads: int = 4,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        activation_function: str = 'gelu',
        max_path_distance: int = 8,
        **kwargs,
    ):
        additional_kwargs = kwargs.pop('additional_kwargs', None)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.attention_dropout = attention_dropout
        self.ffn_dropout = ffn_dropout
        self.activation_function = activation_function
        self.max_path_distance = max_path_distance
        if isinstance(additional_kwargs, dict):
            merged = dict(additional_kwargs)
            merged.update(kwargs)
            self.additional_kwargs = merged
        else:
            self.additional_kwargs = kwargs

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def __str__(self) -> str:
        return self.__repr__()
