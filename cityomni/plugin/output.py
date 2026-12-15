from dataclasses import dataclass
from typing import Optional

import torch
from transformers.utils import ModelOutput


@dataclass
class STPreTrainOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    sp_logits: Optional[torch.FloatTensor] = None
    temporal_logits: Optional[torch.FloatTensor] = None
    flow_logits: Optional[torch.FloatTensor] = None
    sp_node_scores: Optional[torch.FloatTensor] = None
    sp_loss: Optional[torch.FloatTensor] = None
    temporal_loss: Optional[torch.FloatTensor] = None
    flow_loss: Optional[torch.FloatTensor] = None
    sp_ground_truth: Optional[torch.FloatTensor] = None
    temporal_ground_truth: Optional[torch.FloatTensor] = None
    flow_ground_truth: Optional[torch.FloatTensor] = None
    padding_loss_mask: Optional[torch.FloatTensor] = None
    loss_mask: Optional[torch.FloatTensor] = None
