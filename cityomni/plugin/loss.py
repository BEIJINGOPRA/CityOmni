import torch
import torch.nn.functional as F
from swift.plugin.loss import register_loss_func


@register_loss_func('ST_Omni_Loss')
def ST_Omni_Regression_Loss(
    outputs,
    labels=None,
    num_items_in_batch=None,
    **loss_kwargs,
) -> torch.Tensor:
    sp_logits = outputs['sp_logits'].float()
    temporal_logits = outputs['temporal_logits'].float()
    flow_logits = outputs['flow_logits'].float()

    loss_mask = outputs['loss_mask'].float()
    sequence_length = sp_logits.shape[1]
    padding_loss_mask = outputs['padding_loss_mask'].float()
    if padding_loss_mask.ndim == 2:
        padding_loss_mask = padding_loss_mask.unsqueeze(dim=2)
    loss_mask_expanded = loss_mask.unsqueeze(1).expand(-1, sequence_length, -1)
    final_mask = padding_loss_mask * loss_mask_expanded

    sp_ground_truth = outputs['sp_ground_truth'].float()
    temporal_ground_truth = outputs.get('temporal_ground_truth')
    if (
        temporal_ground_truth is None
        or temporal_ground_truth.shape != temporal_logits.shape
    ):
        temporal_ground_truth = torch.zeros_like(temporal_logits)
    else:
        temporal_ground_truth = temporal_ground_truth.float()

    flow_ground_truth = outputs['flow_ground_truth'].float()
    if (
        flow_ground_truth.shape != flow_logits.shape
        and flow_ground_truth.ndim == 3
        and flow_ground_truth.shape[1] == flow_logits.shape[2]
    ):
        flow_ground_truth = flow_ground_truth.transpose(1, 2)

    sp_loss = F.smooth_l1_loss(sp_logits, sp_ground_truth, reduction='none')
    temporal_loss = F.smooth_l1_loss(
        temporal_logits, temporal_ground_truth, reduction='none'
    )
    flow_loss = F.smooth_l1_loss(flow_logits, flow_ground_truth, reduction='none')

    sp_loss = torch.mean(sp_loss, dim=2, keepdim=True)
    temporal_loss = torch.mean(temporal_loss, dim=2, keepdim=True)
    flow_loss = torch.mean(flow_loss, dim=2, keepdim=True)

    total_loss_map = torch.cat([sp_loss, temporal_loss, flow_loss], dim=2)
    masked_loss = total_loss_map * final_mask

    num_valid_elements = final_mask.sum()
    if num_valid_elements < 1e-5:
        return 0.0 * sp_logits.sum()
    return masked_loss.sum() / num_valid_elements
