# Ultralytics YOLO, AGPL-3.0 license
"""Training-only, class-balanced and size-aware detection loss.

The Hungarian matcher, inference scores, one-to-one assignment and GIoU
definition are unchanged. No inference head or trainable parameter is added.
"""

import torch
import torch.nn.functional as F

from ultralytics.utils.metrics import bbox_iou
from .loss import RTDETRDetectionLoss


class FocusScaleLoss(RTDETRDetectionLoss):
    def __init__(self, nc=5, class_weights=None, relative_gain=0.25,
                 quality_floor=0.05, reference_size=640, **kwargs):
        super().__init__(nc=nc, **kwargs)
        weights = torch.ones(nc) if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        if weights.numel() != nc or not torch.isfinite(weights).all() or (weights < 1).any():
            raise ValueError('class_weights must contain one finite value >= 1 per class')
        self.register_buffer('focus_class_weights', weights.clamp(1.0, 1.6))
        self.relative_gain = float(relative_gain)
        self.quality_floor = float(quality_floor)
        self.reference_size = float(reference_size)

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):
        self._focus_record_next = True
        self.focus_stats = None
        return super().forward(preds, batch, dn_bboxes, dn_scores, dn_meta)

    def _get_loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                  masks=None, gt_mask=None, postfix='', match_indices=None, fg_occ=None):
        # Reuse the original assignment for normal, auxiliary and denoising losses.
        if match_indices is None:
            # Matching costs contain logarithms and 1e-8 epsilons. In FP16 the
            # epsilon may round to zero, and the inherited matcher then replaces
            # infinite costs by zero. Compute the same cost/assignment in FP32.
            match_indices = self.matcher(pred_bboxes.float(), pred_scores.float(), gt_bboxes.float(), gt_cls, gt_groups,
                                         masks=masks, gt_mask=gt_mask)
        idx, gt_idx = self._get_index(match_indices)
        assigned_pred, assigned_gt = pred_bboxes[idx], gt_bboxes[gt_idx]
        if not len(assigned_gt):
            return super()._get_loss(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups,
                                     masks, gt_mask, postfix, match_indices, fg_occ)
        bs, nq = pred_scores.shape[:2]
        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]
        one_hot = F.one_hot(targets, self.nc + 1)[..., :self.nc].float()
        quality = pred_scores.new_zeros((bs, nq), dtype=torch.float32)
        if len(assigned_gt):
            iou = bbox_iou(assigned_pred.detach().float(), assigned_gt.float(), xywh=True).squeeze(-1).clamp(0, 1)
            # A tiny non-overlapping matched positive otherwise has exactly zero
            # positive VFL weight. A bounded floor restores its learning signal.
            # The target remains monotone in IoU and approaches 1 for accurate boxes.
            side = assigned_gt[:, 2:].float().clamp_min(1e-6).prod(-1).sqrt()
            small_focus = (16.0 / self.reference_size) / (side + 16.0 / self.reference_size)
            floor = self.quality_floor * small_focus
            quality[idx] = iou * (1.0 - floor) + floor
        quality = quality[..., None] * one_hot
        if self.focus_class_weights.device != pred_scores.device:
            self.focus_class_weights = self.focus_class_weights.to(pred_scores.device)
        positive_weight = self.focus_class_weights.view(1, 1, -1)
        # Keep VFL's differentiable negative focal modulation. Only the IoU target
        # and class statistics are detached, not the predicted class probability.
        weight = 0.75 * pred_scores.float().sigmoid().pow(2) * (1.0 - one_hot) + quality * positive_weight
        loss_class = (F.binary_cross_entropy_with_logits(pred_scores.float(), quality, reduction='none') * weight)
        loss_class = loss_class.sum() / max(len(assigned_gt), 1) * self.loss_gain['class']
        losses = {f'loss_class{postfix}': loss_class}
        losses.update(self._get_loss_bbox(assigned_pred.float(), assigned_gt.float(), postfix))
        denominator = assigned_gt[:, 2:].detach().float().clamp_min(4.0 / self.reference_size).repeat(1, 2)
        relative_error = (assigned_pred.float() - assigned_gt.float()) / denominator
        relative = F.smooth_l1_loss(relative_error, torch.zeros_like(relative_error), reduction='none').mean(-1)
        # Merge into bbox so the unchanged parent auxiliary/DN aggregators retain
        # this term at every supervised layer; base L1 and GIoU are not removed.
        relative_loss = (relative * small_focus.detach()).mean() * self.relative_gain
        losses[f'loss_bbox{postfix}'] = losses[f'loss_bbox{postfix}'] + relative_loss
        if postfix == '' and getattr(self, '_focus_record_next', False):
            self.focus_stats = torch.stack(((iou <= 1e-6).float().mean(),
                                            small_focus.mean(), relative_loss.detach())).detach()
            self._focus_record_next = False
        return losses
