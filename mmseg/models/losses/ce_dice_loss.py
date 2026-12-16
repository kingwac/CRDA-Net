# -*- coding: utf-8 -*-
"""Cross-entropy + foreground Dice loss for DACS/HRDA training."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import LOSSES


@LOSSES.register_module()
class CEDiceLoss(nn.Module):
    """Weighted CE + foreground Dice loss for binary segmentation."""

    def __init__(self,
                 ce_weight=0.6,
                 dice_weight=0.4,
                 dice_class=1,
                 ignore_index=255,
                 eps=1e-6,
                 loss_name='loss_ce_dice',
                 use_sigmoid=False,
                 use_mask=False,
                 reduction='mean',
                 loss_weight=1.0,
                 **kwargs):
        super().__init__()

        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.dice_class = int(dice_class)
        self.ignore_index = int(ignore_index)
        self.eps = float(eps)

        # MMSeg compatibility parameters
        self.use_sigmoid = use_sigmoid
        self.use_mask = use_mask
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

        self._loss_name = loss_name

    @property
    def loss_name(self):
        return self._loss_name

    @staticmethod
    def _prepare_pixel_weight(weight, target, valid_mask):
        if weight is None:
            return valid_mask

        if weight.dim() == 4 and weight.size(1) == 1:
            weight = weight.squeeze(1)

        if weight.shape != target.shape:
            raise ValueError(
                f'Pixel weight shape {tuple(weight.shape)} does not match '
                f'target shape {tuple(target.shape)}'
            )

        return weight.float() * valid_mask

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                ignore_index=None,
                **kwargs):

        if ignore_index is None:
            ignore_index = self.ignore_index

        target = target.long()

        valid_mask = (target != ignore_index).float()

        pixel_weight = self._prepare_pixel_weight(
            weight,
            target,
            valid_mask
        )

        # Cross Entropy Loss
        ce_map = F.cross_entropy(
            pred,
            target,
            ignore_index=ignore_index,
            reduction='none'
        )

        ce_den = pixel_weight.sum().clamp_min(self.eps)

        ce_loss = (ce_map * pixel_weight).sum() / ce_den

        # Foreground Dice Loss
        prob_fg = F.softmax(pred, dim=1)[:, self.dice_class]

        target_fg = (target == self.dice_class).float()

        intersection = (
            prob_fg *
            target_fg *
            pixel_weight
        ).sum()

        denominator = (
            (prob_fg * pixel_weight).sum()
            +
            (target_fg * pixel_weight).sum()
        )

        dice_loss = 1.0 - (
            (2.0 * intersection + self.eps)
            /
            (denominator + self.eps)
        )

        loss = (
            self.ce_weight * ce_loss
            +
            self.dice_weight * dice_loss
        )

        return loss * self.loss_weight