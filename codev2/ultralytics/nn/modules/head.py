# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Model head modules."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, make_anchors

from .block import DFL, Proto
from .conv import Conv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .utils import bias_init_with_prob, linear_init_

__all__ = 'Detect', 'Segment', 'Pose', 'Classify', 'RTDETRDecoder'


class Detect(nn.Module):
    """YOLOv8 Detect head for detection models."""
    dynamic = False  # force grid reconstruction
    export = False  # export mode
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init

    def __init__(self, nc=80, ch=()):
        """Initializes the YOLOv8 detection layer with specified number of classes and channels."""
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        shape = x[0].shape  # BCHW
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:
            return x
        elif self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.export and self.format in ('saved_model', 'pb', 'tflite', 'edgetpu', 'tfjs'):  # avoid TF FlexSplitV ops
            box = x_cat[:, :self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4:]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides

        if self.export and self.format in ('tflite', 'edgetpu'):
            # Normalize xywh with image size to mitigate quantization error of TFLite integer models as done in YOLOv5:
            # https://github.com/ultralytics/yolov5/blob/0c8de3fca4a702f8ff5c435e67f378d1fce70243/models/tf.py#L307-L309
            # See this PR for details: https://github.com/ultralytics/ultralytics/pull/1695
            img_h = shape[2] * self.stride[0]
            img_w = shape[3] * self.stride[0]
            img_size = torch.tensor([img_w, img_h, img_w, img_h], device=dbox.device).reshape(1, 4, 1)
            dbox /= img_size

        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[:m.nc] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)


class Segment(Detect):
    """YOLOv8 Segment head for segmentation models."""

    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        """Initialize the YOLO model attributes such as the number of masks, prototypes, and the convolution layers."""
        super().__init__(nc, ch)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        self.proto = Proto(ch[0], self.npr, self.nm)  # protos
        self.detect = Detect.forward

        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch)

    def forward(self, x):
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        p = self.proto(x[0])  # mask protos
        bs = p.shape[0]  # batch size

        mc = torch.cat([self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)  # mask coefficients
        x = self.detect(self, x)
        if self.training:
            return x, mc, p
        return (torch.cat([x, mc], 1), p) if self.export else (torch.cat([x[0], mc], 1), (x[1], mc, p))


class Pose(Detect):
    """YOLOv8 Pose head for keypoints models."""

    def __init__(self, nc=80, kpt_shape=(17, 3), ch=()):
        """Initialize YOLO network with default parameters and Convolutional Layers."""
        super().__init__(nc, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total
        self.detect = Detect.forward

        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)

    def forward(self, x):
        """Perform forward pass through YOLO model and return predictions."""
        bs = x[0].shape[0]  # batch size
        kpt = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)  # (bs, 17*3, h*w)
        x = self.detect(self, x)
        if self.training:
            return x, kpt
        pred_kpt = self.kpts_decode(bs, kpt)
        return torch.cat([x, pred_kpt], 1) if self.export else (torch.cat([x[0], pred_kpt], 1), (x[1], kpt))

    def kpts_decode(self, bs, kpts):
        """Decodes keypoints."""
        ndim = self.kpt_shape[1]
        if self.export:  # required for TFLite export to avoid 'PLACEHOLDER_FOR_GREATER_OP_CODES' bug
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                y[:, 2::3].sigmoid_()  # inplace sigmoid
            y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
            return y


class Classify(nn.Module):
    """YOLOv8 classification head, i.e. x(b,c1,20,20) to x(b,c2)."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        """Initializes YOLOv8 classification head with specified input and output channels, kernel size, stride,
        padding, and groups.
        """
        super().__init__()
        c_ = 1280  # efficientnet_b0 size
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)  # to x(b,c_,1,1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)  # to x(b,c2)

    def forward(self, x):
        """Performs a forward pass of the YOLO model on input image data."""
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        return x if self.training else x.softmax(1)


class SharedScaleDetailCompensation(nn.Module):
    """Shared, channel-aligned detail mapping for P3->P4 and P4->P5 residuals."""

    def __init__(self, dim=256, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        # Each output channel learns only how to combine its own std/dx/dy.
        # This preserves channel semantics and costs 3*dim weights instead of a
        # large dense high-channel projection.
        self.stat_fuse = nn.Conv2d(3 * dim, dim, 1, groups=dim, bias=False)
        self.norm = nn.GroupNorm(32 if dim % 32 == 0 else 1, dim)
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(dim, dim, 1, groups=dim, bias=False)
        constant_(self.out_proj.weight, 0.)  # exact baseline behaviour at initialization

    def descriptor(self, source, target_size):
        """Return per-channel std, horizontal |diff| and vertical |diff| for aligned 2x2 cells."""
        if source.ndim != 4 or source.shape[1] != self.dim:
            raise ValueError(f'detail source must be [B,{self.dim},H,W], got {tuple(source.shape)}')
        stat_source = source.float() if source.dtype in (torch.float16, torch.bfloat16) else source
        pad_h, pad_w = stat_source.shape[-2] % 2, stat_source.shape[-1] % 2
        if pad_h or pad_w:
            stat_source = F.pad(stat_source, (0, pad_w, 0, pad_h), mode='replicate')
        x00 = stat_source[..., 0::2, 0::2]
        x01 = stat_source[..., 0::2, 1::2]
        x10 = stat_source[..., 1::2, 0::2]
        x11 = stat_source[..., 1::2, 1::2]
        mean = (x00 + x01 + x10 + x11) * 0.25
        variance = ((x00 - mean).square() + (x01 - mean).square() +
                    (x10 - mean).square() + (x11 - mean).square()) * 0.25
        std = (variance + self.eps).sqrt()
        diff_x = ((x00 - x01).abs() + (x10 - x11).abs()) * 0.5
        diff_y = ((x00 - x10).abs() + (x01 - x11).abs()) * 0.5
        # Interleave [std_c, dx_c, dy_c] so groups=dim maps the three
        # statistics belonging to the same semantic channel.
        detail = torch.stack((std, diff_x, diff_y), dim=2).flatten(1, 2)
        if detail.shape[-2:] != tuple(target_size):
            detail = F.interpolate(detail, size=target_size, mode='bilinear', align_corners=False)
        return detail.to(dtype=source.dtype)

    def forward(self, source, target, prior_weight):
        if target.ndim != 4 or target.shape[1] != self.dim:
            raise ValueError(f'detail target must be [B,{self.dim},H,W], got {tuple(target.shape)}')
        if prior_weight.shape != (target.shape[0], 1, target.shape[2], target.shape[3]):
            raise ValueError(
                f'prior weight must be [B,1,{target.shape[2]},{target.shape[3]}], '
                f'got {tuple(prior_weight.shape)}')
        detail = self.descriptor(source, target.shape[-2:])
        residual = self.out_proj(self.act(self.norm(self.stat_fuse(detail))))
        return target + residual * prior_weight.to(device=target.device, dtype=target.dtype)


class RTDETRDecoder(nn.Module):
    """
    Real-Time Deformable Transformer Decoder (RTDETRDecoder) module for object detection.

    This decoder module utilizes Transformer architecture along with deformable convolutions to predict bounding boxes
    and class labels for objects in an image. It integrates features from multiple layers and runs through a series of
    Transformer decoder layers to output the final predictions.
    """
    export = False  # export mode

    def __init__(
            self,
            nc=80,
            ch=(512, 1024, 2048),
            hd=256,  # hidden dim
            nq=300,  # num queries
            ndp=4,  # num decoder points
            nh=8,  # num head
            ndl=6,  # num decoder layers
            d_ffn=1024,  # dim of feedforward
            eval_idx=-1,
            dropout=0.,
            act=nn.ReLU(),
            # Training args
            nd=100,  # num denoising
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            learnt_init_query=False,
            prior_memory=False,
            detail_compensation=False,
            value_projection='independent'):
        """
        Initializes the RTDETRDecoder module with the given parameters.

        Args:
            nc (int): Number of classes. Default is 80.
            ch (tuple): Channels in the backbone feature maps. Default is (512, 1024, 2048).
            hd (int): Dimension of hidden layers. Default is 256.
            nq (int): Number of query points. Default is 300.
            ndp (int): Number of decoder points. Default is 4.
            nh (int): Number of heads in multi-head attention. Default is 8.
            ndl (int): Number of decoder layers. Default is 6.
            d_ffn (int): Dimension of the feed-forward networks. Default is 1024.
            dropout (float): Dropout rate. Default is 0.
            act (nn.Module): Activation function. Default is nn.ReLU.
            eval_idx (int): Evaluation index. Default is -1.
            nd (int): Number of denoising. Default is 100.
            label_noise_ratio (float): Label noise ratio. Default is 0.5.
            box_noise_scale (float): Box noise scale. Default is 1.0.
            learnt_init_query (bool): Whether to learn initial query embeddings. Default is False.
        """
        super().__init__()
        if isinstance(act, str):
            act_name = act.strip()
            if act_name in {'nn.ReLU', 'nn.ReLU()', 'ReLU', 'ReLU()'}:
                act = nn.ReLU()
            else:
                raise TypeError(f'Unsupported decoder activation: {act!r}')
        elif isinstance(act, type) and issubclass(act, nn.Module):
            act = act()
        if not callable(act):
            raise TypeError(f'Decoder activation must be callable, got {type(act).__name__}')
        self.hidden_dim = hd
        self.nhead = nh
        self.nl = len(ch)  # num level
        self.nc = nc
        self.num_queries = nq
        self.num_decoder_layers = ndl
        self.prior_memory = bool(prior_memory)
        self.detail_enabled = bool(detail_compensation)
        self.dense_fallback_ratio = 0.65  # compact only when >=35% memory is removed (batch=1 latency guard)

        # Backbone feature projection
        self.input_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(x, hd, 1, bias=False), nn.BatchNorm2d(hd)) for x in ch)
        self.detail_compensation = SharedScaleDetailCompensation(hd) if self.detail_enabled else None
        # NOTE: simplified version but it's not consistent with .pt weights.
        # self.input_proj = nn.ModuleList(Conv(x, hd, act=False) for x in ch)

        # Transformer module
        decoder_layer = DeformableTransformerDecoderLayer(hd, nh, d_ffn, dropout, act, self.nl, ndp)
        self.decoder = DeformableTransformerDecoder(hd, decoder_layer, ndl, eval_idx, value_projection)

        # Denoising part
        self.denoising_class_embed = nn.Embedding(nc + 1, hd)
        self.num_denoising = nd
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

        # Decoder embedding
        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            self.tgt_embed = nn.Embedding(nq, hd)
        self.query_pos_head = MLP(4, 2 * hd, hd, num_layers=2)

        # Encoder head
        self.enc_output = nn.Sequential(nn.Linear(hd, hd), nn.LayerNorm(hd))
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(hd, hd, 4, num_layers=3)

        # Decoder head
        self.dec_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])

        self._reset_parameters()
        self.spatial_mask = None
        self.query_fg_occupancy = None  # [B, nq] foreground occupancy sampled at each query (FPGC)
        self.mask_topk = 0
        self.encoder_selected_mask = None
        self.encoder_padding_mask = None
        self.encoder_token_count = None
        self.memory_indices = None
        self.memory_dense_length = None
        self.last_active_ratio = None
        self.last_compact_ratio = None
        self.prior_dense = None          # [B, dense_length] per-token max foreground confidence
        self.prior_packed = None         # [B, memory_length] prior used for query guidance
        self.memory_value_weight = None  # [B, memory_length] per-token value weight
        self.bg_value_weight = 0.15      # value weight for background context tokens
        # ``legacy`` keeps the original 128-prior + 172-content split;
        # ``residual`` and ``competitive`` provide bounded prior guidance.
        # RTDETRDetectionModel overwrites these attributes from the model YAML.
        self.prior_fusion_mode = 'legacy'
        self.prior_value_mode = 'contrast'
        self.prior_query_gain = 0.25
        self.prior_value_gain = 0.25
        self.prior_value_min = 0.75
        self.prior_value_max = 1.25

    def set_spatial_mask(self, spatial_mask, mask_topk=0):
        """Set an optional image-space mask and token-selection options."""
        self.spatial_mask = spatial_mask if getattr(self, 'prior_memory', False) else None
        self.mask_topk = max(int(mask_topk), 0) if self.spatial_mask is not None else 0
        self.encoder_selected_mask = None
        self.encoder_padding_mask = None
        self.encoder_token_count = None
        self.memory_indices = None
        self.memory_dense_length = None
        self.last_active_ratio = None
        self.last_compact_ratio = None

    @staticmethod
    def _pool_prior(mask, size):
        """Area-pool an image prior to a feature level, preserving soft occupancy in [0, 1]."""
        mask = mask.to(dtype=torch.float32).clamp(0, 1)
        if mask.shape[-2] >= size[0] and mask.shape[-1] >= size[1]:
            return F.adaptive_avg_pool2d(mask, size)
        return F.interpolate(mask, size=size, mode='bilinear', align_corners=False).clamp(0, 1)

    @staticmethod
    def _max_pool_prior(mask, size):
        """Max-pool an image prior to a feature level -> per-token max foreground confidence.

        A token is foreground when any pixel in its cell is foreground (max > 0),
        and its value is the cell maximum so small objects are not attenuated by
        area averaging. The result stays in [0, 1].
        """
        mask = mask.to(dtype=torch.float32).clamp(0, 1)
        if mask.shape[-2] >= size[0] and mask.shape[-1] >= size[1]:
            return F.adaptive_max_pool2d(mask, size)
        return F.interpolate(mask, size=size, mode='bilinear', align_corners=False).clamp(0, 1)

    @staticmethod
    def _sample_mask_occ(mask, centers):
        """Bilinearly sample the foreground prior at normalized query centers -> [B, nq] occupancy.

        ``centers`` is ``[B, nq, 2]`` of normalized ``(cx, cy)`` in ``[0, 1]``.  The result is the
        soft foreground occupancy at each query's reference point, used by FPGC to reweight the
        classification loss so missed foreground (hard negatives) receive stronger supervision.
        """
        grid = (centers * 2.0 - 1.0).unsqueeze(1)  # [B, 1, nq, 2], (x, y) in [-1, 1]
        occ = F.grid_sample(mask.to(torch.float32), grid, mode='bilinear', align_corners=False, padding_mode='zeros')
        return occ.squeeze(1).squeeze(1)  # [B, nq]

    def _select_prior_tokens(self, feat, prior):
        """Keep every occupied token plus K error-tolerant context tokens for one level."""
        b, _, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        occupancy = prior.flatten(1)
        foreground = occupancy > 0
        occupancy_sum = occupancy.sum(1, keepdim=True)

        # Ranking is a non-differentiable routing decision. FP32 reductions avoid
        # overflow/underflow under AMP while gradients still flow through every
        # gathered active feature selected by this decision.
        rank_tokens = tokens.detach().float()
        prototype = (rank_tokens * occupancy.unsqueeze(-1)).sum(1) / occupancy_sum.clamp_min(1e-6)
        cosine = (F.normalize(rank_tokens, dim=-1, eps=1e-6) *
                  F.normalize(prototype, dim=-1, eps=1e-6).unsqueeze(1)).sum(-1)
        tolerance = F.max_pool2d(foreground.view(b, 1, h, w).float(), 3, stride=1, padding=1).flatten(1)
        score = tolerance + (cosine + 1.0) * 0.5
        score = score.masked_fill(foreground, float('-inf'))

        selected = foreground
        k = min(self.mask_topk, score.shape[1])
        if k > 0:
            context_indices = torch.topk(score, k, dim=1, largest=True, sorted=False).indices
            context = torch.zeros_like(foreground).scatter(1, context_indices, True)
            selected = selected | (context & ~foreground)

        # An empty foreground prior carries no reliable routing information.
        # Per-sample dense fallback is therefore mandatory rather than an energy
        # heuristic that could silently discard the object.
        empty = occupancy_sum <= 0
        selected = torch.where(empty, torch.ones_like(selected), selected)
        return tokens, selected

    def _pack_sparse_memory(self, tokens, selected):
        """Vectorially pack per-image active tokens while retaining their original dense indices."""
        b, dense_length, channels = tokens.shape
        counts = selected.sum(1)
        required = min(self.num_queries, dense_length)
        if required:
            # Query selection is only valid when every image exposes enough
            # candidates.  A per-image dense fallback also covers unusually
            # small feature pyramids without reducing the configured 300
            # queries for normal inputs.
            selected = torch.where((counts < required).unsqueeze(1), torch.ones_like(selected), selected)
            counts = selected.sum(1)

        self.encoder_selected_mask = selected
        self.encoder_token_count = counts
        self.memory_dense_length = dense_length
        self.last_active_ratio = counts.detach().float() / max(dense_length, 1)

        # ONNX/TensorRT exporters need static dense grids.  Return before
        # materializing a Python length so tracing does not capture a
        # device-derived constant.
        tracing = torch.jit.is_tracing() or torch.jit.is_scripting()
        if self.export or tracing:
            self.memory_indices = None
            self.encoder_padding_mask = ~selected
            self.last_compact_ratio = self.last_active_ratio.new_ones(self.last_active_ratio.shape)
            return tokens

        # Eager dynamic packing needs one length synchronization.  It is used
        # once per forward; query selection reuses the known pyramid length and
        # performs no additional CUDA->CPU synchronization.
        max_count = int(counts.max().detach().cpu())
        fallback_ratio = float(getattr(self, 'dense_fallback_ratio', 0.65))
        if max_count >= math.ceil(dense_length * fallback_ratio):
            self.memory_indices = None
            self.encoder_padding_mask = ~selected
            self.last_compact_ratio = self.last_active_ratio.new_ones(self.last_active_ratio.shape)
            return tokens

        ranks = selected.long().cumsum(1) - 1
        offsets = torch.arange(b, device=tokens.device, dtype=ranks.dtype).unsqueeze(1) * max_count
        destinations = (ranks + offsets)[selected]
        packed = tokens.new_zeros((b * max_count, channels)).index_copy(0, destinations, tokens[selected])
        dense_indices = torch.arange(dense_length, device=tokens.device, dtype=torch.long).expand(b, -1)
        packed_indices = dense_indices.new_full((b * max_count,), -1).index_copy(
            0, destinations, dense_indices[selected])
        packed = packed.view(b, max_count, channels)
        self.memory_indices = packed_indices.view(b, max_count)
        self.encoder_padding_mask = torch.arange(max_count, device=tokens.device).unsqueeze(0) >= counts.unsqueeze(1)
        self.last_compact_ratio = counts.detach().new_full(counts.shape, max_count).float() / max(dense_length, 1)
        return packed

    def forward(self, x, batch=None):
        """Runs the forward pass of the module, returning box and class predictions."""
        from ultralytics.models.utils.ops import get_cdn_group

        # Input projection and embedding
        feats, shapes = self._get_encoder_input(x)
        # Normal OWRT inputs retain all 300 queries. Only physically smaller
        # feature pyramids can reduce the count, matching dense RT-DETR safety.
        # _pack_sparse_memory guarantees at least this many candidates for
        # every image.  Deriving the count from the known dense pyramid length
        # avoids a second CUDA->CPU synchronization on the latency-critical
        # path (the one synchronization needed to allocate a dynamic compact
        # tensor remains inside the packer).
        query_count = min(self.num_queries, self.memory_dense_length)
        dn_embed, dn_bbox, attn_mask, dn_meta = \
            get_cdn_group(batch,
                          self.nc,
                          query_count,
                          self.denoising_class_embed.weight,
                          self.num_denoising,
                          self.label_noise_ratio,
                          self.box_noise_scale,
                          self.training)

        embed, refer_bbox, enc_bboxes, enc_scores = \
            self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        if dn_embed is not None:
            expected_queries = dn_embed.shape[1] + query_count
            if embed.shape[1] != expected_queries:
                raise RuntimeError(f'DN/query length mismatch: got {embed.shape[1]}, expected {expected_queries}')
        if attn_mask is not None and attn_mask.shape[-1] != embed.shape[1]:
            raise RuntimeError(
                f'DN attention mask length mismatch: got {attn_mask.shape[-1]}, expected {embed.shape[1]}')

        # Decoder
        dec_bboxes, dec_scores = self.decoder(embed,
                                              refer_bbox,
                                              feats,
                                              shapes,
                                              self.dec_bbox_head,
                                              self.dec_score_head,
                                              self.query_pos_head,
                                              attn_mask=attn_mask,
                                              padding_mask=self.encoder_padding_mask,
                                              memory_indices=self.memory_indices,
                                              memory_dense_length=self.memory_dense_length,
                                              value_weight=self.memory_value_weight)
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        # (bs, 300, 4+nc)
        y = torch.cat((dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid()), -1)
        return y if self.export else (y, x)

    def _generate_anchors(self, shapes, grid_size=0.05, dtype=torch.float32, device='cpu', eps=1e-2):
        """Generates anchor bounding boxes for given shapes with specific grid size and validates them."""
        anchors = []
        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(end=h, dtype=dtype, device=device)
            sx = torch.arange(end=w, dtype=dtype, device=device)
            grid_y, grid_x = torch.meshgrid(sy, sx, indexing='ij') if TORCH_1_10 else torch.meshgrid(sy, sx)
            grid_xy = torch.stack([grid_x, grid_y], -1)  # (h, w, 2)

            # grid_xy is ordered as [x, y], so normalize by [width, height].
            # Using [height, width] is invisible for square feature maps but
            # swaps coordinates for rectangular inputs.
            valid_WH = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH  # (1, h, w, 2)
            wh = torch.ones_like(grid_xy, dtype=dtype, device=device) * grid_size * (2.0 ** i)
            anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))  # (1, h*w, 4)

        anchors = torch.cat(anchors, 1)  # (1, h*w*nl, 4)
        valid_mask = ((anchors > eps) * (anchors < 1 - eps)).all(-1, keepdim=True)  # 1, h*w*nl, 1
        anchors = torch.log(anchors / (1 - anchors))
        anchors = anchors.masked_fill(~valid_mask, float('inf'))
        return anchors, valid_mask

    def _get_encoder_input(self, x):
        """Project P3/P4/P5, compensate detail, then build a dense, negative-preserving memory.

        Dense memory is kept and foreground focus is implemented with soft
        weights: foreground values scale with confidence and background values
        keep a small weight so negative context is not discarded.
        """
        x = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        shapes = [[feat.shape[2], feat.shape[3]] for feat in x]

        self.memory_dense_length = sum(h * w for h, w in shapes)
        self.encoder_selected_mask = None
        self.encoder_padding_mask = None
        self.encoder_token_count = None
        self.memory_indices = None
        self.last_active_ratio = None
        self.last_compact_ratio = None
        self.pooled_priors = None
        self.prior_dense = None
        self.prior_packed = None
        self.memory_value_weight = None

        if getattr(self, 'spatial_mask', None) is not None:
            # Per-token max foreground confidence -> dense prior for value weights and query guidance
            priors_max = [self._max_pool_prior(self.spatial_mask, feat.shape[-2:]).to(device=feat.device) for feat in x]
            prior_dense = torch.cat([p.flatten(2) for p in priors_max], 2).squeeze(1)  # [B, dense_length]
            self.prior_dense = prior_dense
            self.prior_packed = prior_dense  # same layout as content_score

            if getattr(self, 'prior_value_mode', 'contrast') == 'none':
                self.memory_value_weight = None
            elif getattr(self, 'prior_value_mode', 'contrast') == 'residual':
                # Mean-centred residual modulation.  A constant prior (all 0,
                # all 1, or a missing-mask fallback) is exactly the dense OWT
                # path: weight == 1.  The bounded range keeps background
                # evidence and makes false-negative priors recoverable.
                centred_prior = prior_dense - prior_dense.mean(dim=1, keepdim=True)
                gain = float(getattr(self, 'prior_value_gain', 0.25))
                lower = float(getattr(self, 'prior_value_min', 0.75))
                upper = float(getattr(self, 'prior_value_max', 1.25))
                self.memory_value_weight = (1.0 + gain * centred_prior).clamp(lower, upper)
            else:
                # Foreground/background contrast weighting. Per-sample constant
                # priors are neutral (weight=1), including missing-mask
                # fallbacks and samples dropped by training-only prior dropout.
                is_fg = prior_dense > 1e-6
                bg_w = float(getattr(self, 'bg_value_weight', 0.15))
                contrast_weight = torch.where(
                    is_fg, prior_dense.clamp(0, 1), torch.full_like(prior_dense, bg_w))
                informative = (prior_dense.amax(1, keepdim=True) - prior_dense.amin(1, keepdim=True)) > 1e-6
                self.memory_value_weight = torch.where(
                    informative, contrast_weight, torch.ones_like(contrast_weight))
            # No encoder_padding_mask: background tokens remain available as negatives

            detail_compensation = getattr(self, 'detail_compensation', None)
            if detail_compensation is not None:
                priors = [self._pool_prior(self.spatial_mask, feat.shape[-2:]).to(device=feat.device) for feat in x]
                self.pooled_priors = priors
                mix = float(getattr(self, 'focus_support_mix', 0.0))
                detail_priors = [p.lerp(pm, mix) for p, pm in zip(priors, priors_max)] if mix > 0 else priors
                expanded = [F.max_pool2d(prior, 3, stride=1, padding=1) for prior in detail_priors]
                if len(x) != 3:
                    raise ValueError(f'scale detail compensation requires exactly three feature levels, got {len(x)}')
                x[1] = detail_compensation(x[0], x[1], expanded[1])
                x[2] = detail_compensation(x[1], x[2], expanded[2])

        return torch.cat([feat.flatten(2).transpose(1, 2) for feat in x], 1), shapes

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        """Generates and prepares the input required for the decoder from the provided features and shapes."""
        bs = feats.shape[0]
        # Prepare input for decoder
        dtype = torch.float32 if getattr(self, 'box_precision_fp32', False) else feats.dtype
        anchors, valid_mask = self._generate_anchors(shapes, dtype=dtype, device=feats.device)
        if self.memory_indices is not None:
            gather_indices = self.memory_indices.clamp_min(0)
            anchors = anchors.expand(bs, -1, -1).gather(
                1, gather_indices.unsqueeze(-1).expand(-1, -1, anchors.shape[-1]))
            valid_mask = valid_mask.expand(bs, -1, -1).gather(
                1, gather_indices.unsqueeze(-1).expand(-1, -1, valid_mask.shape[-1]))
        else:
            anchors = anchors.expand(bs, -1, -1)
            valid_mask = valid_mask.expand(bs, -1, -1)

        features = self.enc_output(valid_mask.to(dtype=feats.dtype) * feats)
        candidate_mask = torch.ones(valid_mask.shape[:2], dtype=torch.bool, device=feats.device)
        if self.encoder_padding_mask is not None:
            candidate_mask = ~self.encoder_padding_mask
        if getattr(self, 'focus_valid_queries', False):
            # Invalid anchor cells must never consume a query, even when their
            # prior is positive. Keep logits finite for supervised losses.
            candidate_mask = candidate_mask & valid_mask.squeeze(-1).bool()
        features = features.masked_fill(~candidate_mask.unsqueeze(-1), 0)

        enc_outputs_scores = self.enc_score_head(features)  # (bs, h*w, nc) finite scores
        # Masking with -inf is applied only for query selection; loss inputs
        # keep finite scores to avoid log(0) on all-background images.
        selection_scores = enc_outputs_scores.masked_fill(~candidate_mask.unsqueeze(-1), float('-inf'))

        # Query selection. Competitive mode lets all slots compete with a
        # bounded prior bias; legacy mode keeps the 128-prior + 172-content split.
        nq = min(self.num_queries, self.memory_dense_length)
        content_score = selection_scores.max(-1).values  # [B, memory_length]
        # prior_packed shares the layout of content_score and guides query selection
        prior_full = getattr(self, 'prior_packed', None)
        if getattr(self, 'prior_fusion_mode', 'legacy') == 'competitive':
            from ultralytics.nn.focus_ops import competitive_queries
            topk_ind = competitive_queries(content_score, prior_full, nq,
                                           float(getattr(self, 'prior_query_gain', 0.25)))
        elif int(getattr(self, 'focus_rescue_queries', 0)) > 0:
            from ultralytics.nn.focus_ops import coverage_queries
            topk_ind, self.focus_query_change = coverage_queries(
                content_score, prior_full, shapes, nq,
                rescue_queries=self.focus_rescue_queries,
                gain=float(getattr(self, 'prior_query_gain', 0.25)))
        elif prior_full is not None and getattr(self, 'prior_fusion_mode', 'legacy') == 'residual':
            centred_prior = prior_full - prior_full.mean(dim=1, keepdim=True)
            query_gain = float(getattr(self, 'prior_query_gain', 0.25))
            guided_score = content_score + query_gain * centred_prior.to(content_score.dtype)
            topk_ind = torch.topk(guided_score, nq, dim=1, sorted=False).indices
        elif prior_full is not None:
            n_evidence = min(128, nq)
            evidence_ind = torch.topk(prior_full, n_evidence, dim=1, sorted=False).indices
            content_score = content_score.scatter(1, evidence_ind, float('-inf'))
            content_ind = torch.topk(content_score, nq - n_evidence, dim=1, sorted=False).indices
            topk_ind = torch.cat([evidence_ind, content_ind], dim=1)
        else:
            topk_ind = torch.topk(content_score, nq, dim=1, sorted=False).indices

        if getattr(self, 'focus_valid_queries', False):
            self.focus_query_indices = topk_ind.detach()

        # (bs, num_queries, 256)
        top_k_features = features.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, features.shape[-1]))
        # (bs, num_queries, 4)
        top_k_anchors = anchors.gather(1, topk_ind.unsqueeze(-1).expand(-1, -1, anchors.shape[-1]))

        # Dynamic anchors + static content
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors

        # FPGC: sample the foreground prior at each query's reference point.  This is a soft
        # occupancy signal (not the hard token routing above), used only to reweight the
        # classification loss — it never discards information.
        self.query_fg_occupancy = (
            self._sample_mask_occ(self.spatial_mask, refer_bbox.detach().sigmoid()[..., :2])
            if self.spatial_mask is not None and getattr(self, 'fg_loss_lambda', 0.0) > 0 else None)

        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores.gather(
            1, topk_ind.unsqueeze(-1).expand(-1, -1, enc_outputs_scores.shape[-1]))

        if self.learnt_init_query:
            embeddings = self.tgt_embed.weight[:nq].unsqueeze(0).repeat(bs, 1, 1)
        else:
            embeddings = top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)
        return embeddings, refer_bbox, enc_bboxes, enc_scores

    # TODO
    def _reset_parameters(self):
        """Initializes or resets the parameters of the model's various components with predefined weights and biases."""
        # Class and bbox head init
        # Keep the detector's original class-prior initialization.
        bias_cls = bias_init_with_prob(0.01)
        # NOTE: the weight initialization in `linear_init_` would cause NaN when training with custom datasets.
        # linear_init_(self.enc_score_head)
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.)
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            # linear_init_(cls_)
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.)
            constant_(reg_.layers[-1].bias, 0.)

        linear_init_(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            xavier_uniform_(self.tgt_embed.weight)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)
        for layer in self.input_proj:
            xavier_uniform_(layer[0].weight)
