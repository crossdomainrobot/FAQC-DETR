# Ultralytics YOLO 🚀, AGPL-3.0 license

from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.data.augment import LetterBox
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.results import Results
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.files import increment_path


class RTDETRPredictor(BasePredictor):
    """
    RT-DETR (Real-Time Detection Transformer) Predictor extending the BasePredictor class for making predictions using
    Baidu's RT-DETR model.

    This class leverages the power of Vision Transformers to provide real-time object detection while maintaining
    high accuracy. It supports key features like efficient hybrid encoding and IoU-aware query selection.

    Example:
        ```python
        from ultralytics.utils import ASSETS
        from ultralytics.models.rtdetr import RTDETRPredictor

        args = dict(model='rtdetr-l.pt', source=ASSETS)
        predictor = RTDETRPredictor(overrides=args)
        predictor.predict_cli()
        ```

    Attributes:
        imgsz (int): Image size for inference (must be square and scale-filled).
        args (dict): Argument overrides for the predictor.
    """

    def _mask_model(self):
        """Return the underlying PyTorch OWRT model when focus masking is enabled."""
        candidates = (self.model, getattr(self.model, 'module', None), getattr(self.model, 'model', None))
        return next((model for model in candidates if getattr(model, 'mask_enabled', False)), None)

    def _load_paired_mask(self, index, image):
        """Load a soft mask or derive a binary one from a paired red-filled image."""
        mask_root = Path(self.args.mask_dir)
        image_path = Path(self.batch[0][index])
        suffix = str(self.args.mask_suffix or '.png')
        parts = image_path.parts
        roots = [i for i, part in enumerate(parts[:-1]) if part in ('images', 'imgs')]
        candidates = [(mask_root / Path(*parts[roots[-1] + 1:])).with_suffix(suffix)] if roots else []
        candidates.extend([mask_root / image_path.parent.name / f'{image_path.stem}{suffix}',
                           mask_root / f'{image_path.stem}{suffix}'])
        mask_path = next((path for path in candidates if path.is_file()), None)
        if mask_path is None:
            if self.args.mask_required:
                raise FileNotFoundError(
                    f'No paired foreground mask/front-stage image for {image_path.name}; checked {candidates}')
            if not getattr(self, '_mask_warning_issued', False):
                LOGGER.warning('WARNING ⚠️ paired foreground mask missing; falling back to dense memory')
                self._mask_warning_issued = True
            return np.zeros(image.shape[:2], dtype=np.float32)

        try:
            raw = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except (OSError, ValueError):
            raw = None
        if raw is None:
            raise FileNotFoundError(f'Unable to read foreground mask/front-stage image: {mask_path}')
        if raw.ndim == 2:
            # Training/validation consume the full uint8 confidence in [0, 1].
            # Binarising here made deployment a different method.
            if np.issubdtype(raw.dtype, np.integer):
                mask = raw.astype(np.float32) / 255.0
            else:
                mask = np.clip(raw.astype(np.float32), 0.0, 1.0)
        elif raw.ndim == 3 and raw.shape[2] >= 3:
            fill_bgr = tuple(int(v) for v in self.args.mask_fill_bgr)
            tolerance = int(self.args.mask_color_tolerance)
            fill = np.asarray(fill_bgr, dtype=np.int16).reshape(1, 1, 3)
            difference = np.abs(raw[..., :3].astype(np.int16) - fill)
            mask = (~(difference <= tolerance).all(axis=2)).astype(np.float32)
        else:
            raise ValueError(f'Foreground mask must be grayscale or BGR, got {raw.shape}: {mask_path}')
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        return mask

    def preprocess(self, im):
        """Preprocess original RGB inputs and an independently supplied foreground prior.

        ``mask_dir`` may contain lossless binary masks or the red-filled outputs
        of the front-stage model. The latter are converted to masks but never
        fed to the detector. ``mask_from_image`` derives a mask from the image.
        """
        external_mask = bool(self.args.mask_dir)
        legacy_mask = bool(self.args.mask_from_image)
        if self._mask_model() is None or not (external_mask or legacy_mask):
            self.spatial_mask = None
            return super().preprocess(im)

        fill_bgr = tuple(int(v) for v in self.args.mask_fill_bgr)
        tolerance = int(self.args.mask_color_tolerance)
        if len(fill_bgr) != 3 or any(v < 0 or v > 255 for v in fill_bgr):
            raise ValueError(f'mask_fill_bgr must contain three values in [0, 255], got {fill_bgr!r}')
        if not 0 <= tolerance <= 255:
            raise ValueError(f'mask_color_tolerance must be in [0, 255], got {tolerance!r}')

        if isinstance(im, torch.Tensor):
            if external_mask:
                raise ValueError(
                    'mask_dir requires file-backed image inputs; for tensor inference call the PyTorch OWRT model '
                    'with spatial_mask=... explicitly')
            if im.ndim != 4 or im.shape[1] != 3:
                raise ValueError(f'OWRT mask derivation expects BCHW RGB images, got {tuple(im.shape)}')
            # Tensor sources are RGB and are normally normalized floats.  Build
            # the mask before a possible FP16 cast so exact fill pixels cannot
            # be changed by half-precision rounding.
            if torch.is_floating_point(im):
                fill_rgb = im.new_tensor(fill_bgr[::-1]).view(1, 3, 1, 1) / 255.0
                spatial_mask = ((im - fill_rgb).abs() > tolerance / 255.0).any(dim=1, keepdim=True)
            else:
                # Integer subtraction must not happen in uint8: values below
                # the fill colour would wrap around and defeat the tolerance.
                integer_image = im.to(torch.int16)
                fill_rgb = integer_image.new_tensor(fill_bgr[::-1]).view(1, 3, 1, 1)
                spatial_mask = ((integer_image - fill_rgb).abs() > tolerance).any(dim=1, keepdim=True)
            im = super().preprocess(im)
            self.spatial_mask = spatial_mask.to(device=im.device, dtype=im.dtype)
            return im

        # Transform the original image and independent mask together (linear
        # interpolation for RGB, nearest neighbour for the mask).
        # Preserve aspect ratio with letterbox (scaleFill=False); postprocess
        # maps boxes back to original image coordinates with the same geometry.
        letterbox = LetterBox(self.imgsz, auto=False, scaleFill=self.args.rtdetr_resize == 'stretch')
        transformed = []
        masks = []
        for index, image in enumerate(im):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f'OWRT mask derivation expects HWC BGR images, got {tuple(image.shape)}')
            if external_mask:
                spatial_mask = self._load_paired_mask(index, image)
            else:
                fill = np.asarray(fill_bgr, dtype=np.int16).reshape(1, 1, 3)
                difference = np.abs(image.astype(np.int16) - fill)
                spatial_mask = (~(difference <= tolerance).all(axis=2)).astype(np.uint8)
            sample = letterbox(labels={
                'img': image,
                'spatial_mask': spatial_mask,
            })
            transformed.append(sample['img'])
            masks.append(sample['spatial_mask'])

        im = np.stack(transformed)
        im = im[..., ::-1].transpose((0, 3, 1, 2))  # BGR to RGB, BHWC to BCHW
        im = torch.from_numpy(np.ascontiguousarray(im)).to(self.device)
        im = im.half() if self.model.fp16 else im.float()
        im /= 255
        self.spatial_mask = torch.from_numpy(np.stack(masks)[:, None]).to(device=im.device, dtype=im.dtype)
        return im

    def inference(self, im, *args, **kwargs):
        """Run OWRT PyTorch inference with the focus mask when one was derived."""
        mask_model = self._mask_model()
        if mask_model is None or self.spatial_mask is None:
            return super().inference(im, *args, **kwargs)
        visualize = increment_path(
            self.save_dir / Path(self.batch[0][0]).stem, mkdir=True
        ) if self.args.visualize and not self.source_type.tensor else False
        return mask_model(
            im,
            augment=self.args.augment,
            visualize=visualize,
            spatial_mask=self.spatial_mask,
        )

    def postprocess(self, preds, img, orig_imgs):
        """
        Postprocess the raw predictions from the model to generate bounding boxes and confidence scores.

        The method filters detections based on confidence and class if specified in `self.args`.

        Args:
            preds (torch.Tensor): Raw predictions from the model.
            img (torch.Tensor): Processed input images.
            orig_imgs (list or torch.Tensor): Original, unprocessed images.

        Returns:
            (list[Results]): A list of Results objects containing the post-processed bounding boxes, confidence scores,
                and class labels.
        """
        nd = preds[0].shape[-1]
        bboxes, scores = preds[0].split((4, nd - 4), dim=-1)

        if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        for i, bbox in enumerate(bboxes):  # (300, 4)
            bbox = ops.xywh2xyxy(bbox)
            score, cls = scores[i].max(-1, keepdim=True)  # (300, 1)
            idx = score.squeeze(-1) > self.args.conf  # (300, )
            if self.args.classes is not None:
                idx = (cls == torch.tensor(self.args.classes, device=cls.device)).any(1) & idx
            pred = torch.cat([bbox, score, cls], dim=-1)[idx]  # filter
            orig_img = orig_imgs[i]
            oh, ow = orig_img.shape[:2]
            # Map normalized letterbox coordinates back to original image pixels
            # using the same rounding rules as the LetterBox transform.
            from .geometry import boxes_to_original
            ih, iw = img.shape[-2:]
            pred[..., [0, 2]] *= iw
            pred[..., [1, 3]] *= ih
            pred[..., :4] = boxes_to_original(pred[..., :4], orig_img.shape, (ih, iw), self.args.rtdetr_resize)
            img_path = self.batch[0][i]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))
        return results

    def pre_transform(self, im):
        """
        Pre-transforms the input images before feeding them into the model for inference. The input images are
        letterboxed to ensure a square aspect ratio and scale-filled. The size must be square(640) and scaleFilled.

        Args:
            im (list[np.ndarray] |torch.Tensor): Input images of shape (N,3,h,w) for tensor, [(h,w,3) x N] for list.

        Returns:
            (list): List of pre-transformed images ready for model inference.
        """
        # Preserve aspect ratio with letterbox when rtdetr_resize is letterbox.
        letterbox = LetterBox(self.imgsz, auto=False, scaleFill=self.args.rtdetr_resize == 'stretch')
        return [letterbox(image=x) for x in im]
