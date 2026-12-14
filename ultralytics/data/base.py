# Ultralytics YOLO 🚀, AGPL-3.0 license

import glob
import math
import os
import random
from copy import deepcopy
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import psutil
from torch.utils.data import Dataset

from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, NUM_THREADS, TQDM

from .utils import HELP_URL, IMG_FORMATS


def _imread(path, flags=cv2.IMREAD_COLOR):
    """Read an image with a Unicode-path fallback for Windows OpenCV builds."""
    image = cv2.imread(str(path), flags)
    if image is None:
        try:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
        except (OSError, ValueError):
            pass
    return image


class BaseDataset(Dataset):
    """
    Base dataset class for loading and processing image data.

    Args:
        img_path (str): Path to the folder containing images.
        imgsz (int, optional): Image size. Defaults to 640.
        cache (bool, optional): Cache images to RAM or disk during training. Defaults to False.
        augment (bool, optional): If True, data augmentation is applied. Defaults to True.
        hyp (dict, optional): Hyperparameters to apply data augmentation. Defaults to None.
        prefix (str, optional): Prefix to print in log messages. Defaults to ''.
        rect (bool, optional): If True, rectangular training is used. Defaults to False.
        batch_size (int, optional): Size of batches. Defaults to None.
        stride (int, optional): Stride. Defaults to 32.
        pad (float, optional): Padding. Defaults to 0.0.
        single_cls (bool, optional): If True, single class training is used. Defaults to False.
        classes (list): List of included classes. Default is None.
        fraction (float): Fraction of dataset to utilize. Default is 1.0 (use all data).

    Attributes:
        im_files (list): List of image file paths.
        labels (list): List of label data dictionaries.
        ni (int): Number of images in the dataset.
        ims (list): List of loaded images.
        npy_files (list): List of numpy file paths.
        transforms (callable): Image transformation function.
    """

    def __init__(self,
                 img_path,
                 imgsz=640,
                 cache=False,
                 augment=True,
                 hyp=DEFAULT_CFG,
                 prefix='',
                 rect=False,
                 batch_size=16,
                 stride=32,
                 pad=0.5,
                 single_cls=False,
                 classes=None,
                 fraction=1.0,
                 mask_dir=None,
                 mask_suffix='.png',
                 mask_required=False,
                 mask_from_image=False,
                 mask_fill_bgr=(67, 54, 123),
                 mask_color_tolerance=8):
        """Initialize BaseDataset with given configuration and options."""
        super().__init__()
        self.img_path = img_path
        self.imgsz = imgsz
        self.augment = augment
        self.single_cls = single_cls
        self.prefix = prefix
        self.fraction = fraction
        self.im_files = self.get_img_files(self.img_path)
        self.labels = self.get_labels()
        self.update_labels(include_class=classes)  # single_cls and include_class
        self.ni = len(self.labels)  # number of images
        self.rect = rect
        self.batch_size = batch_size
        self.stride = stride
        self.pad = pad
        self.use_spatial_mask = bool(mask_from_image or mask_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.mask_suffix = mask_suffix
        self.mask_required = mask_required
        self.mask_from_image = mask_from_image
        self.mask_fill_bgr = tuple(int(v) for v in mask_fill_bgr)
        self.mask_color_tolerance = int(mask_color_tolerance)
        if len(self.mask_fill_bgr) != 3 or any(v < 0 or v > 255 for v in self.mask_fill_bgr):
            raise ValueError(f'mask_fill_bgr must contain three values in [0, 255], got {mask_fill_bgr!r}')
        if not 0 <= self.mask_color_tolerance <= 255:
            raise ValueError(f'mask_color_tolerance must be in [0, 255], got {mask_color_tolerance!r}')
        if self.mask_required and not self.mask_from_image and not self.use_spatial_mask:
            raise ValueError('mask_required=True requires mask_dir or mask_from_image=True')
        self._mask_warning_issued = False
        if self.mask_dir and not self.mask_dir.exists():
            if self.mask_required:
                raise FileNotFoundError(f'{self.prefix}spatial mask directory not found: {self.mask_dir}')
            LOGGER.warning(f'{self.prefix}spatial mask directory not found: {self.mask_dir}; using neutral zero priors')
            self.mask_dir = None
        if self.rect:
            assert self.batch_size is not None
            self.set_rectangle()

        # Buffer thread for mosaic images
        self.buffer = []  # buffer size = batch size
        self.max_buffer_length = min((self.ni, self.batch_size * 8, 1000)) if self.augment else 0

        # Cache images
        if cache == 'ram' and not self.check_cache_ram():
            cache = False
        self.ims, self.im_hw0, self.im_hw = [None] * self.ni, [None] * self.ni, [None] * self.ni
        # Keep focus masks beside buffered images.  For mask_from_image datasets
        # they are derived from the original pixels before any bilinear image
        # resize, then resized with nearest-neighbour interpolation.  This
        # avoids turning blended fill-colour edge pixels into false foreground.
        self.spatial_masks = [None] * self.ni
        self.npy_files = [Path(f).with_suffix('.npy') for f in self.im_files]
        self._cache_images_running = False
        if cache:
            self.cache_images(cache)

        # Transforms
        self.transforms = self.build_transforms(hyp=hyp)

    def get_img_files(self, img_path):
        """Read image files."""
        try:
            f = []  # image files
            for p in img_path if isinstance(img_path, list) else [img_path]:
                p = Path(p)  # os-agnostic
                if p.is_dir():  # dir
                    f += glob.glob(str(p / '**' / '*.*'), recursive=True)
                    # F = list(p.rglob('*.*'))  # pathlib
                elif p.is_file():  # file
                    with open(p) as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace('./', parent) if x.startswith('./') else x for x in t]  # local to global path
                        # F += [p.parent / x.lstrip(os.sep) for x in t]  # local to global path (pathlib)
                else:
                    raise FileNotFoundError(f'{self.prefix}{p} does not exist')
            im_files = sorted(x.replace('/', os.sep) for x in f if x.split('.')[-1].lower() in IMG_FORMATS)
            # self.img_files = sorted([x for x in f if x.suffix[1:].lower() in IMG_FORMATS])  # pathlib
            assert im_files, f'{self.prefix}No images found in {img_path}'
        except Exception as e:
            raise FileNotFoundError(f'{self.prefix}Error loading data from {img_path}\n{HELP_URL}') from e
        if self.fraction < 1:
            im_files = im_files[:round(len(im_files) * self.fraction)]
        return im_files

    def update_labels(self, include_class: Optional[list]):
        """Update labels to include only these classes (optional)."""
        include_class_array = np.array(include_class).reshape(1, -1)
        for i in range(len(self.labels)):
            if include_class is not None:
                cls = self.labels[i]['cls']
                bboxes = self.labels[i]['bboxes']
                segments = self.labels[i]['segments']
                keypoints = self.labels[i]['keypoints']
                j = (cls == include_class_array).any(1)
                self.labels[i]['cls'] = cls[j]
                self.labels[i]['bboxes'] = bboxes[j]
                if segments:
                    self.labels[i]['segments'] = [segments[si] for si, idx in enumerate(j) if idx]
                if keypoints is not None:
                    self.labels[i]['keypoints'] = keypoints[j]
            if self.single_cls:
                self.labels[i]['cls'][:, 0] = 0

    def load_image(self, i, rect_mode=True):
        """Loads 1 image from dataset index 'i', returns (im, resized hw)."""
        im, f, fn = self.ims[i], self.im_files[i], self.npy_files[i]
        if im is None:  # not cached in RAM
            if fn.exists():  # load npy
                try:
                    im = np.load(fn)
                except Exception as e:
                    LOGGER.warning(f'{self.prefix}WARNING ⚠️ Keeping unreadable cache {fn}; reading source image: {e}')
                    im = _imread(f)  # BGR
            else:  # read image
                im = _imread(f)  # BGR
            if im is None:
                raise FileNotFoundError(f'Image Not Found {f}')

            h0, w0 = im.shape[:2]  # orig hw
            spatial_mask = self.derive_spatial_mask(im) if self.mask_from_image else None
            if rect_mode:  # resize long side to imgsz while maintaining aspect ratio
                r = self.imgsz / max(h0, w0)  # ratio
                if r != 1:  # if sizes are not equal
                    w, h = (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz))
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
                    if spatial_mask is not None:
                        spatial_mask = cv2.resize(spatial_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            elif not (h0 == w0 == self.imgsz):  # resize by stretching image to square imgsz
                im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
                if spatial_mask is not None:
                    spatial_mask = cv2.resize(
                        spatial_mask, (self.imgsz, self.imgsz), interpolation=cv2.INTER_NEAREST)

            # Add to buffer if training with augmentations
            if self.augment and not self._cache_images_running:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]  # im, hw_original, hw_resized
                self.buffer.append(i)
                if len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
                    self.spatial_masks[j] = None

            if spatial_mask is not None:
                # Assign after buffer eviction so even a one-image dataset can
                # consume the exact mask before the transient entry is cleared.
                self.spatial_masks[i] = spatial_mask

            return im, (h0, w0), im.shape[:2]

        if self.mask_from_image and self.spatial_masks[i] is None:
            # Defensive fallback for callers that populate ``self.ims``
            # directly.  Normal dataset/cache paths always retain the exact
            # pre-resize mask above.
            self.spatial_masks[i] = self.derive_spatial_mask(im)
        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def cache_images(self, cache):
        """Cache images to memory or disk."""
        b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
        fcn = self.cache_images_to_disk if cache == 'disk' else self.load_image
        self._cache_images_running = cache != 'disk'
        try:
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(fcn, range(self.ni))
                pbar = TQDM(enumerate(results), total=self.ni, disable=LOCAL_RANK > 0)
                for i, x in pbar:
                    if cache == 'disk':
                        b += self.npy_files[i].stat().st_size
                    else:  # 'ram'
                        self.ims[i], self.im_hw0[i], self.im_hw[i] = x  # im, hw_orig, hw_resized = load_image(self, i)
                        b += self.ims[i].nbytes
                        if self.spatial_masks[i] is not None:
                            b += self.spatial_masks[i].nbytes
                    pbar.desc = f'{self.prefix}Caching images ({b / gb:.1f}GB {cache})'
                pbar.close()
        finally:
            self._cache_images_running = False

    def cache_images_to_disk(self, i):
        """Saves an image as an *.npy file for faster loading."""
        f = self.npy_files[i]
        if not f.exists():
            np.save(f.as_posix(), _imread(self.im_files[i]), allow_pickle=False)

    def check_cache_ram(self, safety_margin=0.5):
        """Check image caching requirements vs available memory."""
        b, gb = 0, 1 << 30  # bytes of cached images, bytes per gigabytes
        n = min(self.ni, 30)  # extrapolate from 30 random images
        for _ in range(n):
            im = _imread(random.choice(self.im_files))  # sample image
            ratio = self.imgsz / max(im.shape[0], im.shape[1])  # max(h, w)  # ratio
            sample_bytes = im.nbytes
            if self.mask_from_image:
                sample_bytes += im.shape[0] * im.shape[1]  # uint8 focus mask
            b += sample_bytes * ratio ** 2
        mem_required = b * self.ni / n * (1 + safety_margin)  # GB required to cache dataset into RAM
        mem = psutil.virtual_memory()
        cache = mem_required < mem.available  # to cache or not to cache, that is the question
        if not cache:
            LOGGER.info(f'{self.prefix}{mem_required / gb:.1f}GB RAM required to cache images '
                        f'with {int(safety_margin * 100)}% safety margin but only '
                        f'{mem.available / gb:.1f}/{mem.total / gb:.1f}GB available, '
                        f"{'caching images ✅' if cache else 'not caching images ⚠️'}")
        return cache

    def set_rectangle(self):
        """Sets the shape of bounding boxes for YOLO detections as rectangles."""
        bi = np.floor(np.arange(self.ni) / self.batch_size).astype(int)  # batch index
        nb = bi[-1] + 1  # number of batches

        s = np.array([x.pop('shape') for x in self.labels])  # hw
        ar = s[:, 0] / s[:, 1]  # aspect ratio
        irect = ar.argsort()
        self.im_files = [self.im_files[i] for i in irect]
        self.labels = [self.labels[i] for i in irect]
        ar = ar[irect]

        # Set training image shapes
        shapes = [[1, 1]] * nb
        for i in range(nb):
            ari = ar[bi == i]
            mini, maxi = ari.min(), ari.max()
            if maxi < 1:
                shapes[i] = [maxi, 1]
            elif mini > 1:
                shapes[i] = [1, 1 / mini]

        self.batch_shapes = np.ceil(np.array(shapes) * self.imgsz / self.stride + self.pad).astype(int) * self.stride
        self.batch = bi  # batch index of image

    def __getitem__(self, index):
        """Returns transformed label information for given index, with bad-sample diagnostics."""
        try:
            return self.transforms(self.get_image_and_label(index))
        except Exception as e:
            im = self.im_files[index] if index < len(self.im_files) else f'<index {index} out of range, len={len(self.im_files)}>'
            label_files = getattr(self, 'label_files', None)
            label = label_files[index] if label_files is not None and index < len(label_files) else '<n/a>'
            LOGGER.error(f'[BAD SAMPLE] index={index} im_file={im} label_file={label} '
                         f'exception={type(e).__name__}: {e}')
            raise

    def load_spatial_mask(self, i, shape):
        """Load a paired prior mask; RGB red-filled files are converted without becoming detector inputs.

        Masks use uint8 values in [0, 255]: 0 is background and 128..255 encode
        foreground confidence. Binary masks (0/255) and soft masks (0..255) are
        both normalized by 1/255 in the Format stage before entering the model.
        """
        h, w = shape
        if self.mask_dir is None:
            return np.zeros((h, w), dtype=np.uint8)  # missing prior -> neutral zero mask
        image_path = Path(self.im_files[i])
        candidates = []
        data = getattr(self, 'data', None) or {}
        if data.get('mask_dir'):
            base = Path(data['mask_dir'])
            if not base.is_absolute():
                base = Path(data.get('path', '.')) / base
            try:
                relative = image_path.relative_to(Path(data.get('path', '.')))
                if relative.parts[0] in ('images', 'imgs'):
                    relative = Path(*relative.parts[1:])
                candidates.append((base / relative).with_suffix(self.mask_suffix))
            except ValueError:
                pass
            candidates.extend([base / image_path.parent.name / f'{image_path.stem}{self.mask_suffix}',
                               base / f'{image_path.stem}{self.mask_suffix}'])
        candidates.extend([self.mask_dir / image_path.parent.name / f'{image_path.stem}{self.mask_suffix}',
                           self.mask_dir / f'{image_path.stem}{self.mask_suffix}'])
        mask_path = next((path for path in candidates if path.is_file()), candidates[-1])
        if not mask_path.exists():
            if self.mask_required:
                raise FileNotFoundError(f'{self.prefix}spatial mask not found for {image_path.name}: {mask_path}')
            if not self._mask_warning_issued:
                LOGGER.warning(f'{self.prefix}spatial mask missing for {image_path.name}; using neutral zero priors')
                self._mask_warning_issued = True
            return np.zeros((h, w), dtype=np.uint8)  # missing prior -> neutral zero mask
        mask = _imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f'{self.prefix}unable to read spatial mask: {mask_path}')
        if mask.ndim == 3:
            if mask.shape[2] < 3:
                raise ValueError(f'{self.prefix}invalid colour spatial mask: {mask_path}, shape={mask.shape}')
            mask = self.derive_spatial_mask(mask[..., :3])
        elif mask.ndim == 2:
            # Keep grayscale soft values in [0, 255]; Format normalizes them by 1/255.
            mask = mask.astype(np.uint8, copy=False)
        else:
            raise ValueError(f'{self.prefix}spatial mask must be grayscale or BGR, got {mask.shape}: {mask_path}')
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask

    def derive_spatial_mask(self, img):
        """Derive a mask from the filtered BGR image: 255 where pixels differ from the fill color (else 0).

        Returns uint8 in [0, 255], matching the mask convention of load_spatial_mask.
        """
        fill = np.array(self.mask_fill_bgr, dtype=np.int16).reshape(1, 1, -1)
        difference = np.abs(img.astype(np.int16) - fill)
        return (~(difference <= self.mask_color_tolerance).all(axis=2)).astype(np.uint8) * 255

    def get_image_and_label(self, index):
        """Get and return label information from the dataset."""
        label = deepcopy(self.labels[index])  # requires deepcopy() https://github.com/ultralytics/ultralytics/pull/1948
        label.pop('shape', None)  # shape is for rect, remove it
        label['img'], label['ori_shape'], label['resized_shape'] = self.load_image(index)
        if self.use_spatial_mask:
            if self.mask_from_image:
                spatial_mask = self.spatial_masks[index]
                if spatial_mask is None:  # only possible after non-standard external cache mutation
                    spatial_mask = self.derive_spatial_mask(label['img'])
                label['spatial_mask'] = spatial_mask.copy()
                if self.ims[index] is None:  # do not retain masks when the corresponding image is not cached
                    self.spatial_masks[index] = None
            else:
                label['spatial_mask'] = self.load_spatial_mask(index, label['resized_shape'])
        label['ratio_pad'] = (label['resized_shape'][0] / label['ori_shape'][0],
                              label['resized_shape'][1] / label['ori_shape'][1])  # for evaluation
        if self.rect:
            label['rect_shape'] = self.batch_shapes[self.batch[index]]
        return self.update_labels_info(label)

    def __len__(self):
        """Returns the length of the labels list for the dataset."""
        return len(self.labels)

    def update_labels_info(self, label):
        """Custom your label format here."""
        return label

    def build_transforms(self, hyp=None):
        """
        Users can customize augmentations here.

        Example:
            ```python
            if self.augment:
                # Training transforms
                return Compose([])
            else:
                # Val transforms
                return Compose([])
            ```
        """
        raise NotImplementedError

    def get_labels(self):
        """
        Users can customize their own format here.

        Note:
            Ensure output is a dictionary with the following keys:
            ```python
            dict(
                im_file=im_file,
                shape=shape,  # format: (height, width)
                cls=cls,
                bboxes=bboxes, # xywh
                segments=segments,  # xy
                keypoints=keypoints, # xy
                normalized=True, # or False
                bbox_format="xyxy",  # or xywh, ltwh
            )
            ```
        """
        raise NotImplementedError
