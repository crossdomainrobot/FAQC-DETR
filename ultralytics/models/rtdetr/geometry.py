"""Consistent inverse geometry using actual loader resize ratios."""


def boxes_to_original(boxes, original_shape, input_shape, resize='letterbox', ratio_pad=None):
    if resize not in {'stretch', 'letterbox'}:
        raise ValueError(resize)
    ih, iw = input_shape
    oh, ow = original_shape[:2]
    if ratio_pad is not None:
        gains, padding = ratio_pad
        gy, gx = float(gains[0]), float(gains[1])
        left, top = float(padding[0]), float(padding[1])
    elif resize == 'stretch':
        gy, gx = ih / oh, iw / ow
        left = top = 0.
    else:
        gy = gx = min(ih / oh, iw / ow)
        left = round((iw - round(ow * gx)) / 2 - .1)
        top = round((ih - round(oh * gy)) / 2 - .1)
    result = boxes.clone()
    result[..., [0, 2]] = (result[..., [0, 2]] - left) / gx
    result[..., [1, 3]] = (result[..., [1, 3]] - top) / gy
    return result
