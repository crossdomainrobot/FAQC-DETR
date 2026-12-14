# Ultralytics YOLO, AGPL-3.0 license
"""Parameter-free prior support utilities and query selection."""

import torch
import torch.nn.functional as F


def competitive_queries(content_score, prior, num_queries, gain=0.25):
    """All slots compete; constant priors are neutral and memory stays complete."""
    scores = content_score.float()
    count = min(int(num_queries), scores.shape[1])
    if count < 1 or gain < 0:
        raise ValueError('Nonempty queries and nonnegative gain required')
    if prior is None or gain == 0:
        return scores.topk(count, dim=1, sorted=False).indices
    if prior.shape != scores.shape:
        raise ValueError('Prior and score must have equal shape')
    prior = torch.nan_to_num(prior.float(), nan=0., posinf=0., neginf=0.).clamp(0, 1)
    evidence = (prior - prior.mean(1, keepdim=True)).clamp_min(0)
    return (scores + float(gain) * evidence * torch.sigmoid(-scores)).topk(count, dim=1, sorted=False).indices


def pool_support(mask, size, max_mix=0.5):
    """Combine area and maximum evidence without dilating the image-space mask."""
    mask = torch.nan_to_num(mask.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
    average = F.adaptive_avg_pool2d(mask, size)
    maximum = F.adaptive_max_pool2d(mask, size)
    mix = max(0.0, min(float(max_mix), 1.0))
    return average.lerp(maximum, mix)


def coverage_queries(content_score, prior, shapes, num_queries, rescue_queries=48, gain=0.25):
    """Keep content leaders and use a small remainder for distinct prior-supported peaks.

    The query count stays unchanged. Rescue queries must be local score maxima,
    supported by the supplied prior and different from the content leaders.
    If too few such peaks exist, fill with the best remaining content queries.
    Empty/constant priors use the ordinary content ranking, sample by sample.
    All operations remain on the device; there is no CUDA -> CPU synchronization.
    """
    scores = content_score.float()
    nq = min(int(num_queries), scores.shape[1])
    if nq <= 0:
        raise ValueError('query selection requires a nonempty feature pyramid')
    if prior is None or rescue_queries <= 0 or nq < 2:
        baseline = scores.topk(nq, dim=1, sorted=False).indices
        return baseline, scores.new_zeros(scores.shape[0])
    prior = torch.nan_to_num(prior.float(), nan=0.0).clamp(0, 1)
    if prior.shape != scores.shape:
        raise ValueError('query prior and content score must have the same shape')
    guided = scores + float(gain) * (prior - prior.mean(1, keepdim=True))
    baseline = guided.topk(nq, dim=1, sorted=True).indices
    informative = prior.amax(1) - prior.amin(1) > 1e-6
    nr = min(int(rescue_queries), nq // 4)
    core = baseline[:, :nq - nr]
    remaining = guided.scatter(1, core, float('-inf'))
    peaks, start = [], 0
    for height, width in shapes:
        count = int(height) * int(width)
        level = guided[:, start:start + count].reshape(-1, 1, height, width)
        local_max = F.max_pool2d(level, 3, stride=1, padding=1)
        peaks.append((level >= local_max).flatten(1))
        start += count
    if start != scores.shape[1]:
        raise ValueError('pyramid shapes do not match the query score length')
    eligible = torch.cat(peaks, 1) & (prior > 0.05) & torch.isfinite(remaining)
    rescue_score = remaining.masked_fill(~eligible, float('-inf'))
    rescue = rescue_score.topk(nr, dim=1, sorted=True).indices
    real_peak = torch.isfinite(rescue_score.gather(1, rescue))
    peak_mask = torch.zeros_like(eligible).scatter(1, rescue, real_peak)
    fallback = remaining.masked_fill(peak_mask, float('-inf')).topk(nr, dim=1, sorted=True).indices
    fill_order = (~real_peak).long().cumsum(1).sub(1).clamp_min(0)
    rescue = torch.where(real_peak, rescue, fallback.gather(1, fill_order))
    selected = torch.cat((core, rescue), 1)
    use_coverage = informative & real_peak.any(1)
    selected = torch.where(use_coverage[:, None], selected, baseline)
    baseline_mask = torch.zeros_like(eligible).scatter(1, baseline, True)
    changed = (~baseline_mask.gather(1, selected)).float().mean(1)
    return selected, changed.detach()
