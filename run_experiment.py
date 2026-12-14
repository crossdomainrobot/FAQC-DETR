# -*- coding: utf-8 -*-
"""Train, evaluate, benchmark and compare detection methods.

Every action writes to a fresh output directory; existing results are never
overwritten or reused.

Methods (``--method``):
    fixed     proposed model (Focus_A.yaml)
    original  earlier Focus-A architecture (Focus_A_original.yaml)
    owrt      OWRT-DETR reference model (OWRT_reference.yaml)
    capacity  projection-mode ablation (Focus_A_capacity.yaml)
"""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'ultralytics' / 'cfg' / 'models' / 'OWRT'
METHODS = {
    'fixed': 'Focus_A.yaml',
    'original': 'Focus_A_original.yaml',
    'owrt': 'OWRT_reference.yaml',
    'capacity': 'Focus_A_capacity.yaml',
}
METRICS = ['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)',
           'metrics/mAP50-95(B)', 'metrics/mAP50-95-small(B)']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def images(path):
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob('*')
                      if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'})
    if path.suffix.lower() == '.txt':
        return [((path.parent / line.strip()) if not Path(line.strip()).is_absolute() else Path(line.strip())).resolve(strict=True)
                for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    raise ValueError(f'Expected image directory/list: {path}')


def resolve_data(path, need_prior=False, need_test=False):
    """Resolve data YAML paths, validate images/labels/masks and collect hashes."""
    import yaml

    path = Path(path).resolve(strict=True)
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    root = Path(data.get('path', path.parent)).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    data['path'] = str(root)
    if not data.get('names'):
        raise ValueError('Dataset needs names')
    data['nc'] = len(data['names'])
    records = []
    for split in ['train', 'val'] + (['test'] if need_test or data.get('test') else []):
        if not data.get(split):
            raise ValueError(f'Missing {split} split')
        multiple = isinstance(data[split], list)
        entries = data[split] if multiple else [data[split]]
        resolved = []
        for item in entries:
            p = Path(item)
            p = (root / p if not p.is_absolute() else p).resolve(strict=True)
            resolved.append(str(p))
            files = images(p)
            if not files:
                raise ValueError(f'No images in {p}')
            for image in files:
                parts = list(image.parts)
                if 'images' not in parts:
                    raise ValueError(f'YOLO labels require an images path component: {image}')
                parts[len(parts) - 1 - parts[::-1].index('images')] = 'labels'
                label = Path(*parts).with_suffix('.txt')
                records.append({'split': split, 'image': str(image), 'image_sha256': digest(image),
                                'label': str(label), 'label_sha256': digest(label) if label.is_file() else None})
        data[split] = resolved if multiple else resolved[0]
    if need_prior:
        if not data.get('mask_dir') or data.get('mask_from_image', False):
            raise ValueError('Prior model requires independent paired masks via mask_dir')
        base = Path(data['mask_dir'])
        base = (root / base if not base.is_absolute() else base).resolve(strict=True)
        data['mask_dir'] = str(base)
        data['mask_required'] = True
        suffix = data.get('mask_suffix', '.png')
        for row in records:
            image = Path(row['image'])
            candidates = []
            try:
                rel = image.relative_to(root)
                if rel.parts[0] in ('images', 'imgs'):
                    rel = Path(*rel.parts[1:])
                candidates.append((base / rel).with_suffix(suffix))
            except ValueError:
                pass
            candidates.extend([base / image.parent.name / f'{image.stem}{suffix}', base / f'{image.stem}{suffix}'])
            mask = next((p for p in candidates if p.is_file()), None)
            if mask is None:
                raise FileNotFoundError(f'No paired mask for {image}')
            row.update(mask=str(mask), mask_sha256=digest(mask))
    else:
        for key in ['mask_dir', 'mask_required', 'mask_from_image']:
            data.pop(key, None)
    return data, records


def runtime():
    import torch
    torch.set_num_threads(2)
    if hasattr(torch.backends, 'nnpack'):
        torch.backends.nnpack.set_flags(False)
    return torch


def create_model(method, nc):
    """Create a model; capacity copies the same shared initialization before untying."""
    import yaml
    from ultralytics.nn.tasks import RTDETRDetectionModel

    cfg = CONFIG / METHODS['original' if method == 'capacity' else method]
    model = RTDETRDetectionModel(str(cfg), nc=nc, verbose=False)
    if method == 'capacity':
        model.model[-1].decoder.set_value_projection('independent')
        cfg_dict = yaml.safe_load((CONFIG / METHODS[method]).read_text())
        cfg_dict.update(nc=nc, ch=3, yaml_file=str(CONFIG / METHODS[method]))
        model.yaml = cfg_dict
    return model


def load_weights(model, path, torch):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict) and ('ema' in checkpoint or 'model' in checkpoint):
        stored = checkpoint.get('ema') if checkpoint.get('ema') is not None else checkpoint['model']
    else:
        stored = checkpoint
    state = stored.float().state_dict() if isinstance(stored, torch.nn.Module) else stored
    model.load_state_dict(state, strict=True)


def train(a):
    data, records = resolve_data(a.data, a.method != 'owrt')
    a.output.mkdir(parents=True, exist_ok=False)
    import yaml
    torch = runtime()
    from ultralytics.models.rtdetr.train import RTDETRTrainer
    resolved = a.output / 'data.yaml'
    resolved.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    recipe = dict(model=str(CONFIG / METHODS[a.method]), data=str(resolved), epochs=a.epochs,
                  imgsz=a.imgsz, batch=a.batch, nbs=a.batch, device=a.device, workers=a.workers, seed=a.seed,
                  optimizer='AdamW', lr0=1e-4, lrf=1., cos_lr=False, momentum=.9, weight_decay=1e-4,
                  warmup_epochs=2000, warmup_momentum=.8, warmup_bias_lr=0.,
                  hsv_h=.015, hsv_s=.7, hsv_v=.4, degrees=0., translate=.1, scale=.5, shear=0., perspective=0.,
                  flipud=0., fliplr=.5, mosaic=0., mixup=0., copy_paste=0., close_mosaic=0,
                  amp=a.amp, deterministic=False, pretrained=False, patience=a.epochs + 1,
                  cache=False, plots=False, save=True, save_period=-1, rtdetr_resize=a.resize,
                  project=str(a.output.parent), name=a.output.name, exist_ok=True)
    packages = {}
    for name in ['torch', 'torchvision', 'numpy', 'scipy', 'pandas', 'opencv-python-headless', 'timm', 'albumentations']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    save(a.output / 'protocol.json', {
        'method': a.method, 'seed': a.seed, 'recipe': recipe, 'packages': packages,
        'python': sys.version, 'platform': platform.platform(),
        'model_yaml_sha256': digest(CONFIG / METHODS[a.method]),
        'source_sha256': {str(p.relative_to(ROOT)): digest(p)
                          for p in (ROOT / 'ultralytics').rglob('*.py') if '__pycache__' not in p.parts},
        'baseline_scope': 'OWRT-DETR reference architecture with the shared engine, score initialization and preprocessing',
        'capacity_initialization': 'Clone shared initial state before untying; create optimizer afterward' if a.method == 'capacity' else None,
    })
    save(a.output / 'dataset_manifest.json', {'files': records, 'yaml_sha256': digest(a.data)})
    method = a.method

    class ControlledTrainer(RTDETRTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is not None:
                raise ValueError('This protocol starts from scratch; pretrained weights are not accepted')
            return create_model(method, self.data['nc'])

    trainer = ControlledTrainer(overrides=recipe)
    trainer.train()
    save(a.output / 'completed.json', {'epochs': int(trainer.epoch) + 1, 'last': str(trainer.last), 'best': str(trainer.best)})


def evaluate(a):
    if not a.checkpoint:
        raise ValueError('--checkpoint is required')
    data, records = resolve_data(a.data, a.method != 'owrt', True)
    a.output.mkdir(parents=True, exist_ok=False)
    import yaml
    torch = runtime()
    model = create_model(a.method, data['nc'])
    load_weights(model, a.checkpoint, torch)
    model.names = dict(enumerate(data['names'])) if isinstance(data['names'], list) else data['names']
    dataset = a.output / 'data.yaml'
    dataset.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    from ultralytics.models.rtdetr.val import RTDETRValidator
    validator = RTDETRValidator(args=dict(data=str(dataset), split=a.split, device=a.device,
                                          imgsz=a.imgsz, batch=a.batch, workers=a.workers, half=False, plots=False,
                                          rtdetr_resize=a.resize, project=str(a.output.parent), name=a.output.name,
                                          exist_ok=True))
    metrics = validator(model=model)
    save(a.output / 'metrics.json', {
        'method': a.method, 'split': a.split, 'checkpoint_sha256': digest(a.checkpoint),
        'resize': a.resize, 'metrics': {k: float(v) for k, v in metrics.items()}})


def benchmark(a):
    a.output.mkdir(parents=True, exist_ok=False)
    torch = runtime()
    torch.manual_seed(a.seed)
    data, records = resolve_data(a.data, a.method != 'owrt') if a.checkpoint else ({'nc': a.nc}, [])
    start = time.perf_counter()
    model = create_model(a.method, data['nc'])
    if a.checkpoint:
        load_weights(model, a.checkpoint, torch)
    device = torch.device('cpu' if a.device == 'cpu' else ('cuda:' + a.device if a.device.isdigit() else a.device))
    model = model.to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    model.fuse(verbose=False)
    init_ms = (time.perf_counter() - start) * 1000
    image_hash = None
    if a.checkpoint:
        import cv2
        import numpy as np
        from ultralytics.data.base import _imread
        from ultralytics.data.augment import LetterBox
        candidates = [r for r in records if r['split'] == 'val']
        record = candidates[a.seed % len(candidates)]
        raw = _imread(record['image'])
        labels = {'img': raw}
        image_hash = record['image_sha256']
        if a.method != 'owrt':
            prior = _imread(record['mask'], cv2.IMREAD_GRAYSCALE)
            if prior is None or prior.shape != raw.shape[:2]:
                raise ValueError('Image/prior geometry mismatch')
            labels['spatial_mask'] = prior.astype(np.float32) / 255
        sample = LetterBox((a.imgsz, a.imgsz), auto=False, scaleFill=a.resize == 'stretch')(labels=labels)
        image = torch.from_numpy(np.ascontiguousarray(sample['img'][..., ::-1].transpose(2, 0, 1))).unsqueeze(0).float().to(device) / 255
        prior = torch.from_numpy(sample['spatial_mask'][None, None]).to(device) if a.method != 'owrt' else None
    else:
        generator = torch.Generator(device=device).manual_seed(10000 + a.seed)
        image = torch.rand(1, 3, a.imgsz, a.imgsz, generator=generator, device=device)
        prior = torch.zeros(1, 1, a.imgsz, a.imgsz, device=device)
        prior[:, :, a.imgsz // 4:a.imgsz // 4 + 12, a.imgsz // 2:a.imgsz // 2 + 18] = .85
        if a.method == 'owrt':
            prior = None

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def forward():
        return model.predict(image, spatial_mask=prior)[0]

    times = []
    with torch.inference_mode():
        sync()
        start = time.perf_counter()
        out = forward()
        sync()
        first_ms = (time.perf_counter() - start) * 1000
        if not torch.isfinite(out).all():
            raise FloatingPointError('Nonfinite output')
        del out
        for _ in range(a.warmup):
            out = forward()
            sync()
            del out
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(a.runs):
            sync()
            start = time.perf_counter()
            out = forward()
            sync()
            times.append((time.perf_counter() - start) * 1000)
            del out
    gpu_peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024)
    except ImportError:
        import psutil
        rss = getattr(psutil.Process().memory_info(), 'peak_wset', None)
    save(a.output / 'timing.json', {
        'method': a.method, 'seed': a.seed, 'device': str(device), 'torch': torch.__version__,
        'dtype': 'float32', 'threads': 2, 'imgsz': a.imgsz, 'batch': 1, 'parameters': parameters,
        'fused_tensor_bytes': sum(t.numel() * t.element_size() for t in model.state_dict().values()),
        'input_sha256': hashlib.sha256(image.cpu().contiguous().numpy().tobytes()).hexdigest(),
        'checkpoint_sha256': digest(a.checkpoint) if a.checkpoint else None, 'image_sha256': image_hash,
        'prior_sha256': hashlib.sha256(prior.cpu().contiguous().numpy().tobytes()).hexdigest() if prior is not None else None,
        'init_load_fuse_ms': init_ms, 'first_forward_ms': first_ms, 'samples_ms': times,
        'median_ms': statistics.median(times), 'mean_ms': statistics.fmean(times),
        'sd_ms': statistics.stdev(times) if len(times) > 1 else None, 'warmup': a.warmup, 'runs': a.runs,
        'whole_process_peak_rss_bytes': rss, 'cuda_peak_allocated_bytes': gpu_peak,
        'scope': 'Model forward only; prior already available; CPU RSS includes imports/init/caches',
        'trained_checkpoint_loaded': bool(a.checkpoint), 'target_accuracy_measured': False})
    print('Saved', a.output / 'timing.json', flush=True)


def compare(a):
    data, records = resolve_data(a.data, True, True)
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / 'suite.json', {'epochs': a.epochs, 'seeds': a.seeds, 'methods': a.methods,
                                   'resize': a.resize, 'imgsz': a.imgsz, 'primary_checkpoint': 'last',
                                   'test_after_all_training': True})
    jobs = []

    def run(action, method, seed, output, checkpoint=None, split='test'):
        cmd = [sys.executable, str(Path(__file__).resolve()), '--action', action, '--method', method,
               '--data', str(a.data.resolve()), '--output', str(output), '--seed', str(seed), '--epochs', str(a.epochs),
               '--batch', str(a.batch), '--workers', str(a.workers), '--imgsz', str(a.imgsz),
               '--device', a.device, '--resize', a.resize, '--runs', str(a.runs), '--warmup', str(a.warmup),
               '--split', split]
        if a.amp:
            cmd.append('--amp')
        if checkpoint:
            cmd += ['--checkpoint', str(checkpoint)]
        print('RUN', action, method, seed, flush=True)
        with Path(str(output) + '.log').open('x') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Failed; files retained: {output}.log')

    for i, seed in enumerate(a.seeds):
        order = a.methods[i % len(a.methods):] + a.methods[:i % len(a.methods)]
        for method in order:
            output = a.output / f'{method}_seed{seed}'
            run('train', method, seed, output)
            jobs.append((method, seed, output))
    for method, seed, output in jobs:
        for which in ['last', 'best']:
            run('evaluate', method, seed, a.output / f'{method}_seed{seed}_{which}_test', output / 'weights' / f'{which}.pt')
        run('benchmark', method, seed, a.output / f'{method}_seed{seed}_timing', output / 'weights/last.pt')
    summarize(a)


def summarize(a):
    import numpy as np
    import pandas as pd
    from scipy.stats import t, ttest_1samp
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    suite = json.loads((a.output / 'suite.json').read_text())
    methods = suite['methods']
    seeds = suite['seeds']
    epochs = suite['epochs']
    if not {'owrt', 'original', 'fixed'} <= set(methods):
        raise ValueError('Three principal methods required')
    curves = {}
    tests = {}
    timings = {}

    def stat(x):
        x = np.asarray(x, dtype=float)
        mean = float(x.mean())
        sd = float(x.std(ddof=1)) if len(x) > 1 else None
        half = float(t.ppf(.975, len(x) - 1)) * sd / len(x) ** .5 if sd is not None else None
        return {'mean': mean, 'sd': sd, 'ci95': [mean - half, mean + half] if half is not None else None}

    for method in methods:
        curves[method] = []
        tests[method] = []
        timings[method] = []
        for seed in seeds:
            frame = pd.read_csv(a.output / f'{method}_seed{seed}' / 'results.csv')
            frame.columns = frame.columns.str.strip()
            if not np.array_equal(frame['epoch'], np.arange(1, epochs + 1)):
                raise ValueError('Incomplete/duplicate epochs; no cropping allowed')
            values = frame[METRICS].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite metric')
            curves[method].append(values)
            tests[method].append(json.loads((a.output / f'{method}_seed{seed}_last_test/metrics.json').read_text()))
            timings[method].append(json.loads((a.output / f'{method}_seed{seed}_timing/timing.json').read_text()))
    result = {'scope': 'Declared supplied dataset and hardware only', 'checks': {}, 'metrics': {}}
    checks = result['checks']
    checks['full_length'] = epochs >= 150
    checks['five_seeds'] = len(seeds) >= 5
    checks['all_epoch_metrics_strictly_higher'] = bool((np.array(curves['fixed']) - np.array(curves['owrt']) > 0).all())
    pvalues = []
    for index, key in enumerate(METRICS):
        delta = np.array([x['metrics'][key] for x in tests['fixed']]) - np.array([x['metrics'][key] for x in tests['owrt']])
        phases = {}
        for label, start, end in [('early', 1, 10), ('transition', 11, 20), ('middle', 21, 50), ('late', 51, epochs)]:
            if start <= epochs:
                phases[label] = stat((np.array(curves['fixed']) - np.array(curves['owrt']))[:, start - 1:min(end, epochs), index].mean(1))
        p = float(ttest_1samp(delta, 0, alternative='greater').pvalue) if len(seeds) > 1 and delta.std() > 0 else None
        pvalues.append(p)
        result['metrics'][key] = {
            'test_by_method': {m: stat([x['metrics'][key] for x in tests[m]]) for m in methods},
            'fixed_minus_owrt': stat(delta), 'p_one_sided': p, 'phases': phases}
    ci = lambda x: x['ci95'] is not None and x['ci95'][0] > 0
    checks['all_final_accuracy_ci_positive'] = all(ci(x['fixed_minus_owrt']) for x in result['metrics'].values())
    ordered = sorted(v for v in pvalues if v is not None)
    checks['all_accuracy_holm_significant'] = len(ordered) == 5 and all(v <= .05 / (5 - i) for i, v in enumerate(ordered))
    speed = []
    memory = []
    for i, seed in enumerate(seeds):
        base = timings['owrt'][i]
        fixed = timings['fixed'][i]
        speed.append(fixed['median_ms'] - base['median_ms'])
        field = 'cuda_peak_allocated_bytes' if base['cuda_peak_allocated_bytes'] is not None and fixed['cuda_peak_allocated_bytes'] is not None else 'whole_process_peak_rss_bytes'
        if base[field] is not None and fixed[field] is not None:
            memory.append(fixed[field] - base[field])
    result['latency_difference_ms'] = stat(speed)
    result['memory_difference_bytes'] = stat(memory) if len(memory) == len(seeds) else None
    below = lambda x: x is not None and x['ci95'] is not None and x['ci95'][1] < 0
    checks['all_latencies_lower_with_ci'] = all(x < 0 for x in speed) and below(result['latency_difference_ms'])
    checks['all_memories_lower_with_ci'] = len(memory) == len(seeds) and all(x < 0 for x in memory) and below(result['memory_difference_bytes'])
    checks['smaller_parameters_and_state'] = all(timings['fixed'][i]['parameters'] < timings['owrt'][i]['parameters'] and timings['fixed'][i]['fused_tensor_bytes'] < timings['owrt'][i]['fused_tensor_bytes'] for i in range(len(seeds)))
    checks['trained_real_image_forward'] = all(x['trained_checkpoint_loaded'] and x['image_sha256'] is not None for m in methods for x in timings[m])
    checks['same_input_and_hardware'] = all(len({(timings[m][i]['input_sha256'], timings[m][i]['device'], timings[m][i]['torch'], timings[m][i]['imgsz'], timings[m][i]['dtype']) for m in methods}) == 1 for i in range(len(seeds)))
    checks['same_last_checkpoint_for_test_and_timing'] = all(tests[m][i]['checkpoint_sha256'] == timings[m][i]['checkpoint_sha256'] for m in methods for i in range(len(seeds)))
    result['protocol_checks_passed'] = all(checks.values())
    result['failed_checks'] = [k for k, v in checks.items() if not v]
    result['note'] = 'CPU RSS is lifecycle peak. External prior generation and preprocessing are excluded. No universal hardware/dataset claim.'
    save(a.output / 'summary.json', result)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for index, (key, axis) in enumerate(zip(METRICS, axes.flat)):
        for method in methods:
            values = np.array(curves[method])[:, :, index]
            mean = values.mean(0)
            sd = values.std(0, ddof=1) if len(seeds) > 1 else np.zeros(epochs)
            x = np.arange(1, epochs + 1)
            axis.plot(x, mean, label=method)
            axis.fill_between(x, mean - sd, mean + sd, alpha=.12)
        for boundary in [10, 20, 50]:
            axis.axvline(boundary, color='grey', linestyle=':', linewidth=.8)
        axis.set(title=key, xlabel='epoch')
        axis.grid(alpha=.2)
    axes.flat[-1].axis('off')
    axes.flat[0].legend()
    fig.suptitle('Full validation trajectories; mean +/- sample SD across seeds')
    fig.savefig(a.output / 'full_validation_curves.png', dpi=160)
    plt.close(fig)
    print(json.dumps({'protocol_checks_passed': result['protocol_checks_passed'], 'failed_checks': result['failed_checks']}, indent=2))


def main(default_method='fixed', default_action='train'):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--action', choices=['train', 'evaluate', 'benchmark', 'compare', 'summarize'], default=default_action)
    p.add_argument('--method', choices=list(METHODS), default=default_method)
    p.add_argument('--data', type=Path, default=ROOT / 'sds_data_exp_recal.yaml')
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--methods', choices=list(METHODS), nargs='+', default=['owrt', 'original', 'fixed', 'capacity'])
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--nc', type=int, default=1)
    p.add_argument('--resize', choices=['stretch', 'letterbox'], default='stretch')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--runs', type=int, default=20)
    a = p.parse_args()
    if a.epochs < 1 or a.batch < 1 or a.imgsz % 32 or a.runs < 1 or a.warmup < 0:
        raise ValueError('Invalid experiment size/length')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.methods)) != len(a.methods):
        raise ValueError('Duplicate seeds/methods')
    a.output = (a.output or ROOT / 'runs' / f'{a.method}_{a.action}_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    {'train': train, 'evaluate': evaluate, 'benchmark': benchmark, 'compare': compare, 'summarize': summarize}[a.action](a)


if __name__ == '__main__':
    main()
