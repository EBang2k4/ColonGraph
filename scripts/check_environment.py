#!/usr/bin/env python3
"""Validate the SC16 training runtime and its two native CUDA extensions."""
import argparse
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--strict-versions', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / 'docs/tested_environment.json').read_text())
    required = ('numpy', 'scipy', 'Pillow', 'opencv-python', 'matplotlib',
                'plyfile', 'pytorch-msssim', 'tqdm', 'imageio', 'fpsample',
                'open3d', 'torch', 'torchvision')
    report = dict(python=sys.version.split()[0], executable=sys.executable,
                  packages={}, extensions={}, version_differences=[])
    errors = []
    if sys.version_info < (3, 9):
        errors.append('Python >=3.9 is required')
    for name in required:
        try:
            actual = importlib.metadata.version(name)
            report['packages'][name] = actual
            if actual != expected['packages'].get(name):
                report['version_differences'].append(
                    f"{name}: reference {expected['packages'].get(name)}, installed {actual}")
        except importlib.metadata.PackageNotFoundError:
            errors.append(f'Missing package: {name}')
    for name in ('torch', 'simple_knn._C', 'diff_gaussian_rasterization._C'):
        try:
            module = importlib.import_module(name)
            report['extensions'][name] = str(module.__file__)
        except Exception as exc:
            errors.append(f'Cannot import {name}: {exc}')
    if 'torch' in sys.modules:
        import torch
        report['torch_cuda'] = torch.version.cuda
        report['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if not torch.cuda.is_available():
            errors.append('No CUDA device is available to Torch')
        else:
            for device in range(torch.cuda.device_count()):
                try:
                    x = torch.ones(4, device=f'cuda:{device}', requires_grad=True)
                    x.square().sum().backward()
                    assert torch.equal(x.grad, torch.full_like(x, 2))
                except Exception as exc:
                    errors.append(f'CUDA {device} arithmetic/backward failed: {exc}')
    if args.strict_versions:
        errors.extend(report['version_differences'])
        if sys.version_info[:2] != (3, 9):
            errors.append('Reference runtime uses Python 3.9')
    report.update(pass_=not errors, errors=errors)
    rendered = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end='')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
