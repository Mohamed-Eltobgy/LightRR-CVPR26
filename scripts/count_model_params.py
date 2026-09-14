import argparse
import os
import sys

import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, project_root)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inet', required=True, help='inet name, e.g. LightRR_9M')
    args = parser.parse_args()

    import models.arch as arch

    if args.inet not in arch.__dict__:
        raise ValueError(f'Unknown inet: {args.inet}')

    model = arch.__dict__[args.inet]()
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'inet={args.inet}')
    print(f'params={params} ({params/1e6:.2f}M)')
    print(f'trainable={trainable} ({trainable/1e6:.2f}M)')

    if torch.cuda.is_available():
        device = next(model.parameters()).device
        print(f'device={device}')


if __name__ == '__main__':
    main()
