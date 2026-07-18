"""
Export PyTorch landmark MLP weights to JSON for browser inference.
The model is small enough (251KB) to run as pure JavaScript matrix ops.
"""

import torch
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def export():
    model_path = config.MODELS_DIR / "asl_landmark.pth"
    output_dir = config.PROJECT_ROOT / "web" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "model_weights.json"

    print(f"Loading: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    classes = checkpoint['classes']

    print(f"Classes ({len(classes)}): {classes}")
    print(f"State dict keys: {list(state_dict.keys())}")

    # Extract weights with reduced precision for smaller JSON
    weights = {}
    for key, value in state_dict.items():
        arr = value.numpy()
        # Skip num_batches_tracked (not needed for inference)
        if 'num_batches_tracked' in key:
            continue
        # Round to 5 decimal places to reduce file size
        weights[key] = np.round(arr, 5).tolist()
        print(f"  {key}: {arr.shape}")

    output = {
        'classes': classes,
        'architecture': '63->256->128->64->' + str(len(classes)),
        'layers': [
            {'type': 'linear', 'weight': 'net.0.weight', 'bias': 'net.0.bias'},
            {'type': 'batchnorm', 'weight': 'net.1.weight', 'bias': 'net.1.bias',
             'running_mean': 'net.1.running_mean', 'running_var': 'net.1.running_var'},
            {'type': 'relu'},
            {'type': 'linear', 'weight': 'net.4.weight', 'bias': 'net.4.bias'},
            {'type': 'batchnorm', 'weight': 'net.5.weight', 'bias': 'net.5.bias',
             'running_mean': 'net.5.running_mean', 'running_var': 'net.5.running_var'},
            {'type': 'relu'},
            {'type': 'linear', 'weight': 'net.8.weight', 'bias': 'net.8.bias'},
            {'type': 'batchnorm', 'weight': 'net.9.weight', 'bias': 'net.9.bias',
             'running_mean': 'net.9.running_mean', 'running_var': 'net.9.running_var'},
            {'type': 'relu'},
            {'type': 'linear', 'weight': 'net.12.weight', 'bias': 'net.12.bias'},
        ],
        'weights': weights
    }

    with open(output_path, 'w') as f:
        json.dump(output, f)

    size_kb = output_path.stat().st_size / 1024
    print(f"\nExported to: {output_path}")
    print(f"File size: {size_kb:.1f} KB")
    print("Done!")


if __name__ == "__main__":
    export()
