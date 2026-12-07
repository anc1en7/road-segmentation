# Road Segmentation with U-Net

Detect road pixels in a front-facing camera image and save a green overlay at the original resolution. This project trains a TensorFlow/Keras U-Net on the KITTI Road dataset and includes a trained checkpoint for single-image inference.

## Run on an image

Use Python 3.12. From the repository root, install the dependencies in a virtual environment, then pass an image path to the overlay command.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
python index.py overlay path/to/road.jpg outputs/overlay.png
```

The overlay command uses `refined_road_unet.keras` by default. Use `--checkpoint` to choose another model. Single-image inference works without downloading KITTI.

## Validation results

| Checkpoint | Road IoU | Dice |
| --- | ---: | ---: |
| Original (`best_road_unet.keras`) | 0.1728 | 0.2947 |
| Refined (`refined_road_unet.keras`) | **0.2928** | **0.4530** |

Both rows use the same 58-image validation split, stratified by KITTI scene category with seed 42. The script thresholds road probabilities at 0.5 and pools labeled pixels across the split for each score. These are local image-space validation scores. KITTI evaluates its official benchmark in bird’s-eye view.

## Train and evaluate

Download the base kit from the [KITTI Road/Lane Detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_road.php). Place its labeled training files in this layout:

```text
Images/
└── training/
    ├── image_2/       # RGB input frames
    └── gt_image_2/    # Color-coded ground truth
```

The loader matches each input frame to its corresponding `*_road_*.png` file. It uses magenta pixels as road, red pixels as background, and excludes black unlabeled pixels. Training uses 128 × 128 inputs, binary cross-entropy plus Dice loss, and Adam. The training command saves the checkpoint with the lowest validation loss.

```sh
python index.py train --epochs 5 --checkpoint outputs/road_unet.keras
python index.py evaluate --checkpoint outputs/road_unet.keras
python index.py evaluate --checkpoint best_road_unet.keras
```

Run `python index.py --help` to see all commands.
