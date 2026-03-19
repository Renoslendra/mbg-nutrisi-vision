# Dataset Information

## Source
- **Platform**: [Roboflow Universe](https://universe.roboflow.com/destiiii/mbg-object-detection-2/dataset/1)
- **Workspace**: destiiii
- **Project**: mbg-object-detection-2 v1
- **Exported**: February 6, 2026
- **License**: CC BY 4.0

## Statistics
- **Total images**: 2,429
- **Annotation format**: YOLOv8
- **Classes** (4): `buah`, `lauk`, `makanan_pokok`, `sayur`

## Pre-processing
- Auto-orientation of pixel data (with EXIF-orientation stripping)
- Resize to 640×640 (Stretch)

## Augmentation (3 versions per source image)
- 50% probability of horizontal flip
- 50% probability of vertical flip
- Equal probability of one of the following 90° rotations: none, clockwise, counter-clockwise
- Randomly crop between 0 and 20% of the image
- Random rotation of between −15 and +15 degrees
- Random shear of between −10° to +10° horizontally and −10° to +10° vertically
- Random brightness adjustment of between −15 and +15%
- Random exposure adjustment of between −10 and +10%
- Random Gaussian blur of between 0 and 2.5 pixels
- Salt and pepper noise applied to 0.1% of pixels
