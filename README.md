# Metal Kitties Cropper

This repository contains scripts to process and digitize drawings on white paper shot in a white canvas. Specifically the "Metal Kitties" (*Металлические коты*) drawing series by the Russian artist and political actionist **Pavel Krisevich**.

The scripts are designed to detect the edges of the paper in high-resolution photographs of the drawings, correct perspective distortion, and crop them with a clean border, preparing them for digital archiving.

## About the Artist and Series

**Pavel Krisevich** is a Russian performance artist known for his high-profile political actions in support of political prisoners. The "Metal Kitties" series features sketches of cats in prison-related settings, reflecting themes from Krisevich's own experiences with the Russian prison.

*   [Metal Kitties series on the artist's website](https://pavelkrisevich.art/gallery/metal-kitties/)
*   [Pavel Krisevich on Wikipedia](https://en.wikipedia.org/wiki/Pavel_Krisevich)
*   [Mediazona coverage of Krisevich](https://zona.media/online/2020/11/06/krisevich)

## Usage

### Prerequisites
```bash
pip install opencv-python numpy
```

### Single File Processing
```bash
python3 canvas-cropper.py image.jpg
```

### Batch Processing
To process a folder of images (configured in the script):
```bash
./batch.sh
```

## How it works
The script uses OpenCV to apply Gaussian blurring and Canny edge detection to find the paper boundaries against a white background. It utilizes contour approximation and convex hull fallbacks to robustly detect the document shape, applies a perspective transform to flatten the image, and saves the result as JPEG.
