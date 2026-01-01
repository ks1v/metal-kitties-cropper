#!/bin/bash

RAW_DIR="/Users/ks1v/Stage/metal-kitties/raw"
SCRIPT="/Users/ks1v/git/metal-kitties-cropper/canvas-cropper.py"

for file in "$RAW_DIR"/*; do
    if [[ "$file" =~ \.(jpg|jpeg|png|JPG|JPEG|PNG)$ ]]; then
        if [[ "$file" != *"_clean"* ]]; then
            python3 "$SCRIPT" "$file"
        fi
    fi
done
