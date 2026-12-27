#!/usr/bin/env bash
# Synthetic 20 s, 30 fps clip with RGB -> gray IR -> palette IR -> RGB switches.
# Usage: bash make_testdata.sh [outdir]   (needs ffmpeg with libx264)
set -euo pipefail
d=${1:-/tmp/stest}; mkdir -p "$d"; cd "$d"
enc="-c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r 30"
ffmpeg -y -v error -f lavfi -i testsrc2=s=640x360:r=30:d=6 $enc a.mp4                     # rgb
ffmpeg -y -v error -f lavfi -i testsrc2=s=640x360:r=30:d=5 -vf format=gray,format=yuv420p $enc b.mp4  # gray IR
ffmpeg -y -v error -f lavfi -i testsrc2=s=640x360:r=30:d=4 \
  -vf format=gray,format=yuv444p,pseudocolor=p=turbo,format=yuv420p $enc c.mp4             # palette IR
ffmpeg -y -v error -f lavfi -i mandelbrot=s=640x360:r=30 -t 5 $enc d.mp4                  # rgb
printf "file a.mp4\nfile b.mp4\nfile c.mp4\nfile d.mp4\n" > l.txt
ffmpeg -y -v error -f concat -i l.txt -c copy mix.mp4
echo "$d/mix.mp4 (truth: rgb 0-180, ir 180-330, ir_palette 330-450, rgb 450-600; known: default thresholds call the turbo segment rgb)"
