#!/usr/bin/env python3
"""Render the original and refined detections for the illustrated drive segment."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from render_near24_projected import HEIGHT, WIDTH, Frame, read_images, render_frame
from replay_near24_refinement import read_capture, replay
from raybev.geometry import load_cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'root', 'profile', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--frames', type=int, default=80)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    metadata, rows = read_capture(args.capture)
    rows = rows[:args.frames]
    cfg = json.loads(args.profile.read_text())
    predictions, _ = replay(rows, {'original': {}, 'refined': cfg})
    cameras = load_cameras(args.root / 'calibration.json')
    with (args.root / 'manifest.csv').open(newline='') as stream:
        manifest = {row['token']: row for row in csv.DictReader(stream)}
    cmd = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pixel_format', 'bgr24',
           '-video_size', f'{WIDTH}x{2 * HEIGHT}', '-framerate', '2', '-i', 'pipe:0',
           '-an', '-c:v', 'libx264', '-preset', 'fast', '-threads', '2', '-crf', '22',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for index, row in enumerate(rows):
            camera_paths = [args.root / manifest[row['token']][cam.name.lower() + '_path'] for cam in cameras]
            frame = Frame(camera_paths, np.empty((0, 8)), row['token'])
            native, _ = read_images(frame.images, cameras, {}, None)
            panels = []
            for name in predictions:
                detections = predictions[name][index]
                detections = detections[detections[:, 8] >= .10]
                title = (f'{name.title()} | November 27 | Frame {row["frame"]+1}/{metadata["total_frames"]}'
                         f' | Token {row["token"]} | {len(detections)} boxes')
                legend = 'Model score at least 0.10' if name == 'original' else 'Causal host refinement'
                panels.append(render_frame(frame, native, cameras, detections, None, title, legend))
            combined = np.vstack(panels)
            encoder.stdin.write(combined.tobytes())
            if row['frame'] in (8, 62):
                cv2.imwrite(str(args.output.with_name(f'frame_{row["token"]}_comparison.jpg')), combined)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Could not encode the comparison')


if __name__ == '__main__':
    main()
