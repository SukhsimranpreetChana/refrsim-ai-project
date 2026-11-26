"""Decode sampled RGB frames from local FRSim recordings."""
import argparse
import subprocess


def crop_arg(value):
    try:
        x, y, width, height = map(int, value.split(','))
    except ValueError as error:
        raise argparse.ArgumentTypeError('provide left,top,width,height as four integers') from error
    if min(x, y) < 0 or min(width, height) < 1:
        raise argparse.ArgumentTypeError('the crop needs a nonnegative origin and positive size')
    return x, y, width, height


def video_frames(video, fps, size, *, crop=None, seconds=None):
    width, height = size
    frame_bytes = width * height * 3
    filters = [f'fps={fps}:start_time=0:round=up']
    if crop is not None:
        x, y, crop_width, crop_height = crop
        filters.append(f'crop={crop_width}:{crop_height}:{x}:{y}')
    filters.append(f'scale={width}:{height}')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-map', '0:v:0']
    if seconds is not None:
        cmd += ['-t', str(seconds)]
    cmd += ['-vf', ','.join(filters), '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        while frame := process.stdout.read(frame_bytes):
            if len(frame) != frame_bytes:
                raise ValueError('FFmpeg returned an incomplete video frame')
            yield frame
        if process.wait():
            raise ValueError('FFmpeg could not decode the recording with these settings')
