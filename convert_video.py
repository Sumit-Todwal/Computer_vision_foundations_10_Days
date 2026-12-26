import subprocess
import sys
import imageio_ffmpeg

if len(sys.argv) != 3:
    raise SystemExit("Usage: python convert_video.py input.avi output.mp4")

subprocess.run([
    imageio_ffmpeg.get_ffmpeg_exe(),
    "-i", sys.argv[1],
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    sys.argv[2]
], check=True)

print("Conversion completed")