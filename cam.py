# cam.py
"""
Generates a synthetic camera calibration file for quick-start use.
The principal point (cx, cy) is set from --width/--height so it matches
the actual capture resolution.  Focal length defaults to 1.2 * max(W, H),
a reasonable approximation for a standard webcam or smartphone camera.

Usage:
    python cam.py                        # default 640x480
    python cam.py --width 672 --height 644  # match your actual frame size
"""
import argparse
import numpy as np
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width",  type=int, default=640, help="Frame width  in pixels")
    ap.add_argument("--height", type=int, default=480, help="Frame height in pixels")
    ap.add_argument("--out",    type=str, default="outputs/camera.npz")
    args = ap.parse_args()

    cx = args.width  / 2.0
    cy = args.height / 2.0
    # Heuristic focal length: 1.2 × longer dimension (good for ~70° diagonal FOV cameras)
    f  = 1.2 * max(args.width, args.height)

    K    = np.array([[f,  0., cx],
                     [0., f,  cy],
                     [0., 0., 1.]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    Path("outputs").mkdir(parents=True, exist_ok=True)
    np.savez(args.out, K=K, dist=dist, reproj_err=0.0,
             frame_width=args.width, frame_height=args.height)

    print(f"Saved {args.out}")
    print(f"  K  : fx=fy={f:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"  dist: all zeros (no lens distortion modelled)")
    print(f"  NOTE: This is a synthetic calibration valid only for {args.width}x{args.height} frames.")
    print(f"        For accurate metric pose, calibrate with calibrate_camera.py.")


if __name__ == "__main__":
    main()
