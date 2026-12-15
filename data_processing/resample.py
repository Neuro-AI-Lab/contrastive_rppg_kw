import numpy as np
from scipy.interpolate import interp1d


def resample_frames(frames, x_src, x_dst, chunk_rows=16):
    x_src = np.asarray(x_src, dtype=np.float64)
    keep = np.concatenate(([True], np.diff(x_src) > 0))
    frames, x_src = frames[keep], x_src[keep]
    out = np.empty((len(x_dst),) + frames.shape[1:], dtype=np.uint8)
    for r0 in range(0, frames.shape[1], chunk_rows):
        block = frames[:, r0:r0 + chunk_rows].astype(np.float32)
        vals = interp1d(x_src, block, kind='cubic', axis=0, assume_sorted=True, copy=False)(x_dst)
        out[:, r0:r0 + chunk_rows] = np.clip(np.rint(vals), 0, 255).astype(np.uint8)
    return out
