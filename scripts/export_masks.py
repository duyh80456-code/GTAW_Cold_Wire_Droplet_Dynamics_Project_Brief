"""Mask images of the 12 cycles of aligned.npz, for the figures of the paper (CPU only).

    python scripts/export_masks.py /path/to/aligned.npz --out /kaggle/working/masks

Writes to --out:
    masks_mr.npz                  packed masks at half resolution (np.packbits along the last axis),
                                  h, w, cycle index per frame, cycle names, currents, canvas,
                                  detachment frame per cycle; unpack with
                                  np.unpackbits(m, axis=-1)[:, :h*w].reshape(-1, h, w)
    strip_<cycle>.png             10 evenly spaced frames of one cycle + the frames around detachment
    detach_<cycle>.png            frames d-6 .. d+3 around the detachment frame d (every frame)
    all_cycles_mid.png            the middle frame and the frame before detachment of every cycle
    frames_<cycle>/f<NNNN>.png    every frame of the longest cycle (for an animation / sequence figure)
Masks are aligned to the wire tip (the anchor); white = droplet + wire. Detachment = the largest
area drop in the last 25 % of the cycle (same rule as the descriptor tables).
"""
import argparse
from pathlib import Path

import numpy as np

UPSCALE = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(args.npz, allow_pickle=False)
    names, cyc = [str(s) for s in z["names"]], z["cyc"]
    x0, x1, y0, y1 = (int(v) for v in z["canvas"])
    h, w = (y1 - y0) // UPSCALE, (x1 - x0) // UPSCALE
    mr = np.unpackbits(z["mask_mr"], axis=-1)[:, :h * w].reshape(-1, h, w).astype(bool)

    det, frames = {}, {}
    for ci, n in enumerate(names):
        idx = np.where(cyc == ci)[0]
        a = mr[idx].sum((1, 2)).astype(float)
        lo = int(0.75 * len(a))
        drop = a[lo - 1:-1] - a[lo:]
        det[n] = lo + int(np.argmax(drop)) if len(drop) else len(a) - 1
        frames[n] = idx
    np.savez_compressed(out / "masks_mr.npz", mask=np.packbits(mr.reshape(len(mr), -1), axis=-1),
                        h=h, w=w, cyc=cyc, names=np.array(names), current=z["current"],
                        canvas=z["canvas"], detach=np.array([det[n] for n in names]))

    def show(ax, m, title):
        ax.imshow(m, cmap="gray", interpolation="nearest")
        ax.set_title(title, fontsize=7)
        ax.axis("off")

    for ci, n in enumerate(names):
        idx, d = frames[n], det[n]
        sel = np.unique(np.linspace(0, len(idx) - 1, 10).astype(int))
        fig, axs = plt.subplots(1, len(sel), figsize=(1.4 * len(sel), 1.8))
        for ax, t in zip(np.atleast_1d(axs), sel):
            show(ax, mr[idx[t]], f"t={t}" + (" (det)" if t == d else ""))
        fig.suptitle(f"{n}  {int(z['current'][ci])} A  {len(idx)} frames  detachment {d}", fontsize=8)
        fig.savefig(out / f"strip_{n}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        sel = [t for t in range(d - 6, d + 4) if 0 <= t < len(idx)]
        fig, axs = plt.subplots(1, len(sel), figsize=(1.4 * len(sel), 1.8))
        for ax, t in zip(np.atleast_1d(axs), sel):
            show(ax, mr[idx[t]], f"d{t - d:+d}")
        fig.suptitle(f"{n}: frames around detachment (frame {d})", fontsize=8)
        fig.savefig(out / f"detach_{n}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axs = plt.subplots(2, len(names), figsize=(1.3 * len(names), 3.6))
    for ci, n in enumerate(names):
        idx, d = frames[n], det[n]
        show(axs[0, ci], mr[idx[len(idx) // 2]], f"{n}\nmid")
        show(axs[1, ci], mr[idx[max(d - 1, 0)]], "before det")
    fig.savefig(out / "all_cycles_mid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    longest = max(names, key=lambda n: len(frames[n]))
    fd = out / f"frames_{longest}"
    fd.mkdir(exist_ok=True)
    for t, i in enumerate(frames[longest]):
        plt.imsave(fd / f"f{t:04d}.png", mr[i], cmap="gray")
    print(f"{len(names)} cycles, {len(mr)} frames, {h}x{w}; detachment {det}; frames of {longest} -> {fd}")


if __name__ == "__main__":
    main()
