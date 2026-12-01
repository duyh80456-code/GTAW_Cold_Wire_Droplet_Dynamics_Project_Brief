"""Phase 0: metadata audit, calibration check and the go/no-go experiment for one or more videos.

    python scripts/00_audit.py "data/raw/No 26 1500 mms 35mms.mov" [--manual marks.csv]

Writes outputs/audit/<stem>/: metadata.json, preview.png (ROI box, tip, wire axis),
median_roi.png, signals.csv, go_nogo.png, report.json

Time: rates and durations use video.capture_fps from the config. The container's frame rate is
only compared with video.playback_fps (metadata.json: playback_fps_matches_config); it never
replaces capture_fps.
"""
import argparse
import json

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from droplet import audit
from droplet.config import capture_fps, geometry_for, load_config, stem
from droplet.io import iter_frames, load_conditions, parse_video_name, probe
from droplet.stage1.calibration import measure_wire_diameter_px, mm_per_px
from droplet.stage1.extract import median_roi
from droplet.stage1.events import cycle_stats


def preview(video, geom, path):
    _, _, full = next(iter_frames(video))
    img = cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = geom.roi_box
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
    tip = (geom.tip + [x0, y0]).astype(int)
    end = (geom.tip + 80 * geom.wire_dir + [x0, y0]).astype(int)
    cv2.arrowedLine(img, tuple(int(v) for v in tip), tuple(int(v) for v in end), (0, 0, 255), 1)
    cv2.drawMarker(img, tuple(int(v) for v in tip), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
    cv2.putText(img, f"tip {tuple(int(v) for v in tip)}", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1)
    cv2.imwrite(str(path), img)
    z = cv2.resize(img[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(path.with_name("preview_roi_x3.png")), z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--manual", help="CSV with a 'frame' column of hand-marked transfer instants")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fps = capture_fps(cfg)
    playback = float(cfg["video"]["playback_fps"])
    try:
        cond = load_conditions(cfg["paths"]["conditions"])
    except FileNotFoundError:
        cond = None
    for v in args.videos:
        s = stem(v)
        out = _common.ROOT / cfg["paths"]["outputs"] / "audit" / s
        out.mkdir(parents=True, exist_ok=True)
        meta = probe(v)
        meta["name_fields"] = parse_video_name(v)
        meta["capture_fps"] = fps                               # from the config, never from the file
        meta["duration_s"] = meta["decoded_frames"] / fps       # real time
        meta["playback_fps_config"] = playback
        meta["playback_fps_matches_config"] = bool(abs(meta["container_fps"] - playback) < 0.01 * playback)
        if not meta["playback_fps_matches_config"]:
            print(f"WARNING {s}: the container plays at {meta['container_fps']:g} frames/s, the config "
                  f"says playback_fps = {playback:g}. capture_fps = {fps:g} is used regardless.")
        json.dump(meta, open(out / "metadata.json", "w"), indent=2)
        print(json.dumps(meta, indent=2))

        geom = geometry_for(cfg, s)
        preview(v, geom, out / "preview.png")
        med = median_roi(v, geom)
        cv2.imwrite(str(out / "median_roi.png"), med)
        cal = measure_wire_diameter_px(med, geom)
        dw_mm = None
        if cond is not None and s in cond.index and pd.notna(cond.loc[s, "wire_diameter_mm"]):
            dw_mm = float(cond.loc[s, "wire_diameter_mm"])
        cal["wire_diameter_mm"] = dw_mm
        cal["mm_per_px"] = mm_per_px(dw_mm, cal["wire_diameter_px"]) if dw_mm else None

        sig = audit.roi_signals(v, geom, cfg["segmentation"]["classical"])
        flags = audit.detect_auto_events(sig)
        f_pc1, f_flash = audit.pc1_drops(sig["pc1"].to_numpy()), audit.flashes(sig["glare"].to_numpy())
        sig["auto_event"], sig["pc1_drop"], sig["flash"] = flags, f_pc1, f_flash
        sig.to_csv(out / "signals.csv", index=False)
        manual = pd.read_csv(args.manual)["frame"].to_numpy() if args.manual else None
        audit.plot_go_nogo(sig, flags, fps, out / "go_nogo.png", manual, title=s)

        report = {
            "calibration": cal,
            "events_auto": cycle_stats(flags, fps),
            "events_pc1_drop": cycle_stats(f_pc1, fps),
            "events_flash": cycle_stats(f_flash, fps),
            # each flash should sit on a PC1 drop: 'recall' = flashes explained by a drop
            "flash_vs_pc1_drop": audit.compare_with_manual(f_pc1, np.where(f_flash)[0], tol=5),
            "pc1_spectrum": audit.spectrum(sig["pc1"], fps),
            "sawtooth_pc1": audit.sawtooth_score(sig["pc1"].to_numpy(), flags),
            "sawtooth_area": audit.sawtooth_score(sig["area_px"].to_numpy(), flags),
            "manual_vs_auto": audit.compare_with_manual(flags, manual) if manual is not None else None,
        }
        json.dump(report, open(out / "report.json", "w"), indent=2, default=float)
        print(json.dumps(report, indent=2, default=float))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
