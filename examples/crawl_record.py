"""Crawl through a peg field and record a tactile dataset.

Lateral undulation needs something to push against, so pegs are where it
works on isotropic friction - and the pegs give the skin plenty of contacts.
Records per control step: time, COM, motor encoders and tendon tensions (what
the robot measures), true bend state (sim only), per-module tile indentation
and contact forces. Saves a few synthetic marker frames from both cameras.

    python examples/crawl_record.py --gait lateral --terrain pegs --seconds 10
    python examples/crawl_record.py --sensorised 0,2,4   # mix soft and rigid modules
"""
import argparse
import os

import numpy as np

from softsnake import SceneConfig, SnakeConfig, SoftSnake, preset
from softsnake.utils import save_png, tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="lateral")
    ap.add_argument("--terrain", default="pegs")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--modules", type=int, default=6)
    ap.add_argument("--sensorised", type=str, default=None)
    ap.add_argument("--out", default="crawl_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = SnakeConfig(n_modules=a.modules)
    if a.sensorised:
        cfg.sensorised = [int(s) for s in a.sensorised.split(",")]
    snake = SoftSnake(cfg, SceneConfig(terrain=a.terrain, indenter=False))
    snake.reset()
    gait = preset(a.gait)

    log = {k: [] for k in ("t", "com", "spool", "tension", "bend")}
    tac_log = {i: {"indent": [], "force": []} for i in snake.tactile}
    frames = []

    def record(s):
        log["t"].append(s.time)
        log["com"].append(s.com())
        log["spool"].append(s.spool_angles())
        log["tension"].append(s.tendon_tensions())
        log["bend"].append(s.bend_state())
        for i, t in s.tactile.items():
            tac_log[i]["indent"].append(t.indentation(s.data))
            tac_log[i]["force"].append(t.contact_forces(s.model, s.data))
        if len(log["t"]) % 50 == 0 and s.tactile:
            row = list(s.tactile_images("ring").values()) + list(s.tactile_images("pod").values())
            frames.append(tile(row, cols=len(row)))

    snake.run_gait(gait, a.seconds, callback=record)
    com = np.array(log["com"])
    print(f"COM travelled {np.round(com[-1] - com[0], 3)} m in {a.seconds} s")
    print(f"peak tendon tension {np.max(log['tension']):.1f} N "
          f"(rated {snake.act_cfg.rated_pull:.0f} N)")
    out = {k: np.array(v) for k, v in log.items()}
    for i, d in tac_log.items():
        out[f"m{i}_indent"] = np.array(d["indent"])
        out[f"m{i}_force"] = np.array(d["force"])
        print(f"module {i}: peak contact {out[f'm{i}_force'].sum(1).max():.2f} N")
    np.savez_compressed(os.path.join(a.out, "crawl_data.npz"), **out)
    if frames:
        save_png(os.path.join(a.out, "tactile_frames.png"), tile(frames, cols=1, pad=6))
    print(f"saved to {a.out}/")


if __name__ == "__main__":
    main()
