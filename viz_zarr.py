# viz_zarr.py
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import zarr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zarr_path", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="datasets/episode_gifs")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--max_episodes", type=int, default=10)
    args = p.parse_args()

    root = zarr.open_group(args.zarr_path, mode="r")
    data = root["data"]
    episode_ends = np.asarray(root["meta"]["episode_ends"], dtype=np.int64)
    
    head = np.asarray(data["obs/fetch_head_rgb"]).transpose(0, 2, 3, 1)  # [T, H, W, C]
    hand = np.asarray(data["obs/fetch_hand_rgb"]).transpose(0, 2, 3, 1)  # [T, H, W, C]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []
    start = 0
    ep_lengths = []
    for ep in range(len(episode_ends)):
        end = int(episode_ends[ep])
        ep_lengths.append(end - start)
        start = end
    print(f"Episode lengths: min {min(ep_lengths)}, max {max(ep_lengths)}, mean {np.mean(ep_lengths)}")
    print(f"Total episodes: {len(episode_ends)}")
    
    start = 0
    num_eps = min(len(episode_ends), args.max_episodes)
    for ep in range(num_eps):
        end = int(episode_ends[ep])

        ep_head = head[start:end]
        ep_hand = hand[start:end]
        ep_frames = [
            np.concatenate([h, w], axis=1) for h, w in zip(ep_head, ep_hand)
        ]  # stack side-by-side
        imageio.mimsave(out_dir / f"episode_{ep:02d}.gif", ep_frames, fps=args.fps)
        all_frames.extend(ep_frames)

        start = end

    imageio.mimsave(out_dir / "all_episodes.gif", all_frames, fps=args.fps)


if __name__ == "__main__":
    main()
