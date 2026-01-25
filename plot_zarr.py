# traj_gif.py
import argparse

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr


def triangle_xy(x, y, yaw, size):
    pts = np.array([[size, 0.0], [-0.6 * size, 0.45 * size], [-0.6 * size, -0.45 * size]])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    pts = pts @ R.T
    pts[:, 0] += x
    pts[:, 1] += y
    return pts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zarr_path", type=str, required=True)
    p.add_argument("--out_path", type=str, default="datasets/traj.gif")
    p.add_argument("--num_eps", type=int, default=100)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()

    root = zarr.open_group(args.zarr_path, mode="r")
    data = root["data"]
    ends = np.asarray(root["meta"]["episode_ends"], dtype=np.int64)
    for k in sorted(data['obs'].keys()):
        try:
            print(k, data['obs'][k].shape)
        except:
            for k1 in sorted(data['obs'][k].keys()):
                print(f"{k}/{k1}", data['obs'][k][k1].shape)
    # print([(k,data['obs'][k].shape) for k in sorted()])

    bp = np.asarray(data["obs/base_pose"])  # (T,3) where [:,0]=x, [:,1]=y, [:,2]=yaw
    start = 0
    eps = []
    for i in range(min(args.num_eps, len(ends))):
        end = int(ends[i])
        eps.append(bp[start:end])
        start = end

    max_T = max(e.shape[0] for e in eps)
    all_xy = np.concatenate([e[:, :2] for e in eps], axis=0)
    xmin, ymin = all_xy.min(axis=0)
    xmax, ymax = all_xy.max(axis=0)
    pad = 0.05 * max(xmax - xmin, ymax - ymin)
    xmin -= pad
    xmax += pad
    ymin -= pad
    ymax += pad

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=140)
    tri_size = 0.02 * max(xmax - xmin, ymax - ymin)

    writer = imageio.get_writer(args.out_path, mode="I", fps=args.fps)
    for t in range(0, max_T, args.stride):
        ax.clear()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks([])
        ax.set_yticks([])

        for i, ep in enumerate(eps):
            c = colors[i % len(colors)]
            if t <= 0:
                tt = 0
            else:
                tt = min(t, ep.shape[0] - 1)
                ax.plot(ep[: tt + 1, 0], ep[: tt + 1, 1], linewidth=1.0, alpha=0.6, color=c)

            if t < ep.shape[0]:
                x, y, yaw = ep[t, 0], ep[t, 1], ep[t, 2]
                pts = triangle_xy(x, y, yaw, tri_size)
                ax.fill(pts[:, 0], pts[:, 1], color=c, alpha=0.9)

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        writer.append_data(frame)

    writer.close()
    plt.close(fig)


if __name__ == "__main__":
    main()
