# eval_policy.py
import os
import argparse
import random
from contextlib import nullcontext

import dill
import hydra
import numpy as np
import torch
from tqdm import tqdm
import wandb

import mani_skill.envs  # noqa: F401
from mani_skill import ASSET_DIR

from mshab.envs.make import EnvConfig, make_env

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.base_image_policy import BaseImagePolicy

from diffusion import DiffusionPolicyWrapper


# def _pick_rgb_key(pixels_dict):
#     for k in sorted(pixels_dict.keys()):
#         if "rgb" in k:
#             return k
#     return sorted(pixels_dict.keys())[0]


def _to_uint8_hwc(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.ndim == 3 and x.shape[0] in (1, 3, 4):  # CHW -> HWC
            x = x.permute(1, 2, 0)
        x = x.numpy()
    if x.dtype != np.uint8:
        x = (x * 255.0).clip(0, 255).astype(np.uint8)
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="tidy_house_mini")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--num_trajectories", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--episode_length", type=int, default=700)

    parser.add_argument("--save_video", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default="maniskill_eval")
    parser.add_argument("--wandb_group", type=str, default="default_group")
    parser.add_argument("--exp_name", type=str, default="maniskill_eval")
    parser.add_argument("--iteration", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert os.path.isfile(args.checkpoint), f"Checkpoint file not found: {args.checkpoint}"

    env_cfg = EnvConfig(
        env_id="SequentialTask-v0",
        obs_mode="rgbd",
        num_envs=args.num_envs,
        max_episode_steps=args.episode_length,
        record_video=False,
        info_on_video=False,
        debug_video=False,
        debug_video_gen=False,
        continuous_task=False,
        cat_state=True,
        cat_pixels=False,
        task_plan_fp=(
            ASSET_DIR
            / f"scene_datasets/replica_cad_dataset/rearrange/task_plans/{args.task}/sequential/train/all.json"
        ),
    )
    env = make_env(env_cfg, video_path=None, wrappers=[])

    wandb.init(
        project=args.wandb_project,
        group=args.wandb_group,
        config={
            "task": args.task,
            "checkpoint": args.checkpoint,
            "num_envs": args.num_envs,
            "num_trajectories": args.num_trajectories,
            "seed": args.seed,
            "use_amp": args.use_amp,
            "save_video": args.save_video,
            "episode_length": args.episode_length,
            "exp_name": args.exp_name,
            "iteration": args.iteration,
        },
    )

    payload = torch.load(open(args.checkpoint, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy: BaseImagePolicy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.eval().to(device)

    wrapped = DiffusionPolicyWrapper(policy, device, n_obs_steps=policy.n_obs_steps, num_envs=args.num_envs)

    obs, _ = env.reset(seed=args.seed, options=dict(reconfigure=True))
    reset_ids = torch.arange(args.num_envs, device=device, dtype=torch.long)
    wrapped.reset(reset_ids)

    episodes = 0
    successes = 0
    grasp_successes = 0
    ep_returns = torch.zeros(args.num_envs, device=device, dtype=torch.float32)
    ep_lengths = torch.zeros(args.num_envs, device=device, dtype=torch.int32)
    grasped_flags = torch.zeros(args.num_envs, device=device, dtype=torch.bool)
    chunk_size = None
    # max_steps = 50

    success_video_count = 0
    fail_video_count = 0
    env_frames = [[] for _ in range(args.num_envs)]

    pbar = tqdm(total=args.num_trajectories, desc="Evaluating (Success: 0.00%)", unit="traj")

    while episodes < args.num_trajectories:
        with torch.inference_mode(), (
            torch.autocast(device_type=device.type) if args.use_amp else nullcontext()
        ):
            actions = wrapped.predict_action(obs).to(device)
            if chunk_size is None:
                chunk_size = actions.shape[-1] // 13
                assert actions.shape[-1] % 13 == 0, "Action dimension is not divisible by 13"
            
            ### Printing observations
            # print("Observation keys:", obs.keys())
            # for k in obs:
            #     if isinstance(obs[k], torch.Tensor) and "pose" in k:
            #         print(f"  {k}: shape={obs[k].shape}, dtype={obs[k].dtype}, device={obs[k].device}")
            #         print(obs[k])
            #     # else:
            #         # print(f"  {k}: type={type(obs[k])}")
            # ###

            first_step = ep_lengths == 0
            if torch.any(first_step):
                actions[first_step, :-1] = 0.0
                actions[first_step, -1] = -1.0

            if args.save_video:
                # if isinstance(obs, dict) and "pixels" in obs and isinstance(obs["pixels"], dict):
                frame1 = obs["fetch_head_rgb"]
                frame2 = obs["fetch_hand_rgb"]
                for i in range(args.num_envs):
                    f1 = _to_uint8_hwc(frame1[i])
                    f2 = _to_uint8_hwc(frame2[i])
                    frame = np.concatenate([f1, f2], axis=1)  # side-by-side
                    env_frames[i].append(frame)
                # rgb_key = _pick_rgb_key(obs["pixels"])
                # rgb = obs["pixels"][rgb_key]  # (B, C, H, W) or (B, H, W, C)
                # for i in range(args.num_envs):
                #     env_frames[i].append(_to_uint8_hwc(rgb[i]))
                # else:
                #     frame = env.render()
                #     if isinstance(frame, (list, tuple)):
                #         for i in range(args.num_envs):
                #             env_frames[i].append(frame[i])
                #     else:
                #         env_frames[0].append(frame)
            
            chunked_actions = actions.reshape(args.num_envs, chunk_size, 13)
            for chunk_id in range(chunk_size):
                step_actions = chunked_actions[:, chunk_id, :]
                next_obs, rew, term, trunc, infos = env.step(step_actions)
            done = term | trunc
            grasped_flags |= next_obs["is_grasped"].to(device).bool()

            rew_t = rew if isinstance(rew, torch.Tensor) else torch.as_tensor(rew, device=device)
            ep_returns += rew_t.to(device)
            ep_lengths += 1

            if torch.any(done):
                reset_ids = done.nonzero(as_tuple=False).reshape(-1)
                success_flags = infos["success"].to(device).bool()
                grasp_success_flags = grasped_flags.to(device).bool()
                num_new = int(reset_ids.numel())
                num_succ = int(success_flags[reset_ids].sum().item())

                successes += num_succ
                episodes += num_new
                grasp_successes += int(grasp_success_flags[reset_ids].sum().item())

                for env_id in reset_ids.detach().cpu().tolist():
                    ep_ret = float(ep_returns[env_id].detach().cpu().item())
                    is_success = float(success_flags[env_id].detach().cpu().item())
                    is_grasp_success = float(grasp_success_flags[env_id].detach().cpu().item())
                    ep_length = int(ep_lengths[env_id].detach().cpu().item())
                    video_log = {
                        "eval/episode_return": ep_ret,
                        "eval/success": is_success,
                        "eval/grasp_success": is_grasp_success,
                        "eval/episode_length": ep_length,
                    }

                    if args.save_video and len(env_frames[env_id]) > 0:
                        v = np.asarray(env_frames[env_id], dtype=np.uint8)  # T,H,W,C
                        v = v.transpose(0, 3, 1, 2)  # T,C,H,W
                        if is_success > 0:
                            video_log[f"eval/success_video_{success_video_count}"] = wandb.Video(
                                v, fps=10, format="mp4"
                            )
                            success_video_count += 1
                        else:
                            video_log[f"eval/fail_video_{fail_video_count}"] = wandb.Video(
                                v, fps=10, format="mp4"
                            )
                            fail_video_count += 1
                        env_frames[env_id] = []

                    wandb.log(video_log)

                ep_returns[reset_ids] = 0.0
                ep_lengths[reset_ids] = 0
                grasped_flags[reset_ids] = 0
                wrapped.reset(reset_ids)

                pbar.update(num_new)
                sr = 100.0 * (successes / episodes) if episodes > 0 else 0.0
                pbar.set_description(f"Evaluating (Success: {sr:.2f}%)")

            obs = next_obs

    pbar.close()
    wandb.log(
        {
            "eval/num_episodes": episodes,
            "eval/successful_episodes": successes,
            "eval/success_rate": (successes / episodes) if episodes > 0 else 0.0,
            "eval/grasp_successful_episodes": grasp_successes,
            "eval/grasp_success_rate": (grasp_successes / episodes) if episodes > 0 else 0.0,
        }
    )
    wandb.finish()

    print(f"episodes={episodes} successes={successes} success_rate={successes/episodes:.4f}")
    env.close()


if __name__ == "__main__":
    main()
