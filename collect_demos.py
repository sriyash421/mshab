# collect_demos.py
import sys
from collections import defaultdict

import argparse
import numpy as np
import torch
from gymnasium import spaces
from tqdm import tqdm


import mani_skill.envs
from mani_skill import ASSET_DIR

from mshab.agents.ppo import Agent as PPOAgent
from mshab.agents.sac import Agent as SACAgent
from mshab.envs.make import EnvConfig, make_env
from mshab.envs.planner import CloseSubtask, OpenSubtask, PickSubtask, PlaceSubtask
from mshab.utils.array import recursive_slice, to_tensor
from mshab.utils.config import parse_cfg

from mshab.utils.gen.gen_data_sequential_task import POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS

from maniskill_zarr import ManiSkillZarrWriter


POLICY_KEY = "rl"
POLICY_TYPE = "rl_per_obj"


def _flatten_obs(x, prefix=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{prefix}/{k}" if prefix else k
            out.update(_flatten_obs(v, p))
        return out
    out[prefix] = x
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="tidy_house_mini")
    parser.add_argument("--out_path", type=str, default="datasets/tidy_house_mini/rgb0.zarr")
    parser.add_argument("--num_demos", type=int, default=10)
    parser.add_argument("--num_envs", type=int, default=10)
    parser.add_argument("--episode_length", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_all", action="store_true", help="Save all episodes including failed ones")
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--action_chunk_size", type=int, default=1)
    args = parser.parse_args()


    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_env_cfg = EnvConfig(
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

    envs = make_env(eval_env_cfg, video_path=None, wrappers=[])
    uenv = envs.unwrapped
    obs_space = uenv.single_observation_space
    act_space = uenv.single_action_space

    mshab_ckpt_dir = ASSET_DIR / "mshab_checkpoints"
    if not mshab_ckpt_dir.exists():
        from pathlib import Path
        mshab_ckpt_dir = Path("mshab_checkpoints")

    def get_policy_act_fn(algo_cfg_path, algo_ckpt_path):
        algo_cfg = parse_cfg(default_cfg_path=algo_cfg_path).algo

        if algo_cfg.name == "ppo":
            policy = PPOAgent(eval_obs0, act_space.shape)
            policy.eval()
            policy.load_state_dict(torch.load(algo_ckpt_path, map_location=device)["agent"])
            policy.to(device)
            fn = lambda ob: policy.get_action(ob, deterministic=True)
            fn(to_tensor(eval_obs0, device=device, dtype="float"))
            return fn

        if algo_cfg.name == "sac":
            pixels_obs_space: spaces.Dict = obs_space["pixels"]
            state_obs_space: spaces.Box = obs_space["state"]

            model_pixel_obs_space = {}
            for k, sp in pixels_obs_space.items():
                shape, low, high, dtype = sp.shape, sp.low, sp.high, sp.dtype
                if len(shape) == 4:
                    shape = (shape[0] * shape[1], shape[-2], shape[-1])
                    low = low.reshape((-1, *low.shape[-2:]))
                    high = high.reshape((-1, *high.shape[-2:]))
                model_pixel_obs_space[k] = spaces.Box(low, high, shape, dtype)
            model_pixel_obs_space = spaces.Dict(model_pixel_obs_space)

            policy = SACAgent(
                model_pixel_obs_space,
                state_obs_space.shape,
                act_space.shape,
                actor_hidden_dims=list(algo_cfg.actor_hidden_dims),
                critic_hidden_dims=list(algo_cfg.critic_hidden_dims),
                critic_layer_norm=algo_cfg.critic_layer_norm,
                critic_dropout=algo_cfg.critic_dropout,
                encoder_pixels_feature_dim=algo_cfg.encoder_pixels_feature_dim,
                encoder_state_feature_dim=algo_cfg.encoder_state_feature_dim,
                cnn_features=list(algo_cfg.cnn_features),
                cnn_filters=list(algo_cfg.cnn_filters),
                cnn_strides=list(algo_cfg.cnn_strides),
                cnn_padding=algo_cfg.cnn_padding,
                log_std_min=algo_cfg.actor_log_std_min,
                log_std_max=algo_cfg.actor_log_std_max,
                device=device,
            )
            policy.eval()
            policy.load_state_dict(torch.load(algo_ckpt_path, map_location=device)["agent"])
            policy.to(device)

            fn = lambda ob: policy.actor(ob["pixels"], ob["state"], compute_pi=False, compute_log_pi=False)[0]
            fn(to_tensor(eval_obs0, device=device, dtype="float"))
            return fn

        raise NotImplementedError(algo_cfg.name)

    eval_obs0, _ = envs.reset(seed=args.seed, options=dict(reconfigure=True))

    policies = {}
    for subtask_name, subtask_targs in POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS[POLICY_KEY]["tidy_house_mini"].items():
        policies[subtask_name] = {}
        for targ_name in subtask_targs:
            cfg_path = mshab_ckpt_dir / POLICY_KEY / "tidy_house_mini" / subtask_name / targ_name / "config.yml"
            ckpt_path = mshab_ckpt_dir / POLICY_KEY / "tidy_house_mini" / subtask_name / targ_name / "policy.pt"
            policies[subtask_name][targ_name] = get_policy_act_fn(cfg_path, ckpt_path)

    task_targ_names = set()
    for subtask_name in POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS["rl"]["tidy_house_mini"].keys():
        task_targ_names.update(POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS["rl"]["tidy_house_mini"][subtask_name])

    def act(obs):
        action = torch.zeros(envs.num_envs, *act_space.shape, device=device)

        subtask_pointer = uenv.subtask_pointer.clone()
        subtask_type = uenv.task_ids[torch.clip(subtask_pointer, max=len(uenv.task_plan) - 1)]

        pick_env_idx = subtask_type == 0
        place_env_idx = subtask_type == 1
        navigate_env_idx = subtask_type == 2
        open_env_idx = subtask_type == 3
        close_env_idx = subtask_type == 4

        sapien_obj_names = [None] * uenv.num_envs
        for env_num, subtask_num in enumerate(torch.clip(subtask_pointer, max=len(uenv.task_plan) - 1)):
            subtask = uenv.task_plan[subtask_num]
            if isinstance(subtask, PickSubtask) or isinstance(subtask, PlaceSubtask):
                sapien_obj_names[env_num] = uenv.subtask_objs[subtask_num]._objs[env_num].name
            elif isinstance(subtask, OpenSubtask) or isinstance(subtask, CloseSubtask):
                sapien_obj_names[env_num] = uenv.subtask_articulations[subtask_num]._objs[env_num].name

        targ_names = []
        for sapien_on in sapien_obj_names:
            if sapien_on is None:
                targ_names.append(None)
            else:
                for tn in task_targ_names:
                    if tn in sapien_on:
                        targ_names.append(tn)
                        break

        if (POLICY_TYPE == "rl_per_obj") or torch.any(open_env_idx) or torch.any(close_env_idx):
            tn_env_idxs = {}
            for env_num, tn in enumerate(targ_names):
                tn_env_idxs.setdefault(tn, []).append(env_num)
            for k, v in tn_env_idxs.items():
                m = torch.zeros(uenv.num_envs, dtype=torch.bool, device=device)
                m[v] = True
                tn_env_idxs[k] = m

        def set_subtask_targ_policy_act(subtask_name, subtask_env_idx):
            if (POLICY_TYPE == "rl_per_obj" or subtask_name in ["open", "close"]) and subtask_name != "navigate":
                for tn, targ_env_idx in tn_env_idxs.items():
                    idx = subtask_env_idx & targ_env_idx
                    if torch.any(idx):
                        action[idx] = policies[subtask_name][tn](recursive_slice(obs, idx))
            else:
                action[subtask_env_idx] = policies[subtask_name]["all"](recursive_slice(obs, subtask_env_idx))

        if torch.any(pick_env_idx):
            set_subtask_targ_policy_act("pick", pick_env_idx)
        if torch.any(place_env_idx):
            set_subtask_targ_policy_act("place", place_env_idx)
        if torch.any(navigate_env_idx):
            set_subtask_targ_policy_act("navigate", navigate_env_idx)
        if torch.any(open_env_idx):
            set_subtask_targ_policy_act("open", open_env_idx)
        if torch.any(close_env_idx):
            set_subtask_targ_policy_act("close", close_env_idx)

        return action

    writer = ManiSkillZarrWriter()
    writer.create(args.out_path, env_name="SequentialTask-v0", task=args.task)

    obs, _ = envs.reset(seed=args.seed)
    obs = to_tensor(obs, device=device, dtype="float")

    obs_buf = [defaultdict(list) for _ in range(envs.num_envs)]
    act_buf = [[] for _ in range(envs.num_envs)]
    rew_buf = [[] for _ in range(envs.num_envs)]
    done_buf = [[] for _ in range(envs.num_envs)]
    chunk_buf = [[] for _ in range(envs.num_envs)]
    chunk_step = [0] * envs.num_envs
    chunk_obs = [None] * envs.num_envs

    demo_count = 0
    pbar = tqdm(total=args.num_demos, desc="Collecting demos", unit="demo")

    with torch.inference_mode():
        while demo_count < args.num_demos:
            obs_flat = _flatten_obs(obs)

            for i in range(envs.num_envs):
                if chunk_step[i] == 0:
                    chunk_obs[i] = {k: v[i].detach().cpu().numpy() for k, v in obs_flat.items()}

            a = act(obs)
            if args.noise_scale > 0.0:
                noise = torch.randn_like(a)
                noise = torch.clamp(noise, -1, 1) * args.noise_scale
                a = a * (1 - args.noise_scale + noise)
    
            next_obs, r, term, trunc, infos = envs.step(a)
            done = term | trunc
            r = r.detach().cpu().numpy()
            done_np = done.detach().cpu().numpy()

            for i in range(envs.num_envs):
                chunk_buf[i].append(a[i].detach().cpu().numpy())
                chunk_step[i] += 1

                if chunk_step[i] == args.action_chunk_size or done_np[i]:
                    if chunk_step[i] < args.action_chunk_size:
                        for _ in range(args.action_chunk_size - chunk_step[i]):
                            chunk_buf[i].append(np.zeros_like(a[i].detach().cpu().numpy()))

                    chunked_action = np.concatenate(chunk_buf[i])

                    for k, v in chunk_obs[i].items():
                        obs_buf[i][k].append(v)
                    act_buf[i].append(chunked_action)
                    rew_buf[i].append(r[i])
                    done_buf[i].append(done_np[i])

                    chunk_buf[i].clear()
                    chunk_step[i] = 0

                if done_np[i]:
                    success = infos["final_info"]["success"][i].item()
                    if args.save_all or success:
                        ep_obs = {k: np.stack(v, axis=0) for k, v in obs_buf[i].items()}
                        ep_actions = np.stack(act_buf[i], axis=0).astype(np.float32)
                        ep_rewards = np.asarray(rew_buf[i], dtype=np.float32)
                        ep_dones = np.asarray(done_buf[i], dtype=np.bool_)
                        ep_expert_mask = np.ones((ep_actions.shape[0], 1), dtype=np.bool_)

                        writer.append_episode(ep_obs, ep_actions, ep_rewards, ep_dones, ep_expert_mask)
                        demo_count += 1
                        pbar.update(1)
                        if demo_count >= args.num_demos:
                            break

                    obs_buf[i].clear()
                    act_buf[i].clear()
                    rew_buf[i].clear()
                    done_buf[i].clear()

            obs = to_tensor(next_obs, device=device, dtype="float")

    pbar.close()
    writer.close()
    envs.close()


if __name__ == "__main__":
    main()
