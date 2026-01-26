# collect_demos.py
import os
import sys
from collections import defaultdict

import argparse
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from tqdm import tqdm
import cv2


import mani_skill.envs
from mani_skill import ASSET_DIR
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

from mshab.agents.ppo import Agent as PPOAgent
from mshab.agents.sac import Agent as SACAgent
from mshab.envs.make import EnvConfig, make_env
from mshab.envs.planner import CloseSubtask, OpenSubtask, PickSubtask, PlaceSubtask
from mshab.utils.array import recursive_slice, to_tensor
from mshab.utils.config import parse_cfg

from mshab.utils.gen.gen_data_sequential_task import POLICY_TYPE_TASK_SUBTASK_TO_TARG_IDS

from maniskill_zarr import ManiSkillZarrWriter
import imageio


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


class ManipulationSkillWrapperEnv(gym.Wrapper):
    def __init__(self, env, policies):
        super().__init__(env)
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.uenv = env.unwrapped
        self.pick_subtask_policy = policies["pick"]["003_cracker_box"]
        
        self.target_object_ids = self.uenv.subtask_objs[1].per_scene_id
        self.hand_iou_threshold = 0.05
        self.head_iou_threshold = 0.001
        self.device = self.uenv.device

    def reset(self, seed=None, options=dict()):
        return self.env.reset(seed=seed, options=options)
    
    def execute_subtask_action(self, obs, env_masks):
        """Execute pick subtask only for masked envs. Returns frames collected during execution."""
        frames = [[] for _ in range(self.env.num_envs)]
        current_grasp = obs["is_grasped"]

        # If no envs need subtask execution, return immediately
        if env_masks.sum() == 0:
            return obs, torch.zeros(self.env.num_envs, device=self.device), \
                   torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device), \
                   torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device), \
                   {'subtask_frames': frames}
        
        # Track which envs are still active in subtask
        active_masks = env_masks.clone()
        
        # Store last known obs/reward/term/trunc for envs that finish early
        final_obs = obs
        final_reward = torch.zeros(self.env.num_envs, device=self.device)
        final_terminated = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        final_truncated = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        final_info = {}
        
        for step in range(200):
            obs_tensor = to_tensor(obs, device=self.device, dtype="float")
            actions = torch.zeros((self.env.num_envs, 13), device=self.device)
            
            # Only compute actions for active envs
            active_indices = torch.where(active_masks)[0]
            if len(active_indices) > 0:
                actions[active_indices] = self.pick_subtask_policy(
                    recursive_slice(obs_tensor, active_indices)
                )
            
            obs, reward, terminated, truncated, info = self.env.step(actions)
            current_grasp = current_grasp | obs["is_grasped"]
            
            # Collect frames for active envs
            for idx in active_indices:
                i = idx.item()
                frame = torch.cat((obs['fetch_head_rgb'][i], obs['fetch_hand_rgb'][i]), dim=2)
                frames[i].append(frame)
            
            # Update final state for envs that just finished
            just_finished = active_masks & (terminated | truncated)
            for idx in torch.where(just_finished)[0]:
                i = idx.item()
                final_reward[i] = reward[i]
                final_terminated[i] = terminated[i]
                final_truncated[i] = truncated[i]
            
            # Update active masks
            active_masks = active_masks & (~(terminated | truncated))
            
            if active_masks.sum() == 0:
                break
        
        # For envs that were active till the end, use the last values
        still_active_at_end = env_masks & (~final_terminated) & (~final_truncated)
        final_reward[still_active_at_end] = reward[still_active_at_end]
        final_terminated[still_active_at_end] = terminated[still_active_at_end]
        final_truncated[still_active_at_end] = truncated[still_active_at_end]
        
        info['subtask_frames'] = frames
        info['grasped'] = current_grasp
        return obs, final_reward, final_terminated, final_truncated, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        hand_seg = observation["fetch_hand_seg"].squeeze(-1)
        head_seg = observation["fetch_head_seg"].squeeze(-1)
        hand_mask = (hand_seg == self.target_object_ids.view(-1, 1, 1)).float().mean(dim=(1, 2))
        head_mask = (head_seg == self.target_object_ids.view(-1, 1, 1)).float().mean(dim=(1, 2))
        # grasped = observation["is_grasped"].to(self.device).bool()
        grasped = observation["is_grasped"]

        # execute_subtasks = (hand_mask > self.hand_iou_threshold) & \
        #                    (head_mask > self.head_iou_threshold) & \
        #                    (~(terminated | truncated))
        execute_subtasks = self.uenv.subtask_pointer == 1
        
        # Initialize subtask_frames for all envs
        info['subtask_frames'] = [[] for _ in range(self.env.num_envs)]
        
        # Only execute subtask if at least one env needs it
        if execute_subtasks.any():
            # Add first frame before subtask execution
            for i in torch.where(execute_subtasks)[0]:
                idx = i.item()
                first_frame = torch.cat((observation['fetch_head_rgb'][idx], 
                                         observation['fetch_hand_rgb'][idx]), dim=2)
                info['subtask_frames'][idx].append(first_frame)
            
            new_obs, sub_reward, sub_term, sub_trunc, sub_info = \
                self.execute_subtask_action(observation, execute_subtasks)
            grasped = grasped | sub_info["grasped"]
            
            # Merge results: only update envs that executed subtask
            for i in torch.where(execute_subtasks)[0]:
                idx = i.item()
                # Extend frames from subtask execution
                info['subtask_frames'][idx].extend(sub_info['subtask_frames'][idx])
                # Add final frame
                last_frame = torch.cat((new_obs['fetch_head_rgb'][idx], 
                                        new_obs['fetch_hand_rgb'][idx]), dim=2)
                info['subtask_frames'][idx].append(last_frame)
            
            # Update observation for envs that executed subtask
            for key in observation:
                if isinstance(observation[key], torch.Tensor):
                    observation[key][execute_subtasks] = new_obs[key][execute_subtasks]
                elif isinstance(observation[key], dict):
                    for k2 in observation[key]:
                        if isinstance(observation[key][k2], torch.Tensor):
                            observation[key][k2][execute_subtasks] = new_obs[key][k2][execute_subtasks]
            
            # Update reward/term/trunc for envs that executed subtask
            reward[execute_subtasks] = sub_reward[execute_subtasks]
            terminated[execute_subtasks] = sub_term[execute_subtasks]
            truncated[execute_subtasks] = sub_trunc[execute_subtasks]
            
            # Merge info from subtask (including final_info if present)
            for key in sub_info:
                if key != 'subtask_frames':
                    info[key] = sub_info[key]

        info['hand_mask'] = hand_mask
        info['head_mask'] = head_mask
        info['grasped'] = grasped
        return observation, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="tidy_house_mini")
    parser.add_argument("--out_path", type=str, default="datasets/tidy_house_mini/rgb0.zarr")
    parser.add_argument("--num_demos", type=int, default=10)
    parser.add_argument("--num_envs", type=int, default=3)
    parser.add_argument("--episode_length", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_all", action="store_true", help="Save all episodes including failed ones")
    parser.add_argument("--noise_scale", type=float, default=0.0)
    parser.add_argument("--action_chunk_size", type=int, default=2)
    parser.add_argument("--save_video", action="store_true", help="Save videos of the demonstrations")
    args = parser.parse_args()


    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_env_cfg = EnvConfig(
        env_id="SequentialTask-v0",
        obs_mode="rgb+depth+segmentation",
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

    envs = ManipulationSkillWrapperEnv(envs, policies)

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
    grasped_flags = torch.zeros(envs.num_envs, device=device, dtype=torch.bool)
    
    if args.save_video:
        env_frames = [[] for _ in range(envs.num_envs)]
        hand_iou = torch.zeros(envs.num_envs)
        head_iou = torch.zeros(envs.num_envs)
        video_path = "videos"
        video_count = 0
        os.makedirs(video_path, exist_ok=True)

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
            
            if args.save_video:
                for i in range(envs.num_envs):
                    frame = torch.cat((obs["fetch_head_rgb"][i], obs["fetch_hand_rgb"][i]), dim=2).detach().cpu().numpy()
                    # CHW to HWC
                    frame = np.transpose(frame, (1, 2, 0))
                    # resize frame from 128 x 256 to 256 x 512
                    frame = cv2.resize(frame, (512, 256))

                    # write demo count on the frame
                    frame = np.ascontiguousarray(frame[:, :, :]).astype(np.uint8)
                    cv2.putText(frame, f"Demo: {demo_count+1}/{args.num_demos}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    # write action on the frame
                    action_str = ','.join([f"{x:.2f}" for x in a[0].detach().cpu().numpy()])
                    cv2.putText(frame, f"Action: {action_str}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    # write head and hand iou on the frame
                    cv2.putText(frame, f"Head IoU: {head_iou[i].item():.3f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    cv2.putText(frame, f"Hand IoU: {hand_iou[i].item():.3f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    env_frames[i].append(frame)


            next_obs, r, term, trunc, infos = envs.step(a)
            grasped_flags = grasped_flags | infos['grasped'].squeeze(-1)
            head_iou = infos['head_mask']
            hand_iou = infos['hand_mask']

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
                    grasp_success = grasped_flags[i].item()
                    grasped_flags[i] = False
                    if args.save_video:
                        video_file = os.path.join(video_path, f"demo_{video_count+1}_{'success' if success else 'fail'}_{'grasp_success' if grasp_success else 'grasp_fail'}.mp4")
                        video_count += 1
                        subtask_frames = infos['subtask_frames'][i]
                        if len(subtask_frames) > 0:
                            for sf in subtask_frames:
                                sf = sf.detach().cpu().numpy()
                                # CHW to HWC
                                sf = np.transpose(sf, (1, 2, 0))
                                # resize frame from 128 x 256 to 256 x 512
                                sf = cv2.resize(sf, (512, 256))
                                env_frames[i].append(sf)

                        imageio.mimwrite(video_file, env_frames[i], fps=10)
                        env_frames[i].clear()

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
