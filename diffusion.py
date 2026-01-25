# diffusion.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import torch


def _get_by_path(d: Dict[str, Any], key: str):
    cur = d
    for p in key.split("/"):
        cur = cur[p]
    return cur


class ObservationHistoryManager(ABC):
    def __init__(self, num_envs: int, n_obs_steps: int, device: torch.device):
        self.num_envs = num_envs
        self.n_obs_steps = n_obs_steps
        self.device = device
        self.history = None
        self.needs_init = set()

    @abstractmethod
    def initialize(self, processed_obs: Dict[str, torch.Tensor]):
        pass

    @abstractmethod
    def update(self, processed_obs: Dict[str, torch.Tensor]):
        pass

    @abstractmethod
    def get_batch(self, env_indices: List[int]) -> Dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def reset_envs(self, env_indices: List[int]):
        pass


class LowDimObservationHistory(ObservationHistoryManager):
    def initialize(self, processed_obs: Dict[str, torch.Tensor]):
        obs_shape = processed_obs["obs"].shape
        self.history = torch.zeros(
            (self.num_envs, self.n_obs_steps, obs_shape[-1]),
            device=self.device,
            dtype=processed_obs["obs"].dtype,
        )

    def update(self, processed_obs: Dict[str, torch.Tensor]):
        if self.history is None:
            self.initialize(processed_obs)

        if self.needs_init:
            for env_idx in list(self.needs_init):
                first_obs = processed_obs["obs"][env_idx : env_idx + 1]
                for t in range(self.n_obs_steps):
                    self.history[env_idx, t] = first_obs[0]
                self.needs_init.remove(env_idx)

        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1] = processed_obs["obs"]

    def get_batch(self, env_indices: List[int]) -> Dict[str, torch.Tensor]:
        return {"obs": self.history[env_indices]}

    def reset_envs(self, env_indices: List[int]):
        for i in env_indices:
            self.needs_init.add(i)


class ImageObservationHistory(ObservationHistoryManager):
    def __init__(self, num_envs: int, obs_keys: List[str], n_obs_steps: int, device: torch.device):
        super().__init__(num_envs, n_obs_steps, device)
        self.obs_keys = obs_keys

    def initialize(self, processed_obs: Dict[str, torch.Tensor]):
        self.history = {}
        for key in self.obs_keys:
            obs_shape = processed_obs[key].shape
            self.history[key] = torch.zeros(
                (self.num_envs, self.n_obs_steps) + obs_shape[1:],
                device=self.device,
                dtype=processed_obs[key].dtype,
            )

    def update(self, processed_obs: Dict[str, torch.Tensor]):
        if self.history is None:
            self.initialize(processed_obs)

        if self.needs_init:
            for env_idx in list(self.needs_init):
                for key in self.obs_keys:
                    first_obs = processed_obs[key][env_idx : env_idx + 1]
                    for t in range(self.n_obs_steps):
                        self.history[key][env_idx, t] = first_obs[0]
                self.needs_init.remove(env_idx)

        for key in self.obs_keys:
            self.history[key][:, :-1] = self.history[key][:, 1:]
            self.history[key][:, -1] = processed_obs[key]

    def get_batch(self, env_indices: List[int]) -> Dict[str, torch.Tensor]:
        return {k: self.history[k][env_indices] for k in self.obs_keys}

    def reset_envs(self, env_indices: List[int]):
        for i in env_indices:
            self.needs_init.add(i)


class ImageObservationSequence(ImageObservationHistory):
    def initialize(self, processed_obs: Dict[str, torch.Tensor]):
        self.history = {k: [[] for _ in range(self.num_envs)] for k in self.obs_keys}

    def update(self, processed_obs: Dict[str, torch.Tensor]):
        if self.history is None:
            self.initialize(processed_obs)

        if self.needs_init:
            for env_idx in list(self.needs_init):
                for k in self.obs_keys:
                    self.history[k][env_idx].clear()
                self.needs_init.remove(env_idx)

        for k in self.obs_keys:
            x = processed_obs[k]
            # for idx, env_idx in enumerate(env_indices):
            for env_idx in range(self.num_envs):
                self.history[k][env_idx].append(x[env_idx].detach().clone())

    def get_batch(self, env_indices: List[int]) -> Dict[str, torch.Tensor]:
        lengths = [len(self.history[self.obs_keys[0]][e]) for e in env_indices]
        max_len = max(lengths) if lengths else 0
        lengths_t = torch.tensor(lengths, device=self.device)
        attention_mask = (
            torch.arange(max_len, device=self.device).unsqueeze(0) < lengths_t.unsqueeze(1)
        ).long()

        out = {}
        for k in self.obs_keys:
            out[k] = torch.nn.utils.rnn.pad_sequence(
                [torch.stack(self.history[k][e], dim=0) for e in env_indices],
                batch_first=True,
                padding_value=0.0,
            )
        out["attention_mask"] = attention_mask
        return out

    def reset_envs(self, env_indices: List[int]):
        for i in env_indices:
            self.needs_init.add(i)


class DiffusionPolicyWrapper:
    def __init__(self, policy, device: torch.device, n_obs_steps: int = 2, num_envs: int = 1):
        self.policy = policy
        self.device = device
        self.n_obs_steps = n_obs_steps
        self.num_envs = num_envs

        self.is_image_policy = self._is_image_policy()
        self.is_transformer = self._is_transformer()

        if hasattr(policy.obs_encoder, "keys"):
            obs_keys = list(policy.obs_encoder.keys)
        else:
            obs_keys = list(policy.obs_encoder.rgb_keys + policy.obs_encoder.low_dim_keys + policy.obs_encoder.depth_keys)

        if self.is_transformer:
            self.obs_history_manager = ImageObservationSequence(num_envs, obs_keys, n_obs_steps, device)
        elif self.is_image_policy:
            self.obs_history_manager = ImageObservationHistory(num_envs, obs_keys, n_obs_steps, device)
        else:
            self.obs_history_manager = LowDimObservationHistory(num_envs, n_obs_steps, device)

        self.action_queue = [[] for _ in range(num_envs)]
        self.policy.reset()

    def _is_transformer(self) -> bool:
        n = self.policy.__class__.__name__.lower()
        return any(s in n for s in ["transformer", "gpt", "bert", "dpt", "aawr"])

    def _is_image_policy(self) -> bool:
        n = self.policy.__class__.__name__.lower()
        return any(s in n for s in ["image", "hybrid", "video"])

    def reset(self, reset_ids: torch.Tensor):
        reset_indices = reset_ids.tolist()
        for i in reset_indices:
            self.action_queue[i].clear()
        self.obs_history_manager.reset_envs(reset_indices)
        self.policy.reset()

    def predict_action(self, obs_dict: Dict[str, Any]) -> torch.Tensor:
        processed_obs = self._process_obs(obs_dict)

        if self.is_transformer:
            # if env_indices is None:
            #     env_indices = list(range(self.num_envs))
            self.obs_history_manager.update(processed_obs)
            need = [i for i in range(self.num_envs) if len(self.action_queue[i]) == 0]
        else:
            self.obs_history_manager.update(processed_obs)
            need = [i for i in range(self.num_envs) if len(self.action_queue[i]) == 0]

        if need:
            chunks = self._get_action_chunks(need)
            for j, env_idx in enumerate(need):
                self.action_queue[env_idx].extend(chunks[j])

        # if self.is_transformer:
        #     adim = self.action_queue[env_indices[0]][0].shape[-1]
        #     out = torch.zeros((len(env_indices), adim), device=self.device, dtype=torch.float32)
        #     for j, env_idx in enumerate(env_indices):
        #         out[j] = self.action_queue[env_idx].pop(0)
        #     return out

        adim = self.action_queue[0][0].shape[-1]
        out = torch.zeros((self.num_envs, adim), device=self.device, dtype=torch.float32)
        for i in range(self.num_envs):
            out[i] = self.action_queue[i].pop(0)
        return out

    def _process_obs(self, obs_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        obs = obs_dict["policy"] if isinstance(obs_dict, dict) and "policy" in obs_dict else obs_dict

        if self.is_image_policy:
            return self._process_image_obs(obs)
        return self._process_lowdim_obs(obs)

    def _process_image_obs(self, obs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        processed = {}
        keys = self.obs_history_manager.obs_keys
        for k in keys:
            v = _get_by_path(obs, k) if "/" in k else obs[k]
            processed[k] = v.to(self.device) if isinstance(v, torch.Tensor) else torch.tensor(v, device=self.device)
        return processed

    def _process_lowdim_obs(self, obs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        keys = sorted(obs.keys())
        comps = []
        for k in keys:
            v = obs[k]
            comps.append(v.to(self.device) if isinstance(v, torch.Tensor) else torch.tensor(v, device=self.device))
        x = torch.cat(comps, dim=-1)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return {"obs": x}

    def _get_action_chunks(self, env_indices: List[int]) -> List[torch.Tensor]:
        mini = 8
        all_actions = []
        for s in range(0, len(env_indices), mini):
            envs = env_indices[s : s + mini]
            obs_batch = self.obs_history_manager.get_batch(envs)
            with torch.no_grad():
                r = self.policy.predict_action(obs_batch)
            a = r["action"] if isinstance(r, dict) else r
            all_actions.extend(list(a))

        a = torch.stack(all_actions, dim=0)
        if a.ndim == 3:
            return [a[i] for i in range(a.shape[0])]
        return list(a.unsqueeze(1))
