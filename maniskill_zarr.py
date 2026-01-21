# maniskill_zarr.py
import shutil
from pathlib import Path

import numpy as np
import numcodecs
import zarr


class ManiSkillZarrWriter:
    def __init__(self, chunk_size: int = 5000, image_chunk_size: int = 50):
        self._chunk_size = chunk_size
        self._image_chunk_size = image_chunk_size
        self._compressor = numcodecs.Blosc(
            cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE
        )
        self._root = None

    def create(self, file_path: str, env_name: str = "maniskill", task=None):
        file_path = str(file_path)
        if not file_path.endswith(".zarr"):
            raise ValueError("file_path must end with .zarr")

        p = Path(file_path)
        if p.exists():
            shutil.rmtree(p)

        self._root = zarr.group(str(p))
        self._root.create_group("data")
        meta = self._root.create_group("meta")
        meta.zeros("episode_ends", shape=(0,), dtype=np.int64, compressor=None)

        self._root.attrs["env_name"] = env_name
        if task is not None:
            self._root.attrs["task"] = task

    def append_episode(
        self,
        obs: dict[str, np.ndarray],
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        expert_mask: np.ndarray,
    ):
        data = self._root["data"]
        meta = self._root["meta"]
        episode_ends = meta["episode_ends"]

        T = actions.shape[0]
        cur_end = int(episode_ends[-1]) if len(episode_ends) > 0 else 0
        new_end = cur_end + T

        for k, v in obs.items():
            if self._is_rgb_tensor(v):
                v = v.astype(np.uint8)
            self._extend_or_create_array(data, f"obs/{k}", v, T)

        self._extend_or_create_array(data, "actions", actions, T)
        self._extend_or_create_array(data, "rewards", rewards, T)
        self._extend_or_create_array(data, "dones", dones, T)
        self._extend_or_create_array(data, "expert_mask", expert_mask, T)

        episode_ends.resize(len(episode_ends) + 1)
        episode_ends[-1] = int(new_end)

    def close(self):
        self._root = None

    def _extend_or_create_array(self, group, key: str, data: np.ndarray, T: int):
        if key in group:
            arr = group[key]
            arr.resize(arr.shape[0] + T, *arr.shape[1:])
            arr[-T:] = data
            return

        if self._is_image_array(data):
            chunks = (self._image_chunk_size,) + data.shape[1:]
        else:
            chunks = (self._chunk_size,) + data.shape[1:]

        group.create_dataset(
            key, data=data, chunks=chunks, dtype=data.dtype, compressor=self._compressor
        )

    def _is_image_array(self, x: np.ndarray) -> bool:
        return x.ndim == 4 and x.shape[-1] in (1, 3, 4)
    
    def _is_rgb_tensor(self, x: np.ndarray) -> bool:
        return x.ndim == 4 and x.shape[1] == 3 and x.dtype != np.uint8
