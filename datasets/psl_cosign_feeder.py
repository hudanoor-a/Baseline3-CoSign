import csv
from pathlib import Path

import numpy as np
import torch

GROUPS = {
    "body": tuple(range(25)),
    "left_hand": tuple(range(21)),
    "right_hand": tuple(range(21)),
    "face": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
             291, 375, 321, 405, 314, 17, 84, 181, 91),
}

def ctc_needed(labels):
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))

def padded_length(frames):
    return ((frames + 3) // 4) * 4 + 12

def sample_indices(frames, needed, rng=None):
    if rng is None:
        indices = np.minimum(np.arange(0, ((frames + 3) // 4) * 4, 2), frames - 1)
    else:
        removed = int(frames * 0.25 * rng.random())
        start = rng.integers(0, frames - removed + 1)
        kept = np.r_[0:start, start + removed:frames]
        indices = kept[rng.integers(0, 2)::2]
    if not len(indices) or padded_length(len(indices)) // 4 < needed:
        indices = np.arange(frames)
    if padded_length(len(indices)) // 4 < needed:
        raise ValueError(f"{frames} frames cannot supply {needed} CTC steps")
    return indices

class PSLCosignFeeder:
    def __init__(self, gloss_dict, *, manifest_path, pose_root, source_blocks,
                 mode="train", transform_mode=True, dataset=None):
        self.pose_root = Path(pose_root)
        self.training = mode == "train" and transform_mode
        with Path(manifest_path).open(encoding="utf-8-sig", newline="") as source:
            self.rows = [r for r in csv.DictReader(source) if r["split"] == mode]
        self.labels = [[gloss_dict[t] for t in r["gloss"].lower().split()] for r in self.rows]
        self.blocks = []
        for part, landmarks in GROUPS.items():
            start, stop = source_blocks[part]
            stride = 4 if part == "body" else 3
            columns = start + stride * np.asarray(landmarks)
            if columns.max() + 1 >= stop:
                raise ValueError(f"{part} landmark index exceeds source block")
            self.blocks.append((start, stop, columns))

    def __len__(self):
        return len(self.rows)

    def read_xy(self, index):
        row = self.rows[index]
        raw = np.load(self.pose_root / row["pose_relative_path"], allow_pickle=False)
        xy, observed = [], []
        for start, stop, columns in self.blocks:
            xy.append(raw[:, columns[:, None] + np.arange(2)])
            observed.append(np.any(raw[:, start:stop] != 0, axis=1))
        xy = np.concatenate(xy, axis=1).astype(np.float32)
        if not np.isfinite(xy).all():
            raise ValueError(f"Non-finite XY in {row['take_id']}")
        return xy, np.stack(observed, axis=1)

    def __getitem__(self, index):
        xy, observed = self.read_xy(index)
        labels = self.labels[index]
        rng = np.random if self.training else None
        # Use the worker-seeded NumPy state for reproducible sampling.
        if rng is not None:
            rng = np.random.default_rng(rng.randint(0, 2**32, dtype=np.uint32))
        indices = sample_indices(len(xy), ctc_needed(labels), rng)
        xy, observed = xy[indices], observed[indices]
        if rng is not None:
            xy += rng.normal(0, 0.005, xy.shape).astype(np.float32)
        xy = xy * 2 - 1

        features = np.zeros((len(xy), 86, 7), dtype=np.float32)
        for group, (start, stop) in enumerate(zip((0, 25, 46, 67), (25, 46, 67, 86))):
            present = observed[:, group]
            part = xy[:, start:stop]
            if group == 0:
                present_frames = np.flatnonzero(present)
                anchor = part[present_frames[0], :2].mean(axis=0) if present_frames.size else 0
            else:
                anchor = part[:, :1]
            features[:, start:stop, :2] = np.where(present[:, None, None], part - anchor, 0)
            pair = present[:-1] & present[1:]
            delta = np.where(pair[:, None, None], part[1:] - part[:-1], 0)
            features[1:, start:stop, 2:4] = delta
            features[:-1, start:stop, 4:6] = -delta

        return torch.from_numpy(features), torch.tensor(labels), self.rows[index]["take_id"]

    @staticmethod
    def collate_fn(batch):
        batch = sorted(batch, key=lambda item: len(item[0]), reverse=True)
        clips, labels, ids = zip(*batch)
        length = [padded_length(len(clip)) for clip in clips]
        padded = [
            torch.cat([clip[:1].expand(6, -1, -1), clip,
                       clip[-1:].expand(length[0] - len(clip) - 6, -1, -1)])
            for clip in clips
        ]
        return {
            "x": torch.stack(padded),
            "len_x": torch.tensor(length),
            "label": torch.cat(labels),
            "label_lgt": torch.tensor([len(label) for label in labels]),
            "origin_info": list(ids),
        }
