"""Logs of labelled frames: one frame per row, stacks rebuilt from the rows before, read in memory or from disk."""
import struct
import zipfile

import cv2
import numpy as np
import torch

from ..contract import load

# Share of each log's frames, taken from its last episodes, held back for validation.
VALIDATION_SHARE = load('dataset')['validation_share']
# The order of the reward parts of one transition, as stored in `reward_parts`.
REWARD_PARTS = ('progress', 'time', 'success', 'failure', 'offroad')
# How the transition from a frame ended its episode, as stored in `ended`.
GOES_ON, COMPLETED, FAILED, TIME_LIMIT = 0, 1, 2, 3


def stack_rows(episode, history):
    """For every row of a log, the rows of the frames in its observation: its own and the ones before, oldest first.

    Before the start of an episode the first frame is repeated, as the environment does after a reset.
    """
    rows = np.arange(len(episode))
    starts = np.r_[0, np.flatnonzero(np.diff(episode)) + 1]
    episode_start = starts[np.searchsorted(starts, rows, side='right') - 1]
    back = np.arange(history - 1, -1, -1)
    return np.maximum(rows[:, None] - back, episode_start[:, None])


def shrink_frames(images, width, height):
    """(n, [3,] H, W) uint8 images -> (n, [3,] height, width), each by area averaging, as SourceEnv shrinks its
    render. Gives a reader trained on smaller frames the frames it knows."""
    shrunk = []
    for image in images:
        if image.ndim == 3:
            small = cv2.resize(image.transpose(1, 2, 0), (width, height), interpolation=cv2.INTER_AREA)
            shrunk.append(small.transpose(2, 0, 1))
        else:
            shrunk.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
    return np.stack(shrunk)


def shrink_observation(observation, width, height):
    """One observation, a stack of RGB frames (3 * history, H, W), with every frame shrunk to (width, height)."""
    frames = observation.reshape(-1, 3, *observation.shape[-2:])
    return shrink_frames(frames, width, height).reshape(-1, height, width)


def stacked_observations(data, history):
    """The observation of every row of a log. Logs store single frames; the first ones stored the stacks."""
    if 'obs' in data.files:
        return data['obs']
    frames = data['frame']
    return frames[stack_rows(data['episode'], history)].reshape(len(frames), -1, *frames.shape[2:])


class Stacks:
    """Single frames held once, read as the stacks of consecutive frames that the policy sees."""

    def __init__(self, frames, source):
        self.frames, self.source = frames, source
        self.shape = (len(frames), source.shape[1] * frames.shape[1], *frames.shape[2:])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, rows):
        return self.frames[self.source[rows]].flatten(1, 2)


def frames_on_disk(path):
    """The single frames of a log, memory-mapped where they lie inside its .npz: nothing is read until a batch asks
    for it. kartbridge.data.collect writes the logs with np.savez, which stores every array uncompressed."""
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo('frame.npy')
    if member.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f'{path}: the frames are compressed and cannot be read in place')
    with open(path, 'rb') as file:
        # A zip member's local header is 30 bytes, then its name and an extra field, whose lengths end the header.
        file.seek(member.header_offset + 26)
        name_length, extra_length = struct.unpack('<HH', file.read(4))
        file.seek(member.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(file)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(file)
        offset = file.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=shape, order='F' if fortran_order else 'C')


class DiskFrames:
    """The single frames of many logs, read from disk when a batch asks for them (frames_on_disk); indexed by row
    numbers over all the logs, joined in order, as one tensor of frames would be."""

    def __init__(self, logs):
        self.logs = logs
        self.starts = np.cumsum([0] + [len(log) for log in logs])
        self.shape = (int(self.starts[-1]), *logs[0].shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        rows = np.asarray(rows)
        flat = rows.ravel()
        log_of_row = np.searchsorted(self.starts, flat, side='right') - 1
        frames = np.empty((len(flat), *self.shape[1:]), dtype=np.uint8)
        for log in np.unique(log_of_row):
            chosen = log_of_row == log
            frames[chosen] = self.logs[log][flat[chosen] - self.starts[log]]
        return torch.from_numpy(frames.reshape(*rows.shape, *self.shape[1:]))


def load_logs(paths, history, on_disk=False):
    """Frames, road points and on-road flags of several logs, and the rows of every log.

    `paths` maps a name to a log; the rows come back under the same names, in that order. The frames are held as
    single frames and read as stacks of `history`, so that hundreds of tracks fit in memory. With `on_disk`, they
    stay in the logs on disk and are read when a batch asks for them (DiskFrames), so that their number is limited
    by the disk, not the memory.
    """
    names = list(paths)
    files = [np.load(paths[name]) for name in names]
    counts = [len(data['on_road']) for data in files]
    if on_disk:
        frames = DiskFrames([frames_on_disk(paths[name]) for name in names])
    else:
        # Filled log by log: joining per-log arrays afterwards would hold every frame twice.
        sized = 'frame' if 'frame' in files[0].files else 'obs'
        frames = torch.empty((sum(counts), 3, *files[0][sized].shape[-2:]), dtype=torch.uint8)
    points, on_road, source, rows = [], [], [], {}
    start = 0
    for name, data, count in zip(names, files, counts):
        rows[name] = slice(start, start + count)
        if not on_disk:
            # The first logs stored the whole stack per row; its last three channels are the newest frame.
            frames[rows[name]] = torch.as_tensor(data['frame'] if 'frame' in data.files else data['obs'][:, -3:])
        source.append(torch.as_tensor(stack_rows(data['episode'], history)) + start)
        points.append(torch.as_tensor(data['points']))
        on_road.append(torch.as_tensor(data['on_road']))
        start += count
    return Stacks(frames, torch.cat(source)), torch.cat(points), torch.cat(on_road), rows


def split(rows):
    """The training rows and the validation rows of one log: its first and its last frames."""
    cut = rows.start + int((rows.stop - rows.start) * (1 - VALIDATION_SHARE))
    return slice(rows.start, cut), slice(cut, rows.stop)
