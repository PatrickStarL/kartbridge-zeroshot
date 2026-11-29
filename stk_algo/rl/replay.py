"""Transitions over a ring of single frames, a proportional PER sum tree, and episode-local n-step returns."""
from collections import deque

import numpy as np


class NStep:
    def __init__(self, n, gamma):
        self.n, self.gamma = n, gamma
        self.pending = deque()

    def _pop(self):
        first, last = self.pending[0], self.pending[-1]
        reward = sum(self.gamma ** i * row[2] for i, row in enumerate(self.pending))
        discount = 0.0 if last[4] else self.gamma ** len(self.pending)
        self.pending.popleft()
        return first[0], first[1], reward, last[3], discount, last[4], first[5], first[6]

    def append(self, obs, action, reward, next_obs, terminated, truncated, episode, points=None):
        """`obs` and `next_obs` are whatever stands for the observations, here the replay's frame numbers.

        `points`: the road ahead at `obs`, kept with the row as a label for the road head.
        """
        if self.pending and self.pending[-1][5] != episode:
            raise ValueError('Flush n-step returns before changing episode')
        self.pending.append((obs, action, reward, next_obs, terminated, episode, points))
        if terminated or truncated:
            return self.flush()
        return [self._pop()] if len(self.pending) == self.n else []

    def flush(self):
        """Finish a valid segment; its last observation remains the bootstrap state."""
        result = []
        while self.pending:
            result.append(self._pop())
        return result


class Replay:
    """Prioritized n-step transitions over a ring of single frames.

    Every frame the environment shows is kept once. A transition holds the numbers of the newest frame of
    its observation and of its bootstrap observation; the stacks of `history` frames are put together when
    a batch is sampled, as the environment builds them: at the start of an episode the first frame is
    repeated. Keeping stacks on both sides of every transition would hold each frame eight times.

    A transition can be sampled for as long as its oldest frame is still in the ring.
    """

    def __init__(self, capacity, frame_shape, history, alpha, points_shape=None, dtype=np.uint8):
        if capacity < 1 or capacity & (capacity - 1):
            raise ValueError('Replay capacity must be a power of two')
        self.capacity, self.history, self.alpha = capacity, history, alpha
        self.max_priority = 1.0
        self.frames = np.empty((capacity, *frame_shape), dtype=dtype)
        self.frame_count = 0        # frames ever added; a frame's number is its count when it was added
        self.episode_first = 0      # number of the first frame of the current episode
        self.arrays = {
            'obs_frame': np.empty(capacity, dtype=np.int64),
            'next_frame': np.empty(capacity, dtype=np.int64),
            'first_frame': np.empty(capacity, dtype=np.int64),
            'action': np.empty(capacity, dtype=np.int64),
            'reward': np.empty(capacity, dtype=np.float32),
            'discount': np.empty(capacity, dtype=np.float32),
        }
        if points_shape is not None:
            self.arrays['points'] = np.empty((capacity, *points_shape), dtype=np.float32)
        self.row_count = 0          # transitions ever added
        self.oldest_row = 0         # the oldest transition whose frames are all still in the ring
        self.tree = np.zeros(2 * capacity, dtype=np.float64)

    @property
    def size(self):
        return self.row_count - self.oldest_row

    def _priority(self, index, priority):
        node = index + self.capacity
        delta = priority - self.tree[node]
        while node:
            self.tree[node] += delta
            node //= 2

    def _oldest_frame(self, row):
        return max(self.arrays['obs_frame'][row] - self.history + 1, self.arrays['first_frame'][row])

    def add_frame(self, frame, starts_episode=False):
        """Keep one frame and return its number. Transitions that needed the frame it replaces are retired."""
        number = self.frame_count
        self.frames[number % self.capacity] = frame
        self.frame_count += 1
        if starts_episode:
            self.episode_first = number
        oldest_kept = self.frame_count - self.capacity
        while self.oldest_row < self.row_count and self._oldest_frame(self.oldest_row % self.capacity) < oldest_kept:
            self._priority(self.oldest_row % self.capacity, 0.)
            self.oldest_row += 1
        return number

    def append(self, row):
        """A row from NStep whose observations are frame numbers; it belongs to the current episode."""
        obs_frame, action, reward, next_frame, discount, _, _, points = row
        position = self.row_count % self.capacity
        values = dict(obs_frame=obs_frame, next_frame=next_frame, first_frame=self.episode_first, action=action,
                      reward=reward, discount=discount, points=points)
        for key, array in self.arrays.items():
            array[position] = values[key]
        self._priority(position, self.max_priority ** self.alpha)
        self.row_count += 1
        # More transitions than frames cannot be waiting, so a row that is still valid is never overwritten.
        self.oldest_row = max(self.oldest_row, self.row_count - self.capacity)

    def _stacks(self, newest, first):
        back = np.arange(self.history - 1, -1, -1)
        numbers = np.maximum(newest[:, None] - back, first[:, None])
        stacks = self.frames[numbers % self.capacity]
        return stacks.reshape(len(newest), -1, *self.frames.shape[2:])

    def sample(self, batch_size, beta, rng):
        if not self.size or self.tree[1] <= 0:
            raise ValueError('Cannot sample an empty replay')
        total = self.tree[1]
        values = (np.arange(batch_size) + rng.random(batch_size)) * total / batch_size
        nodes = np.ones(batch_size, dtype=np.int64)
        while nodes[0] < self.capacity:
            left = 2 * nodes
            right = values >= self.tree[left]
            values -= np.where(right, self.tree[left], 0)
            nodes = left + right
        indices = nodes - self.capacity
        probabilities = self.tree[nodes] / total
        weights = (self.size * probabilities) ** -beta
        first = self.arrays['first_frame'][indices]
        batch = {key: self.arrays[key][indices] for key in self.arrays if not key.endswith('_frame')}
        batch['obs'] = self._stacks(self.arrays['obs_frame'][indices], first)
        batch['next_obs'] = self._stacks(self.arrays['next_frame'][indices], first)
        batch['weight'] = (weights / weights.max()).astype(np.float32)
        return indices, batch

    def update_priorities(self, indices, errors):
        for index, error in zip(indices, errors):
            priority = float(error) + 1e-6
            self.max_priority = max(self.max_priority, priority)
            self._priority(int(index), priority ** self.alpha)
