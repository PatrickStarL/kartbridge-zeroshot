"""The pipeline's road reading, checked without the simulator."""
import numpy as np
import torch

from kartbridge.models.road_model import RoadNet
from kartbridge.pipeline.reader import RoadReader
from kartbridge.runtime import load_config


def test_with_mirror_averaging_a_mirrored_frame_reads_the_same_road_with_its_sides_swapped(tmp_path):
    config = load_config(device='cpu')
    paths = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        path = tmp_path / f'road{seed}.pt'
        torch.save({'config': config, 'road_model': RoadNet(config, 12).state_dict()}, path)
        paths.append(path)
    reader = RoadReader(paths, mirror=True, device='cpu')
    frames = np.random.default_rng(0).integers(0, 256, (12, 75, 140), dtype=np.uint8)
    road = reader.points(frames)
    mirrored = reader.points(np.ascontiguousarray(frames[..., ::-1]))
    assert np.allclose(mirrored[:, 0], -road[:, 0], atol=1e-5)
    assert np.allclose(mirrored[:, 1], road[:, 1], atol=1e-5)
