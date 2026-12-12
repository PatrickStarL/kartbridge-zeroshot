"""The segmenter behind the mask channel: SegFormer-B0, frozen.

Fine-tuned from nvidia/segformer-b0-finetuned-cityscapes-512-1024 on 140x75 SuperTuxKart frames (frames scaled up
to 288x160, ImageNet normalisation). Two heads are read: the four-class head of the earlier experiments
(background, track, kart, sky) and the five-class head trained on the contract's masks (background, track, the
driven kart, the other karts, sky; configs/seg_contract.yaml). The mask channel is every class but the background.

`transformers` is not a dependency of every method: it is needed by a recipe that reads a derived channel and is
imported here only then.
"""
import torch
from torch import nn

MODEL = 'nvidia/segformer-b0-finetuned-cityscapes-512-1024'
SIZE = (160, 288)      # what SegFormer-B0 was fine-tuned at
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# The three planes of the mask channel in the 19 classes of the Cityscapes model, for the route that trains nothing:
# the surfaces a kart drives on, the vehicles that can stand in its way, and the sky.
CITYSCAPES = {
    'road': [0, 1, 9],                          # road, sidewalk, terrain
    'vehicle': [13, 14, 15, 16, 17, 18],        # car, truck, bus, train, motorcycle, bicycle
    'sky': [10],
}


def half(frames):
    """bfloat16 where the GPU has it; a T4 only emulates it, three times slower than its float16."""
    native = frames.is_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native else torch.float16


class FrozenMasks(nn.Module):
    """An off-the-shelf SegFormer, frozen and used as it comes, read as the same three planes as our own segmenter.

    The weights come from the hub as DINOv2's do, so a channel built on them trains on nothing outside the contract
    (docs/benchmark.md section 5) and needs no collection of this repository: the contract's logs carry no masks. A
    segmenter trained on our own frames would need mask labels at collection time, which is a contract change.
    """

    def __init__(self, model=MODEL, classes=None):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        self.net = SegformerForSemanticSegmentation.from_pretrained(model).eval()
        self.classes = classes or CITYSCAPES
        self.register_buffer('mean', MEAN.clone())
        self.register_buffer('std', STD.clone())

    def shares(self, probabilities):
        """(n, classes, h, w) -> (n, 3, h, w): the classes of each plane, summed and clamped to a share."""
        return torch.stack([probabilities[:, index].sum(1) for index in self.classes.values()], 1).clamp(0, 1)

    def forward(self, frames):
        height, width = frames.shape[-2:]
        scaled = nn.functional.interpolate(frames, size=SIZE, mode='bilinear', align_corners=False)
        with torch.autocast('cuda', dtype=half(frames), enabled=frames.is_cuda):
            logits = self.net(pixel_values=(scaled - self.mean) / self.std).logits
        planes = self.shares(torch.softmax(logits.float(), 1))
        return nn.functional.interpolate(planes, size=(height, width), mode='bilinear', align_corners=False)


class SegMasks(nn.Module):
    """Frames in [0, 1] -> the road classes' shares, (n, classes - 1, H, W) in [0, 1], at the frames' own size."""

    def __init__(self, checkpoint, classes=5):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        net = SegformerForSemanticSegmentation.from_pretrained(MODEL, num_labels=classes,
                                                              ignore_mismatched_sizes=True)
        net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.net = net.eval()
        self.register_buffer('mean', MEAN.clone())
        self.register_buffer('std', STD.clone())

    def forward(self, frames):
        height, width = frames.shape[-2:]
        scaled = nn.functional.interpolate(frames, size=SIZE, mode='bilinear', align_corners=False)
        with torch.autocast('cuda', dtype=half(frames), enabled=frames.is_cuda):
            logits = self.net(pixel_values=(scaled - self.mean) / self.std).logits
        shares = torch.softmax(logits.float(), 1)
        # One interpolation for the three road classes: the background share is dropped first.
        return nn.functional.interpolate(shares[:, 1:], size=(height, width), mode='bilinear', align_corners=False)
