# Third-party code, models, games and data

The MIT licence in [LICENSE](LICENSE) covers the code written for this project. Everything below belongs to others
and keeps its own licence. Only the BTR code is copied into this repository; the rest is installed as a dependency
or downloaded at run time.

## Code in this repository

| What | Where | Licence |
|---|---|---|
| BTR (Beyond The Rainbow), [VIPTankz/BTR](https://github.com/VIPTankz/BTR) | `third_party/btr/`, `baseline_rgb/`, the network in `stk_algo/models/network.py` | MIT, Copyright (c) 2024 VIPTankz: `third_party/btr/LICENSE`, `baseline_rgb/LICENSE`, `stk_algo/models/BTR_LICENSE` |

## Pretrained models, downloaded at run time

| Model | Used by | Licence |
|---|---|---|
| DINOv2 ViT-S/14, [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), through `torch.hub` | the frozen encoder of the road models | Apache-2.0 |
| SegFormer-B0 fine-tuned on Cityscapes, `nvidia/segformer-b0-finetuned-cityscapes-512-1024` | the start of the mask segmenter (`stk_algo/models/segmenter*.py`, `experiments/segmentation/`) | NVIDIA Source Code License for SegFormer: non-commercial use, research or evaluation only. Segmenter weights fine-tuned from it are derivatives under the same terms; none is in this repository |
| Depth Anything V2 Small, `depth-anything/Depth-Anything-V2-Small-hf` | depth inputs (`stk_algo/models/bridges.py`, `kartbridge/`, `stk_btr/`) | Apache-2.0 |
| Depth Anything V2 Base and Large | the size comparison in `kartbridge/eval_depth_anything.py` | CC BY-NC 4.0, non-commercial |

The checkpoints in `checkpoints/`, `baseline_rgb/ckpt/` and `stk_btr/` were trained by the team. Those with a DINOv2
encoder hold DINOv2 weights (Apache-2.0).

## Games and emulator, not in this repository

| What | Licence |
|---|---|
| [SuperTuxKart](https://github.com/supertuxkart/stk-code) 1.5, through pystk2 and `tools/setup/fetch_assets.py` | Code under GPL-3.0 or later. Its data files (textures, models, sounds, tracks) and the add-on tracks fetched by the tools carry their own licences, listed with the game's data and on the add-ons site |
| Dolphin, [Felk's scripting fork](https://github.com/Felk/dolphin) of [dolphin-emu](https://github.com/dolphin-emu/dolphin) | GPL-2.0 or later. `tools/mkw/dolphin_script.py` is this project's script that runs inside it |
| Wii-RL, [VIPTankz/Wii-RL](https://github.com/VIPTankz/Wii-RL) | It publishes no licence. This project follows its settings (actions, reward, memory addresses) and reads its savestates and released weights from a separate clone; none of its files are in this repository |
| Mario Kart Wii | © Nintendo. Mario Kart and Wii are trademarks of Nintendo. No game image, savestate or other game file is in this repository, and `.gitignore` blocks `*.iso`; each user supplies their own copy |

The 16 figures of `results/exp3_mkw/figures/` show Mario Kart Wii frames beside their estimated depth, and
`samples/` and `results/` hold SuperTuxKart frames; they are kept only to illustrate the research. This project is a course project at
Carnegie Mellon University and is not affiliated with or endorsed by Nintendo.
