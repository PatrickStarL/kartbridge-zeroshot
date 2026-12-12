# Third-party code, models, games and data

The MIT licence in [LICENSE](LICENSE) covers the code written for this project. Everything below belongs to others
and keeps its own licence. Only the BTR code is copied into this repository; the rest is installed as a dependency
or downloaded at run time.

## Code in this repository

| What | Where | Licence |
|---|---|---|
| BTR (Beyond The Rainbow), [VIPTankz/BTR](https://github.com/VIPTankz/BTR) | the network in `kartbridge/models/network.py` | MIT, Copyright (c) 2024 VIPTankz: `kartbridge/models/BTR_LICENSE` |

## Pretrained models, downloaded at run time

| Model | Used by | Licence |
|---|---|---|
| DINOv2 ViT-S/14, [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), through `torch.hub` | the frozen encoder of the road models | Apache-2.0 |
| SegFormer-B0 fine-tuned on Cityscapes, `nvidia/segformer-b0-finetuned-cityscapes-512-1024` | the start of the mask segmenter (`kartbridge/models/segmenter*.py`, `experiments/mask_readers_v2/`, `experiments/masks_and_depth_stk15/`) | NVIDIA Source Code License for SegFormer: non-commercial use, research or evaluation only. Segmenter weights fine-tuned from it are derivatives under the same terms; none is in this repository |
| Depth Anything V2 Small, `depth-anything/Depth-Anything-V2-Small-hf` | depth inputs (`kartbridge/models/bridges.py`, `experiments/depth_anything/`, `experiments/wiirl_btr_road_mask/`) | Apache-2.0 |

The checkpoints in `checkpoints/` ([checkpoints/README.md](checkpoints/README.md)) and the probes and projections in `experiments/wiirl_btr_road_mask/src/*.npz` were trained or fitted by the team. The road models
with a DINOv2 encoder leave its weights out; `torch.hub` downloads them (Apache-2.0).

## Games and emulator, not in this repository

| What | Licence |
|---|---|
| [pystk2](https://github.com/bpiwowar/pystk2) 0.7.4 (PySuperTuxKart2), installed from PyPI. For collections with masks, `tools/setup/build_pystk2_camera.sh` rebuilds it from its source archive with the change of `tools/setup/patch_pystk2.py` to `pystk_cpp/state.cpp`, which quotes the few lines it replaces; the source and the wheel stay outside the repository | GPL-3.0 or later, as SuperTuxKart |
| [SuperTuxKart](https://github.com/supertuxkart/stk-code) 1.5, through pystk2 and `tools/setup/fetch_assets.py` | Code under GPL-3.0 or later. Its data files (textures, models, sounds, tracks) and the add-on tracks fetched by the tools carry their own licences, listed with the game's data and on the add-ons site |
| Dolphin, [Felk's scripting fork](https://github.com/Felk/dolphin) of [dolphin-emu](https://github.com/dolphin-emu/dolphin) | GPL-2.0 or later. `tools/mkw/dolphin_script.py` is this project's script that runs inside it |
| Wii-RL, [VIPTankz/Wii-RL](https://github.com/VIPTankz/Wii-RL) | It publishes no licence. This project follows its settings (actions, reward, memory addresses) and reads its savestates and released weights from a separate clone; none of its files are in this repository |
| Mario Kart Wii | © Nintendo. Mario Kart and Wii are trademarks of Nintendo. No game image (beyond the frames and cutouts named below), savestate or other game file is in this repository, and `.gitignore` blocks `*.iso`; each user supplies their own copy |

The figures and clips in `docs/media/` show Mario Kart Wii frames, `kartbridge/eval/overlays/` holds two small cutouts
of its screen (the HUD and the kart, 140x75) for the stand-in evaluation of `kartbridge/eval/standins.py`, and
`experiments/` holds SuperTuxKart frames. They are kept only to illustrate and test the research. This project is not affiliated with or endorsed by Nintendo.
