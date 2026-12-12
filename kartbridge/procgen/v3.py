"""Procedural SuperTuxKart tracks, v3: closer to real STK tracks.

On top of v1 (layout, width, hills, walls) and v2 (road edges with berms / cuttings), each track gets:
  biome      forest / jungle / desert / snow / farm / city / beach / indoor / generic: coherent road, ground,
             wall textures, sky and lighting, plus that biome's STK library objects (the same trees, bushes,
             houses, fences, lamps that real tracks are built from), placed densely along the road and far out
  terrain    a height field instead of a flat plane: rolling hills next to the road, mountains on the horizon,
             lakes / sea (water planes) in some biomes; indoor tracks are a giant room (floor, walls, ceiling)
  layout     figure-8 tracks (20 %) whose crossing is a real bridge (deck, railings, pillars) over the lower road
  width      5-16 m with narrow chokepoints (down to ~4.5 m)
  tunnels    0-3 covered sections with portals; decorative overpasses over the road
  road       1-3 surface sections per lap, red/white or coloured curbs on bends or all along
  items      gift-box rows, bananas, nitro cans, like real tracks
  sky        STK skyboxes from non-evaluation tracks or plain sky colour; sunsets, dusk, fog

Never uses anything from the 9 evaluation tracks (no models, skies or track textures from them).

    uv run python -m kartbridge.procgen.v3 --n 12 --start 0 --prefix pv3 --out ~/.cache/PySuperTuxKart2/1.5/data/tracks
"""
import argparse
import json
import math
import os
import shutil

import numpy as np

from kartbridge.procgen.v1 import (Mesh, _box, _cyl, _polyomino_loop, _radial_loop, _runs, catmull_rom_closed, edge_profile,
                        heading, min_radius, periodic_noise, preview, resample_closed)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/.cache/PySuperTuxKart2/1.5/data")
LIB = json.load(open(os.path.join(HERE, "library_sizes.json")))

# ----------------------------------------------------------------------------- skies
# skyboxes of non-evaluation tracks, copied once into data/textures as procsky_<track>_<file>
SKY_SRC = {
    "cave": ["generic_purple_skybox_top.png", "generic_purple_skybox_bottom.png", "generic_purple_skybox_east.png",
             "generic_purple_skybox_west.png", "generic_purple_skybox_south.png", "generic_purple_skybox_north.png"],
    "pumpkin_park": ["generic_dark_skybox_top.png", "generic_dark_skybox_bottom.png", "generic_dark_skybox_east.png",
                     "generic_dark_skybox_west.png", "generic_dark_skybox_south.png", "generic_dark_skybox_north.png"],
    "alien_signal": ["generic_lightblue_skybox_top.png", "generic_lightblue_skybox_bottom.png",
                     "generic_lightblue_skybox_east.png", "generic_lightblue_skybox_west.png",
                     "generic_lightblue_skybox_south.png", "generic_lightblue_skybox_north.png"],
    "fortmagma": ["magma_sky_t.jpg", "magma_sky_bottom.jpg", "magma_sky_e.jpg", "magma_sky_w.jpg", "magma_sky_s.jpg",
                  "magma_sky_n.jpg"],
    "volcano_island": ["sky_top.jpg", "sky_bottom.jpg", "sky_est.jpg", "sky_ovest.jpg", "sky_sud.jpg", "sky_nord.jpg"],
    "overworld": ["skybox_top.jpg", "skybox_bottom.jpg", "skybox_north.jpg", "skybox_south.jpg", "skybox_east.jpg",
                  "skybox_west.jpg"],
    "gran_paradiso_island": ["skybox-top.png", "skybox_side.png", "skybox_side.png", "skybox_side.png",
                             "skybox_side.png", "skybox_side.png"],
    "candela_city": ["sky-top.png", "sky.png", "sky-side.png", "sky-side.png", "sky-side.png", "sky-side.png"],
    "abyss": ["sky1.jpg", "sky3.jpg", "sky2.jpg", "sky2.jpg", "sky2.jpg", "sky2.jpg"],
}
SHARED_SKIES = {"summer": ["summersky_t.jpg", "summersky_b.jpg", "summersky_e.jpg", "summersky_s.jpg", "summersky_w.jpg",
                           "summersky_n.jpg"], "sky": ["sky.jpg"] * 6, "sky2": ["sky2.jpg"] * 6, "sky3": ["sky3.jpg"] * 6}


def install_skies():
    out = dict(SHARED_SKIES)
    for t, files in SKY_SRC.items():
        names = []
        for f in files:
            src, dst = os.path.join(DATA, "tracks", t, f), os.path.join(DATA, "textures", f"procsky_{t}_{f}")
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copyfile(src, dst)
            names.append(os.path.basename(dst))
        if all(os.path.exists(os.path.join(DATA, "textures", n)) for n in names):
            out[t] = names
    return out


# ----------------------------------------------------------------------------- biomes
# lib entries: (library name, scale lo, scale hi)
BIOMES = {
    "forest": dict(
        road=["stk_generic_dirtRoad_a.png", "road_dirt.jpg", "canyon_dirt_road.jpg", "stktex_roadTrail_a.png",
              "racetrack_asphalt.jpg", "stklama_gravelRoad_a.png", "tarmac.jpg", "stk_generic_dirtRoad_b.png"],
        ground=["grass3.jpg", "grass_dark.jpg", "stk_generic_grassC.png", "stk_generic_dirtGrassA.png",
                "stktex_generic_earth_a.png", "rockTograss.jpg", "racetrack_grass.jpg"],
        wall=["rockwall.jpg", "wall_rock.png", "stktex_cliff_a.png", "mossy_stone.png", "stk_generic_wallRock_a.png",
              "stktex_generic_WoodC.png", "oldWood.png"],
        trees=[("stklib_pinetree_a", 0.6, 1.3), ("stklib_pinetree_b", 0.8, 1.6), ("stklib_pinetree_c", 0.7, 1.4),
               ("stklib_autumnTree_b", 0.6, 1.2), ("stklib_autumnTree_c", 0.6, 1.2), ("stklib_autumnTree_d", 0.6, 1.2),
               ("stklib_autumnBirch_a", 0.7, 1.3), ("stklib_autumnWillow_a", 0.6, 1.1), ("stklib_lowPineTree_a", 0.7, 1.5)],
        bushes=[("stklib_fern_a", 0.6, 1.4), ("stklib_autumnSmallBush_a", 0.6, 1.3), ("stklib_sagebrush_a", 0.7, 1.4),
                ("stklib_mushroom_b", 0.8, 2.0), ("stklib_treeStump_a", 0.8, 1.5), ("stklib_cattail_a", 0.5, 1.0)],
        props=[("stklib_hayBall_a", 0.8, 1.2), ("stklib_pallet_a", 0.8, 1.2)],
        big=[("stklib_woodLodge_a", 0.8, 1.3), ("stklib_old_house_a", 0.8, 1.3)],
        fence=[("stklib_logBarrier_a", 0.8, 1.1)],
        lamp=[("stklib_woodPostLamp_a", 0.9, 1.3), ("stklib_oldLantern_a", 1.0, 1.6)],
        border=["stk_generic_borderA.png", "stk_generic_borderDarkGreenA.png"], water=["canyon_water.png", "jungleWater.png"],
        p_water=0.25, skies=["summer", "sky", "sky2", "sky3", "overworld", "gran_paradiso_island", "alien_signal", "color"]),
    "jungle": dict(
        road=["stk_generic_dirtRoad_a.png", "road_dirt.jpg", "wood_planks1.jpg", "stktex_generic_cobbleStoneA.png",
              "stk_generic_brickRoad_a.png", "stktex_roadTrail_a.png", "stk_generic_hexaBasaltRoad_a.png"],
        ground=["grass_dark.jpg", "stk_generic_grassC.png", "plants.jpg", "stk_generic_dirtGrassA.png", "mossy_stone.png"],
        wall=["mossy_stone.png", "stktex_generic_stoneWallA.png", "stktex_generic_waterAztekWallA.png", "rockwall.jpg",
              "egypt2.jpg", "stk_generic_wallRock_a.png"],
        trees=[("stklib_lowPalmTree_a", 0.5, 1.0), ("stklib_palmTree_a", 0.4, 0.8), ("stklib_jungleTree_b", 0.8, 1.8),
               ("hd_palmTree_a", 0.8, 1.4), ("stklib_cocoaTree_a", 0.3, 0.6)],
        bushes=[("stklib_fern_a", 0.7, 1.6), ("stklib_tropicalPlant_a", 0.6, 1.3), ("stklib_cattail_a", 0.5, 1.0),
                ("stklib_roots_a", 0.8, 1.5), ("stklib_redFlowerBush_a", 0.7, 1.4)],
        props=[("stklib_aztekVase_a", 0.8, 1.5)],
        big=[("stklib_aztecHut_a", 0.8, 1.3), ("stklib_aztecHouse_a", 0.8, 1.2), ("stklib_aztecHouse_b", 0.8, 1.2),
             ("stklib_aztecFountain_a", 0.8, 1.2)],
        fence=[("stklib_logBarrier_a", 0.8, 1.1)],
        lamp=[("stklib_aztekTorch_a", 0.8, 1.3), ("stklib_bambooTorch_a", 0.6, 1.0)],
        border=["stk_generic_borderDarkGreenA.png", "stk_generic_borderA.png"], water=["jungleWater.png", "canyon_water.png"],
        p_water=0.35, skies=["summer", "sky2", "sky3", "overworld", "gran_paradiso_island", "color"]),
    "desert": dict(
        road=["stk_generic_sandRoad_a.png", "sand.png", "sand2.jpg", "canyon_dirt_road.jpg", "stk_generic_dirtRoad_b.png",
              "dirt.jpg", "tarmac.jpg"],
        ground=["stk_generic_sand_a.png", "stk_generic_sand_b.png", "cracked-earth-texture.jpg", "hd_beach_01_d.png",
                "sandgrass.png"],
        wall=["canyon.jpg", "egypt2.jpg", "pyramidwall.jpg", "stk_generic_rockStrata_a.png", "stk_generic_rockStrata_b.png",
              "rock_brown.jpg", "dirtbrick.png"],
        trees=[("stklib_palmTree_a", 0.35, 0.7), ("stklib_lowPalmTree_a", 0.5, 0.9), ("stklib_accacia_a", 1.0, 2.2),
               ("hd_palmTree_a", 0.8, 1.3)],
        bushes=[("stklib_agave_a", 0.7, 1.5), ("stklib_sagebrush_a", 0.7, 1.5)],
        props=[("stklib_pallet_a", 0.8, 1.2), ("stklib_oldCar_a", 0.4, 0.6)],
        big=[("stklib_windpump_a", 0.6, 1.0), ("stklib_watertower_a", 0.6, 1.0), ("stklib_fishSkeleton_a", 0.3, 0.6)],
        fence=[("stklib_tiresBarrier_a", 0.9, 1.2)],
        lamp=[("stklib_stkVertical_a", 0.6, 1.0), ("stklib_bambooTorch_a", 0.6, 1.0)],
        border=["stk_generic_borderA.png"], water=["oasis-water.png"], p_water=0.12,
        skies=["summer", "sky", "sky3", "volcano_island", "fortmagma", "candela_city", "color"]),
    "snow": dict(
        road=["stktex_generic_roadSnow_a.png", "snowyroad.png", "stk_generic_gravalSnow_a.png", "racetrack_asphalt.jpg",
              "stk_generic_ice_a.png"],
        ground=["stk_generic_snow_a.png", "snow.png", "stktex_earthSnow_a.png", "stk_generic_rockSnow_a.png"],
        wall=["snowrock.jpg", "snowyrock.png", "stktex_snowRock_a.png", "stktex_frozenWaterFall_a.png", "stktex_iceEdges_a.png"],
        trees=[("stklib_pinetree_a", 0.6, 1.3), ("stklib_pinetree_b", 0.8, 1.6), ("stklib_pinetree_c", 0.7, 1.4),
               ("stklib_lowPineTree_a", 0.7, 1.5)],
        bushes=[("stklib_snowSmallBush_a", 0.7, 1.4), ("stklib_snowRocks_a", 0.4, 1.0)],
        props=[("stklib_pallet_a", 0.8, 1.2)],
        big=[("stklib_igloo_a", 0.6, 1.0), ("stklib_woodLodge_a", 0.8, 1.2)],
        fence=[("stklib_logBarrier_a", 0.8, 1.1)],
        lamp=[("stklib_metalPostLamp_a", 0.9, 1.2), ("stklib_woodPostLamp_a", 0.9, 1.3)],
        border=["stk_generic_borderA.png", "stk_generic_borderBluePinkA.png"], water=["greenice.png"], p_water=0.15,
        skies=["sky", "sky2", "alien_signal", "overworld", "pumpkin_park", "color"]),
    "farm": dict(
        road=["stk_generic_dirtRoad_a.png", "road_dirt.jpg", "stklama_gravelRoad_a.png", "tarmac.jpg", "city_asphalt_2.jpg",
              "stklama_road_a.png"],
        ground=["stk_generic_FieldA.png", "stk_generic_FieldB.png", "racetrack_grass.jpg", "grass3.jpg", "city_grass.png"],
        wall=["cottage_wall1.jpg", "cottage_wall2.jpg", "stktex_generic_WoodD.png", "oldWood.png", "stk_generic_oldbricks_a.png"],
        trees=[("stklib_autumnTree_b", 0.6, 1.1), ("stklib_autumnTree_c", 0.6, 1.1), ("stklib_cypress_a", 0.8, 1.4),
               ("stklib_autumnBirch_a", 0.7, 1.2), ("stklib_autumnWillow_a", 0.6, 1.0)],
        bushes=[("stklib_cornPlant_a", 0.7, 1.2), ("stklib_cabbage_a", 0.7, 1.3), ("stklib_pumpkin_a", 0.8, 1.6),
                ("stklib_autumnSmallBush_a", 0.6, 1.2), ("stklib_carrot_a", 0.4, 0.8)],
        props=[("stklib_hayBall_a", 0.8, 1.2), ("stklib_mailbox_a", 1.0, 1.4), ("stklib_pallet_a", 0.8, 1.2),
               ("stklib_animalPig_a", 0.8, 1.2)],
        big=[("stklib_old_house_a", 0.8, 1.3), ("stklib_woodLodge_a", 0.8, 1.3), ("stklib_windpump_a", 0.6, 1.0),
             ("stklib_watertower_a", 0.6, 1.0), ("stk_combineHarvester_a", 0.5, 0.8)],
        fence=[("stklib_logBarrier_a", 0.8, 1.1), ("stklib_silvianFence_a", 0.9, 1.2), ("stklib_tiresBarrier_a", 0.9, 1.2)],
        lamp=[("stklib_woodPostLamp_a", 0.9, 1.3), ("stklib_electricalFencePost_a", 0.8, 1.1)],
        border=["stk_generic_borderA.png"], water=["canyon_water.png"], p_water=0.2,
        skies=["summer", "sky", "sky2", "sky3", "gran_paradiso_island", "overworld", "color"]),
    "city": dict(
        road=["city_asphalt_2.jpg", "racetrack_asphalt.jpg", "tarmac.jpg", "stk_generic_brickRoad_a.png",
              "stktex_generic_concreteA.png", "concrete_plain.png", "city_concrete.png", "stklama_road_a.png",
              "Paving_stones_2.jpg", "stktex_generic_tilesA.png"],
        ground=["city_grass.png", "city_ground.jpg", "concrete2.png", "astro_turf.jpg", "stktex_generic_cobbleStoneA.png"],
        wall=["city_bricks.png", "beige_bricks.jpg", "stk_generic_greyWall_a.png", "stk_generic_Stucco_a.png",
              "city_building_3.png", "stk_corrugMetal_a.png", "stk_plasticPanel_a.png", "metal_plates.png"],
        trees=[("stklib_cypress_a", 0.8, 1.3), ("stklib_autumnBirch_a", 0.6, 1.0), ("stklib_lowPineTree_a", 0.6, 1.0)],
        bushes=[("stklib_autumnSmallBush_a", 0.5, 1.0)],
        props=[("stklib_electricalBox_a", 1.0, 1.4), ("stklib_airConditioner_a", 1.0, 1.4), ("stklib_bench_a", 0.8, 1.1),
               ("stklib_mailbox_a", 1.0, 1.4), ("stklib_giantPlasticBag_a", 0.8, 1.2), ("stklib_pallet_a", 0.8, 1.2)],
        big=[("stklib_silvianHouse_a", 0.4, 0.7), ("stklib_silvianHouse_b", 0.5, 0.8), ("stklib_silvianHouse_c", 0.4, 0.7),
             ("stklib_silvianKiosk_a", 0.8, 1.2), ("stklib_old_house_a", 0.8, 1.3), ("stklib_silvianClock_a", 0.3, 0.5)],
        fence=[("stklib_silvianFence_a", 0.9, 1.2), ("stklib_tiresBarrier_a", 0.9, 1.2)],
        lamp=[("stklib_metalPostLamp_a", 0.9, 1.3), ("hd_modernStreetLamp_a", 0.8, 1.1), ("stklib_stkVertical_a", 0.6, 1.0)],
        border=["stk_generic_borderA.png", "stk_generic_borderBluePinkA.png", "stklama_roadSeparator_a.png"], water=["canyon_water.png"],
        p_water=0.1, skies=["summer", "sky", "sky3", "candela_city", "pumpkin_park", "cave", "abyss", "color"]),
    "beach": dict(
        road=["stk_generic_sandRoad_a.png", "wood_planks1.jpg", "woodBridge.jpg", "stktex_generic_concreteA.png",
              "stk_generic_hexaBasaltRoad_a.png", "sand2.jpg"],
        ground=["hd_beach_01_d.png", "stk_generic_sand_a.png", "sandgrass.png", "stk_generic_sand_b.png"],
        wall=["rock_grey.jpg", "rock_brown.jpg", "stk_generic_wallRock_a.png", "stktex_generic_WoodC.png", "egypt2.jpg"],
        trees=[("stklib_palmTree_a", 0.35, 0.7), ("stklib_lowPalmTree_a", 0.5, 0.9), ("hd_palmTree_a", 0.8, 1.4)],
        bushes=[("stklib_agave_a", 0.7, 1.3), ("stklib_tropicalPlant_a", 0.6, 1.1)],
        props=[("stklib_umbrellaBeach_a", 0.8, 1.2), ("stklib_beachBarMenu_a", 1.0, 1.3), ("stklib_redShell_a", 0.3, 0.6),
               ("stklib_spiralBlueShell_a", 0.6, 1.0), ("stklib_sandCastle_a", 0.6, 1.0)],
        big=[("stklib_watertower_a", 0.6, 1.0)],
        fence=[("stklib_tiresBarrier_a", 0.9, 1.2)],
        lamp=[("stklib_bambooTorch_a", 0.6, 1.0), ("stklib_seaLantern_a", 0.8, 1.2)],
        border=["stk_generic_borderBluePinkA.png", "stk_generic_borderA.png"], water=["oceanicWater.png", "oasis-water.png"],
        p_water=0.9, skies=["summer", "sky", "sky2", "sky3", "gran_paradiso_island", "volcano_island", "color"]),
    "indoor": dict(
        road=["stk_generic_carpet_a.png", "stktex_pupleCarpet_a.png", "wood_planks1.jpg", "stktex_generic_tilesA.png",
              "stktex_generic_tilesB.png", "tiles.png", "marble.jpg", "stktex_generic_marbleA.png", "concrete_plain.png"],
        ground=["stk_generic_carpet_a.png", "stktex_pupleCarpet_a.png", "wood_planks1.jpg", "stktex_generic_tilesB.png",
                "tiles.png", "concrete2.png", "stktex_generic_marbleA.png"],
        wall=["stk_generic_Stucco_a.png", "beige_bricks.jpg", "dark-wall-wood.png", "cottage_wall1.jpg", "city_bricks.png",
              "stk_plasticPanel_a.png", "stk_generic_greyWall_a.png", "stktex_generic_WoodD.png"],
        trees=[], bushes=[],
        props=[("stklib_computer_a", 1.5, 4.0), ("stklib_computerScreenMail_a", 1.0, 2.5), ("stklib_smartphone_a", 0.8, 1.5),
               ("stklib_luggage_a", 2.0, 5.0), ("stklib_armchair_a", 2.0, 5.0), ("stklib_easel_a", 1.5, 3.5),
               ("stklib_candle_a", 1.5, 4.0), ("stklib_oldLibraryLamp_a", 1.5, 3.5), ("stklib_gramophone_a", 0.6, 1.2),
               ("stklib_jackOLantern_a", 1.0, 2.5), ("stklib_giantPlasticBag_a", 1.5, 3.0)],
        big=[("stklib_classchair_a", 0.6, 1.0), ("stklib_balcony_a", 0.8, 1.2)],
        fence=[("stklib_pencilPaint_a", 0.6, 1.0), ("stklib_tiresBarrier_a", 0.9, 1.2)],
        lamp=[("stklib_stkVertical_a", 0.5, 0.9), ("stklib_oldLibraryLamp_a", 1.5, 2.5)],
        border=["stk_generic_borderA.png", "stk_generic_borderBluePinkA.png"], water=[], p_water=0.0, skies=["color"]),
}


def _ignored_textures():
    """Textures whose global material has ignore="Y" (no collision: karts fall through; STK aborts the race load when
    the start line sits on one). Water keeps them: water quads get their own reset material and are not ground."""
    import re
    try:
        txt = open(os.path.join(DATA, "textures", "materials.xml")).read()
    except OSError:
        return set()
    return {m.group(1) for m in re.finditer(r'<material name="([^"]+)"([^>]*)>', txt) if 'ignore="Y"' in m.group(2)}


IGNORED_TEX = _ignored_textures()
for _b in BIOMES.values():
    for _k in ("road", "ground", "wall", "border"):
        _b[_k] = [t for t in _b[_k] if t not in IGNORED_TEX]
        assert _b[_k], _k
GENERIC_ROAD = sorted({t for b in BIOMES.values() for t in b["road"]})
GENERIC_GROUND = sorted({t for b in BIOMES.values() for t in b["ground"]})
GENERIC_WALL = sorted({t for b in BIOMES.values() for t in b["wall"]})
BIOME_P = {"forest": 0.18, "jungle": 0.12, "desert": 0.12, "snow": 0.10, "farm": 0.12, "city": 0.14, "beach": 0.07,
           "indoor": 0.07, "generic": 0.08}
DARK_WALL = ["stk_darkGrayMetal_a.png", "dark-wall-wood.png", "pyramidwall.jpg", "rockwall.jpg", "mossy_stone.png",
             "stktex_generic_stoneWallA.png", "metal_plates.png"]
BRIDGE_TEX = ["concrete_plain.png", "stktex_generic_concreteA.png", "woodBridge.jpg", "stk_greyMetal_a.png",
              "stktex_generic_WoodC.png", "stk_generic_oldbricks_a.png", "stk_metalRustedBlue_a.png"]
RAIL_TEX = ["stk_greyMetal_a.png", "stktex_generic_WoodD.png", "stk_redMetal_a.png", "stk_corrugMetal_a.png", "oldWood.png"]
DARK_WALL, BRIDGE_TEX, RAIL_TEX = ([t for t in L if t not in IGNORED_TEX] for L in (DARK_WALL, BRIDGE_TEX, RAIL_TEX))


def nearest(C, pts, chunk=4096):
    """distance and index of the nearest centerline sample for each point (brute force, chunked)"""
    dist, idx = np.empty(len(pts)), np.empty(len(pts), np.int64)
    for a in range(0, len(pts), chunk):
        d2 = ((pts[a:a + chunk, None, :] - C[None]) ** 2).sum(2)
        k = d2.argmin(1)
        idx[a:a + chunk], dist[a:a + chunk] = k, np.sqrt(d2[np.arange(len(k)), k])
    return dist, idx


# ----------------------------------------------------------------------------- mesh with ground query
class Mesh3(Mesh):
    """Mesh that also remembers drivable / ground triangles, for dropping objects onto the surface."""

    def __init__(self):
        super().__init__()
        self.gtris, self._g = [], False

    def add(self, tex, P, UV, T, ground=None):
        super().add(tex, P, UV, T)
        if self._g if ground is None else ground:
            self.gtris.append(np.asarray(P, np.float64)[np.asarray(T, np.int64)])

    def strip(self, *a, ground=False, **k):
        self._g = ground
        super().strip(*a, **k)
        self._g = False


class GroundQuery:
    def __init__(self, tris, cell=20.0):
        T = np.concatenate(tris)
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        self.T = T[np.abs(nrm[:, 1]) > 1e-6]
        self.cell = cell
        key = np.floor(self.T.mean(1)[:, [0, 2]] / cell).astype(np.int64)
        u, inv = np.unique(key, axis=0, return_inverse=True)
        order = np.argsort(inv.ravel(), kind="stable")
        bounds = np.searchsorted(inv.ravel()[order], np.arange(len(u) + 1))
        self.cells = {tuple(u[i]): order[bounds[i]:bounds[i + 1]] for i in range(len(u))}

    def height(self, x, z):
        k0, k1 = int(math.floor(x / self.cell)), int(math.floor(z / self.cell))
        idx = [self.cells[(a, b)] for a in (k0 - 1, k0, k0 + 1) for b in (k1 - 1, k1, k1 + 1) if (a, b) in self.cells]
        if not idx:
            return None
        T = self.T[np.concatenate(idx)]
        a, b, c = T[:, 0][:, [0, 2]], T[:, 1][:, [0, 2]], T[:, 2][:, [0, 2]]
        v0, v1, v2 = b - a, c - a, np.array([x, z]) - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        u = 1 - v - w
        ins = ok & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if not ins.any():
            return None
        y = u * T[:, 0, 1] + v * T[:, 1, 1] + w * T[:, 2, 1]
        return float(y[ins].max())


# ----------------------------------------------------------------------------- layout
def _fig8_loop(rng):
    """Lemniscate through jittered points: the loop crosses itself once, at ~60-120 degrees."""
    K = int(rng.integers(14, 22))
    t = (np.arange(K) + rng.uniform(-0.2, 0.2, K)) / K * 2 * np.pi
    x = np.sin(t)
    x = np.where(x > 0, x * rng.uniform(0.7, 1.3), x * rng.uniform(0.7, 1.3))
    z = np.sin(t) * np.cos(t) * rng.uniform(0.9, 1.8)
    P = np.stack([x, z], 1) + rng.normal(0, 0.03, (K, 2))
    return catmull_rom_closed(P)


def _pair_dist(C, ds, skip_m):
    n = len(C)
    sub = np.arange(0, n, 2)
    D = np.linalg.norm(C[:, None] - C[None, sub], axis=2)
    sep = np.abs(np.arange(n)[:, None] - sub[None])
    sep = np.minimum(sep, n - sep) * ds
    D[sep < skip_m] = np.inf
    return D, sub


def make_centerline3(rng, ds=1.0):
    # pick the layout family first and retry within it, so the 20/55/25 mix survives rejection sampling
    # (sampling the family per attempt gave ~48% fig8 / 7% radial, since grid/radial get rejected more often)
    r = rng.random()
    kind0 = "fig8" if r < 0.2 else ("grid" if r < 0.75 else "radial")
    for attempt in range(1200):
        kind = kind0 if attempt < 800 else "grid"
        C = {"fig8": _fig8_loop, "grid": _polyomino_loop, "radial": _radial_loop}[kind](rng)
        c, s = math.cos(a := rng.uniform(0, 2 * np.pi)), math.sin(a)
        C = (C - C.mean(0)) @ np.array([[c, -s], [s, c]]) * rng.uniform(0.75, 1.3, 2)
        _, L0 = resample_closed(C, 0.01)
        target = rng.uniform(600 if kind == "fig8" else 500, 1700)
        C, L = resample_closed(C * (target / L0), ds)
        w0 = rng.uniform(5.5, 16.0) if rng.random() < 0.85 else rng.uniform(5.0, 7.0)
        if min_radius(C, ds) < max(6.0, 0.5 * w0 + 1.5):
            continue
        D, sub = _pair_dist(C, ds, 50.0)
        close = D < 1.25 * w0 + 9.0
        cross = None
        if kind != "fig8":
            if close.any():
                continue
        else:
            if not close.any():
                continue
            i0, jj = np.unravel_index(np.argmin(D), D.shape)
            j0 = sub[jj]
            if D[i0, jj] > 2.0:                                          # must actually cross
                continue
            n = len(C)
            ii, kk = np.nonzero(close)
            si = np.minimum(np.abs(ii - i0), n - np.abs(ii - i0))
            sj = np.minimum(np.abs(sub[kk] - j0), n - np.abs(sub[kk] - j0))
            si2 = np.minimum(np.abs(ii - j0), n - np.abs(ii - j0))
            sj2 = np.minimum(np.abs(sub[kk] - i0), n - np.abs(sub[kk] - i0))
            span = 3 * w0 + 40
            if not np.all(((si < span) & (sj < span)) | ((si2 < span) & (sj2 < span))):
                continue                                                 # a second close approach
            h = heading(C)
            if abs(float(h[i0] @ h[j0])) > 0.6:                          # crossing angle < ~53 deg
                continue
            sep = min(abs(i0 - j0), n - abs(i0 - j0)) * ds
            if sep < 200:
                continue
            cross = (int(i0), int(j0))
        if rng.random() < 0.5:
            C = C[::-1].copy()
            if cross:
                n = len(C)
                cross = (n - 1 - cross[0], n - 1 - cross[1])
        if cross:                                                       # put the start far from the crossing
            n = len(C)
            sh = (cross[0] + n // 4) % n
            if min(abs(sh - cross[1]), n - abs(sh - cross[1])) < 80:
                sh = (cross[0] + n // 2 + n // 4) % n
            C = np.roll(C, -sh, 0)
            cross = ((cross[0] - sh) % n, (cross[1] - sh) % n)
        return C, L, w0, kind, cross
    raise RuntimeError("no valid centerline")


def circ(i, j, n):
    d = np.abs(np.asarray(i) - np.asarray(j))
    return np.minimum(d, n - d)


def raised(n, center, flat, ramp):
    """1 on |s - center| < flat, cosine ramp to 0 over the next `ramp` samples (closed loop)."""
    d = circ(np.arange(n), center, n).astype(float)
    u = np.clip((d - flat) / max(ramp, 1.0), 0, 1)
    return 0.5 + 0.5 * np.cos(np.pi * u)


def section_mask(rng, n, count, lo, hi, avoid):
    """`count` random sections of lo..hi samples, not touching `avoid` (bool per sample, dilated by 25)."""
    m = np.zeros(n, bool)
    av = avoid.copy()
    for _ in range(count * 20):
        if count <= 0:
            break
        k = int(rng.uniform(lo, hi))
        a = int(rng.integers(n))
        idx = np.arange(a, a + k) % n
        if av[np.arange(a - 25, a + k + 25) % n].any():
            continue
        m[idx] = True
        av[np.arange(a - 25, a + k + 25) % n] = True
        count -= 1
    return m


# ----------------------------------------------------------------------------- generate
def generate3(seed, out_dir, name, skies):
    rng = np.random.default_rng(seed)
    ds = 1.0
    bnames = list(BIOME_P)
    biome = bnames[int(rng.choice(len(bnames), p=np.array(list(BIOME_P.values())) / sum(BIOME_P.values())))]
    if biome == "generic":
        B = dict(BIOMES[str(rng.choice(["forest", "farm", "city", "desert"]))])
        B.update(road=GENERIC_ROAD, ground=GENERIC_GROUND, wall=GENERIC_WALL,
                 skies=list(skies))
    else:
        B = BIOMES[biome]
    indoor = biome == "indoor"

    C, L, w0, kind, cross = make_centerline3(rng, ds)
    n = len(C)
    W = w0 * (1.0 + periodic_noise(rng, n, 4, rng.uniform(0.0, 0.25)))
    # chokepoints
    for _ in range(int(rng.choice([0, 0, 1, 2, 3]))):
        c = int(rng.integers(n))
        depth = rng.uniform(0.2, 0.45)
        W *= 1.0 - depth * raised(n, c, rng.uniform(5, 30), rng.uniform(15, 40))
    W = np.maximum(W, 4.5)

    # elevation
    A = (rng.uniform(0.0, 20.0) if rng.random() < 0.8 else 0.0) * (0.3 if indoor else 1.0)
    if cross:
        A = min(A, 6.0)
    H = periodic_noise(rng, n, int(rng.integers(2, 7)), A)
    gmax = rng.uniform(0.08, 0.2)
    grade = np.abs(np.diff(np.append(H, H[0]))) / ds
    if grade.max() > gmax:
        H *= gmax / grade.max()
    if cross:
        i0, j0 = cross
        need = rng.uniform(7.5, 10.0) + max(0.0, H[j0] - H[i0])
        flat = (W[i0] + W[j0]) / 2 + 10
        ramp_len = need * np.pi / (2 * 0.9 * max(gmax, 0.12))
        H = H + need * raised(n, i0, flat, ramp_len)
    H -= H.min()
    D = heading(C)
    left = np.stack([-D[:, 1], D[:, 0]], 1)
    ground_y = -0.05

    def P3(xz, y):
        return np.stack([xz[:, 0], y, xz[:, 1]], 1)

    # bridge: parts of the road above another part of the road
    Dm, sub = _pair_dist(C, ds, 60.0)
    dh = H[:, None] - H[None, sub]
    reach = (W[:, None] + W[None, sub]) / 2 + 2 * np.maximum(dh, 0) + 6
    bridge = ((Dm < reach) & (dh > 2.5)).any(1)
    under = ((Dm < (W[:, None] + W[None, sub]) / 2 + 3) & (dh < -2.5)).any(1)
    if bridge.any():                                 # make the bridge one contiguous section with margin
        bi = np.flatnonzero(bridge)
        bridge = np.zeros(n, bool)
        for i in bi:
            bridge[np.arange(i - 6, i + 7) % n] = True

    start_zone = circ(np.arange(n), 0, n) < 40
    # tunnels and overpasses
    p_tun = 0.15 if indoor else 0.35
    tunnel = section_mask(rng, n, int(rng.integers(1, 4)) if rng.random() < p_tun else 0, 40, 160,
                          bridge | under | start_zone)
    overp = []
    if rng.random() < 0.3:
        for _ in range(int(rng.integers(1, 3))):
            for _ in range(30):
                i = int(rng.integers(n))
                blk = bridge | under | tunnel | start_zone
                if not blk[np.arange(i - 30, i + 31) % n].any():
                    overp.append(i)
                    break

    # textures
    road_texs = list(rng.choice(B["road"], size=int(rng.choice([1, 1, 2, 3])), replace=False))
    ground_choices = [g for g in B["ground"] if g not in road_texs] or GENERIC_GROUND
    ground_tex = str(rng.choice(ground_choices))
    wall_tex = str(rng.choice(B["wall"]))
    tun_tex = str(rng.choice(DARK_WALL if rng.random() < 0.5 else B["wall"]))
    road_tile = rng.uniform(4.0, 12.0)
    mesh = Mesh3()

    # road sections: switch surface at chunk boundaries
    nch = (n + 63) // 64
    ch_tex = []
    cur = 0
    for c in range(nch):
        if c > 0 and len(road_texs) > 1 and rng.random() < 0.25:
            cur = (cur + 1) % len(road_texs)
        ch_tex.append(road_texs[cur])

    idx_all = np.append(np.arange(n), 0)
    Lp, Rp = C + left * (W / 2)[:, None], C - left * (W / 2)[:, None]
    p_wall = rng.uniform(0.0, 0.8)
    wall_h = rng.uniform(0.6, 3.0)
    wall_gap = rng.uniform(0.0, 1.5)

    def wall_mask():
        m, i = np.zeros(n, bool), 0
        on = rng.random() < p_wall
        while i < n:
            k = int(rng.uniform(40, 250))
            m[i:i + k] = on
            i += k
            on = rng.random() < p_wall
        return m & ~bridge & ~tunnel

    wl, wr = wall_mask(), wall_mask()
    prof = {}
    for sgn in (1.0, -1.0):
        bh, w1, pl = edge_profile(rng, C, W, left, H, sgn, ds, ground_y)
        flat = tunnel | under
        bh, w1, pl = np.where(flat, 0.0, bh), np.where(flat, 0.3, w1), np.where(flat, 0.0, pl)
        prof[sgn] = (bh, w1, pl)
    ext = np.maximum(*[prof[s][1] + prof[s][2] + np.maximum(4.0, 2.0 * (H + prof[s][0] - ground_y)) for s in (1.0, -1.0)])

    # curbs
    th = np.unwrap(np.arctan2(D[:, 1], D[:, 0]))
    kappa = np.abs(np.gradient(th)) / ds
    kappa = np.convolve(np.concatenate([kappa[-10:], kappa, kappa[:10]]), np.ones(21) / 21, mode="valid")
    curb_mode = rng.choice(["none", "bends", "all"], p=[0.55, 0.25, 0.2])
    curb = np.zeros(n, bool) if curb_mode == "none" else (np.ones(n, bool) if curb_mode == "all" else kappa > 1 / 60)
    curb &= ~tunnel
    curb_tex = str(rng.choice(B["border"]))
    curb_w = rng.uniform(0.5, 1.3)

    def segs(mask_chunk):
        """split chunk positions into runs of equal mask value; runs share their boundary sample"""
        out, a = [], 0
        m = len(mask_chunk)
        for k in range(1, m):
            if mask_chunk[k] != mask_chunk[k - 1]:
                out.append((a, k, bool(mask_chunk[a])))
                a = k
        out.append((a, m - 1, bool(mask_chunk[a])))
        return [(a, b, v) for a, b, v in out if b > a]

    bridge_tex = str(rng.choice(BRIDGE_TEX))
    rail_tex = str(rng.choice(RAIL_TEX))
    for ci, c0 in enumerate(range(0, n, 64)):
        idx = idx_all[c0:min(c0 + 65, n + 1)]
        v = (c0 + np.arange(len(idx))) * ds / road_tile
        y = H[idx] + 0.0
        mesh.strip(ch_tex[ci], P3(Lp[idx], y), P3(Rp[idx], y), 0.0, W[idx].mean() / road_tile, v, ground=True)
        gy = np.full(len(idx), ground_y)
        for a, b, isbr in segs(bridge[idx]):
            j = idx[a:b + 1]
            vv = v[a:b + 1]
            yy = H[j]
            if isbr:
                # deck: underside, side faces, railings
                mesh.strip(bridge_tex, P3(Lp[j], yy - 1.0), P3(Rp[j], yy - 1.0), 0.0, W[j].mean() / 4.0, vv, up=False, both=True)
                for E in (Lp, Rp):
                    mesh.strip(bridge_tex, P3(E[j], yy - 1.0), P3(E[j], yy + 0.01), 0.0, 0.25, vv, up=False, both=True)
                    mesh.strip(rail_tex, P3(E[j], yy), P3(E[j], yy + 1.1), 0.0, 0.3, vv * road_tile / 2, up=False, both=True)
                continue
            for sgn, E in ((1.0, Lp), (-1.0, Rp)):
                bh, w1, pl = (q[j] for q in prof[sgn])
                out = sgn * left[j]
                yc = yy + bh
                r2 = np.maximum(4.0, 2.0 * (yc - ground_y))
                pts = [P3(E[j], yy), P3(E[j] + out * w1[:, None], yc), P3(E[j] + out * (w1 + pl)[:, None], yc),
                       P3(E[j] + out * (w1 + pl + r2)[:, None], np.full(len(j), ground_y))]
                for pa, pb in zip(pts[:-1], pts[1:]):
                    wdt = float(np.linalg.norm(pb - pa, axis=1).mean())
                    mesh.strip(ground_tex, pa, pb, 0.0, max(wdt, 0.1) / 8.0, vv * road_tile / 8.0, ground=True)
        # curbs: strips just inside the road edge
        for a, b, on in segs(curb[idx]):
            if not on:
                continue
            j = idx[a:b + 1]
            vv = (c0 + a + np.arange(len(j))) * ds / (curb_w * 3.0)
            for sgn, E in ((1.0, Lp), (-1.0, Rp)):
                inner = E[j] - sgn * left[j] * curb_w
                mesh.strip(curb_tex, P3(E[j], H[j] + 0.03), P3(inner, H[j] + 0.03), 0.0, 1.0, vv)
        # plain walls (v1)
        for mask, side in ((wl, 1.0), (wr, -1.0)):
            m = mask[idx]
            if not m.any():
                continue
            for a, b in _runs(m):
                j = idx[a:b + 1]
                if len(j) < 2:
                    continue
                base = C[j] + side * left[j] * (W[j] / 2 + wall_gap)[:, None]
                vv = (c0 + a + np.arange(len(j))) * ds / 4.0
                mesh.strip(wall_tex, P3(base, H[j] - 3.0), P3(base, H[j] + wall_h), 0.0, (wall_h + 3.0) / 4.0, vv,
                           up=False, both=True)

    # tunnels
    tun_h = rng.uniform(5.0, 9.0)
    for a, b in _runs(tunnel):
        j = np.arange(a, b + 2) % n
        vv = np.arange(len(j)) * ds / 4.0
        side = {}
        for sgn in (1.0, -1.0):
            base = C[j] + sgn * left[j] * (W[j] / 2 + 0.25)[:, None]
            side[sgn] = base
            mesh.strip(tun_tex, P3(base, H[j] - 1.0), P3(base, H[j] + tun_h), 0.0, (tun_h + 1) / 4.0, vv, up=False, both=True)
        mesh.strip(tun_tex, P3(side[1.0], H[j] + tun_h), P3(side[-1.0], H[j] + tun_h), 0.0, W[j].mean() / 4.0, vv,
                   up=False, both=True)
        # portals: facade around each opening
        fw = rng.uniform(4.0, 10.0)
        top = rng.uniform(2.0, 6.0)
        for e in (j[0], j[-1]):
            for sgn in (1.0, -1.0):
                p0 = C[e] + sgn * left[e] * (W[e] / 2 + 0.25)
                p1 = C[e] + sgn * left[e] * (W[e] / 2 + 0.25 + fw)
                A_ = np.array([[p0[0], H[e] - 2.0, p0[1]], [p1[0], H[e] - 2.0, p1[1]]])
                B_ = A_ + np.array([0.0, tun_h + top + 2.0, 0.0])
                mesh.strip(tun_tex, A_, B_, 0.0, (tun_h + top + 2) / 4.0, np.array([0.0, fw / 4.0]), up=False, both=True)
            pL = C[e] + left[e] * (W[e] / 2 + 0.25 + fw)
            pR = C[e] - left[e] * (W[e] / 2 + 0.25 + fw)
            A_ = np.array([[pL[0], H[e] + tun_h, pL[1]], [pR[0], H[e] + tun_h, pR[1]]])
            mesh.strip(tun_tex, A_, A_ + [0, top, 0], 0.0, top / 4.0, np.array([0.0, (W[e] + 2 * fw) / 4.0]), up=False, both=True)

    # decorative overpasses
    for i in overp:
        hgt = H[i] + rng.uniform(6.0, 9.0)
        span = W[i] / 2 + rng.uniform(4.0, 10.0)
        dw = rng.uniform(3.0, 8.0)
        t = D[i]
        corners = [C[i] + left[i] * sx + t * sz for sx, sz in ((span, -dw / 2), (-span, -dw / 2))]
        A_ = np.array([[p[0], hgt, p[1]] for p in corners])
        Bk = A_ + np.array([t[0] * dw, 0.0, t[1] * dw])
        tex = str(rng.choice(BRIDGE_TEX))
        mesh.strip(tex, A_, Bk, 0.0, dw / 4.0, np.array([0.0, 2 * span / 4.0]), up=False, both=True)
        mesh.strip(tex, A_ - [0, 1.0, 0], A_, 0.0, 0.25, np.array([0.0, 2 * span / 4.0]), up=False, both=True)
        mesh.strip(tex, Bk - [0, 1.0, 0], Bk, 0.0, 0.25, np.array([0.0, 2 * span / 4.0]), up=False, both=True)
        rail = str(rng.choice(RAIL_TEX))
        mesh.strip(rail, A_, A_ + [0, 1.1, 0], 0.0, 0.3, np.array([0.0, 2 * span / 2.0]), up=False, both=True)
        mesh.strip(rail, Bk, Bk + [0, 1.1, 0], 0.0, 0.3, np.array([0.0, 2 * span / 2.0]), up=False, both=True)
        for sgn in (1.0, -1.0):
            pc = C[i] + sgn * left[i] * (W[i] / 2 + max(prof[sgn][1][i] + prof[sgn][2][i], 1.0) + 1.5)
            _cyl(mesh, tex, pc, 0.8, 0.8, hgt - (H[i] - 3.0), H[i] - 3.0)

    # terrain / room
    lo, hi = C.min(0) - (60.0 if indoor else 450.0), C.max(0) + (60.0 if indoor else 450.0)
    res = 8.0
    xs, zs = np.arange(lo[0], hi[0] + res, res), np.arange(lo[1], hi[1] + res, res)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    pts = np.stack([X.ravel(), Z.ravel()], 1)
    dist, near = nearest(C, pts)
    dfree = dist - W[near] / 2 - ext[near]
    water = bool(B["water"]) and rng.random() < B["p_water"]
    if indoor:
        Y = np.full(len(pts), ground_y)
    else:
        def field(k, lam_lo, lam_hi):
            f = np.zeros(len(pts))
            for _ in range(k):
                ang = rng.uniform(0, 2 * np.pi)
                lam = rng.uniform(lam_lo, lam_hi)
                f += rng.uniform(0.5, 1.0) * np.sin((pts @ np.array([math.cos(ang), math.sin(ang)])) * 2 * np.pi / lam
                                                    + rng.uniform(0, 2 * np.pi))
            return f / max(np.abs(f).max(), 1e-6)

        A1 = rng.uniform(0.0, 25.0) if rng.random() < 0.8 else 0.0
        A2 = rng.uniform(20.0, 160.0) if rng.random() < 0.7 else 0.0
        near_ramp = np.clip((dfree - 3.0) / rng.uniform(20.0, 70.0), 0, 1)
        near_ramp = near_ramp * near_ramp * (3 - 2 * near_ramp)
        far_ramp = np.clip((dfree - rng.uniform(100, 200)) / 200.0, 0, 1)
        hills = field(6, 60, 260)
        if water:
            hills = hills - rng.uniform(0.0, 0.6)                    # part of the land below sea level
            hills = np.where(hills < 0, hills * 0.3, hills)
        else:
            hills = 0.5 * (hills + 1.0)
        ridge = 1.0 - np.abs(field(5, 150, 450))
        Y = ground_y + A1 * near_ramp * hills + A2 * far_ramp * ridge ** 2
        if water:
            Y = np.where(near_ramp > 0, Y, ground_y)
    Yg = Y.reshape(X.shape)
    for gi in range(0, len(xs) - 1, 32):
        for gj in range(0, len(zs) - 1, 32):
            sx, sz = slice(gi, min(gi + 33, len(xs))), slice(gj, min(gj + 33, len(zs)))
            Xs, Zs, Ys = X[sx, sz], Z[sx, sz], Yg[sx, sz]
            a, b = Xs.shape
            P = np.stack([Xs.ravel(), Ys.ravel(), Zs.ravel()], 1)
            UV = np.stack([(Xs - Xs.min()).ravel(), (Zs - Zs.min()).ravel()], 1) / 8.0
            ii, jj = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing="ij")
            q = (ii * b + jj).ravel()
            T = np.concatenate([np.stack([q, q + 1, q + b], 1), np.stack([q + 1, q + b + 1, q + b], 1)])
            pa, pb, pc = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
            fl = np.cross(pb - pa, pc - pa)[:, 1] < 0
            T[fl] = T[fl][:, [0, 2, 1]]
            mesh.add(ground_tex, P, UV, T, ground=True)
    water_tex = None
    if water:
        water_tex = str(rng.choice(B["water"]))
        wy = ground_y - 0.35
        for x in np.arange(lo[0], hi[0], 100.0):
            for z in np.arange(lo[1], hi[1], 100.0):
                Pq = np.array([[x, wy, z], [x + 100, wy, z], [x, wy, z + 100], [x + 100, wy, z + 100]])
                UV = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float) * 100.0 / 16.0
                T = np.array([[0, 2, 1], [1, 2, 3]])
                pa, pb, pc = Pq[T[:, 0]], Pq[T[:, 1]], Pq[T[:, 2]]
                fl = np.cross(pb - pa, pc - pa)[:, 1] < 0
                T[fl] = T[fl][:, [0, 2, 1]]
                mesh.add(water_tex, Pq, UV, T, ground=False)
    room_h = 0.0
    if indoor:
        room_h = H.max() + rng.uniform(20.0, 60.0)
        rw = str(rng.choice(B["wall"]))
        cs = [np.array([lo[0], lo[1]]), np.array([hi[0], lo[1]]), np.array([hi[0], hi[1]]), np.array([lo[0], hi[1]])]
        for p, q in zip(cs, cs[1:] + cs[:1]):
            A_ = np.array([[p[0], ground_y - 1, p[1]], [q[0], ground_y - 1, q[1]]])
            mesh.strip(rw, A_, A_ + [0, room_h + 1, 0], 0.0, (room_h + 1) / 6.0,
                       np.array([0.0, np.linalg.norm(q - p) / 6.0]), up=False, both=True)
        cy = ground_y + room_h
        Pq = np.array([[lo[0], cy, lo[1]], [hi[0], cy, lo[1]], [lo[0], cy, hi[1]], [hi[0], cy, hi[1]]])
        mesh.add(str(rng.choice(B["wall"] + ["stk_generic_Stucco_a.png"])), Pq,
                 np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float) * 8.0, np.array([[0, 1, 2], [1, 3, 2], [0, 2, 1], [1, 2, 3]]))

    # ---- library objects
    gq = GroundQuery(mesh.gtris)
    blocked = bridge | under | tunnel
    for i in overp:
        blocked[np.arange(i - 12, i + 13) % n] = True
    libs = []

    def edge_dist(p):
        e = np.linalg.norm(C - p, axis=1) - W / 2
        k = int(e.argmin())
        return float(e[k]), k

    def foot(name, s):
        if name not in LIB:
            return 1.0
        lo_, hi_ = np.array(LIB[name]["lo"]), np.array(LIB[name]["hi"])
        xz = [lo_[[0, 2]], hi_[[0, 2]], np.array([lo_[0], hi_[2]]), np.array([hi_[0], lo_[2]])]
        return max(np.linalg.norm(v) for v in xz) * s

    def put(name, p, rot, s, clearance):
        if name not in LIB:
            return False
        if indoor and not (lo[0] + 3 < p[0] < hi[0] - 3 and lo[1] + 3 < p[1] < hi[1] - 3):
            return False
        de, k = edge_dist(p)
        if de < clearance or (blocked[k] and de < 25):
            return False
        y = gq.height(float(p[0]), float(p[1]))
        if y is None or (water and y < ground_y - 0.2):
            return False
        libs.append((name, float(p[0]), y - 0.05, float(p[1]), float(rot), float(s)))
        return True

    def pick(lst):
        e = lst[int(rng.integers(len(lst)))]
        return e[0], rng.uniform(e[1], e[2])

    cap = 1100
    # trees close to the road (black_forest-like walls of trees) and scattered far
    if B["trees"]:
        tset = [B["trees"][i] for i in rng.choice(len(B["trees"]), size=min(len(B["trees"]), int(rng.integers(1, 4))), replace=False)]
        dens = rng.uniform(0.0, 0.45) if rng.random() < 0.85 else 0.0
        for _ in range(int(dens * L * 2)):
            i = int(rng.integers(n)); sgn = rng.choice([-1.0, 1.0])
            nm, s = pick(tset)
            off = W[i] / 2 + rng.uniform(2.0, 14.0)
            put(nm, C[i] + sgn * left[i] * off, rng.uniform(0, 360), s, 1.2 + 0.6 * s)
        for _ in range(int(rng.uniform(30, 350))):
            i = int(rng.integers(n)); sgn = rng.choice([-1.0, 1.0])
            nm, s = pick(tset)
            put(nm, C[i] + sgn * left[i] * (W[i] / 2 + rng.uniform(14.0, 160.0)), rng.uniform(0, 360), s, 2.0)
    if B["bushes"]:
        bset = [B["bushes"][i] for i in rng.choice(len(B["bushes"]), size=min(len(B["bushes"]), int(rng.integers(1, 4))), replace=False)]
        for _ in range(int(rng.uniform(0.0, 0.3) * L)):
            i = int(rng.integers(n)); sgn = rng.choice([-1.0, 1.0])
            nm, s = pick(bset)
            put(nm, C[i] + sgn * left[i] * (W[i] / 2 + rng.uniform(0.8, 25.0)), rng.uniform(0, 360), s,
                0.5 + (foot(nm, s) if LIB.get(nm, {}).get("collide") else 0.0))
    for _ in range(int(rng.uniform(60, 220) if indoor else rng.uniform(0, 25))):
        nm, s = pick(B["props"])
        i = int(rng.integers(n)); sgn = rng.choice([-1.0, 1.0])
        put(nm, C[i] + sgn * left[i] * (W[i] / 2 + rng.uniform(2.0, 40.0)), rng.uniform(0, 360), s, 1.0 + foot(nm, s))
    for _ in range(int(rng.uniform(5, 30) if indoor else rng.uniform(0, 14))):
        nm, s = pick(B["big"])
        i = int(rng.integers(n)); sgn = rng.choice([-1.0, 1.0])
        r = foot(nm, s)
        put(nm, C[i] + sgn * left[i] * (W[i] / 2 + r + rng.uniform(4.0, 60.0)), rng.uniform(0, 360), s, 3.0 + r)
    # rows along the road: fences and lamps / banners
    rot_sign = ROT_SIGN
    for kind_, plist, pk in (("fence", B["fence"], 0.45), ("lamp", B["lamp"], 0.45)):
        if not plist or rng.random() > pk:
            continue
        nm, s = pick(plist)
        if nm not in LIB:
            continue
        length = (LIB[nm]["hi"][0] - LIB[nm]["lo"][0]) * s
        step = length * 1.02 if kind_ == "fence" else rng.uniform(12.0, 35.0)
        off0 = rng.uniform(1.0, 3.5)
        for sgn in (1.0, -1.0):
            if rng.random() < 0.35:
                continue
            i = int(rng.integers(n))
            run_len = int(rng.uniform(60, 400)) if rng.random() < 0.7 else n
            sacc = 0.0
            for k in range(run_len):
                j = (i + k) % n
                sacc += ds
                if sacc < step:
                    continue
                sacc = 0.0
                if blocked[j]:
                    continue
                prof_off = prof[sgn][1][j] + prof[sgn][2][j] if kind_ == "fence" else 0.0
                p = C[j] + sgn * left[j] * (W[j] / 2 + off0 + (prof_off if prof[sgn][0][j] < 0.8 else 0.0))
                rot = rot_sign * math.degrees(math.atan2(D[j][1], D[j][0])) if kind_ == "fence" else \
                    rot_sign * math.degrees(math.atan2(-sgn * left[j][1], -sgn * left[j][0]))
                if kind_ == "fence":
                    ends = [p + D[j] * length / 2, p - D[j] * length / 2]
                    if min(edge_dist(e)[0] for e in ends) < 0.6:
                        continue
                put(nm, p, rot, s, 0.6)
    libs = libs[:cap] if len(libs) <= cap else [libs[i] for i in sorted(rng.choice(len(libs), cap, replace=False))]

    # ---- items on the road
    items = []
    for _ in range(int(rng.integers(0, 6))):
        i = int(rng.integers(n))
        if start_zone[i] or bridge[i]:
            continue
        k = int(rng.integers(3, 6))
        for u in np.linspace(-0.35, 0.35, k):
            p = C[i] + left[i] * u * W[i]
            items.append(("item", p[0], H[i] + 0.3, p[1]))
    for typ, cnt in (("banana", int(rng.integers(0, 8))), ("small-nitro", int(rng.integers(0, 6))),
                     ("big-nitro", int(rng.integers(0, 2)))):
        for _ in range(cnt):
            i = int(rng.integers(n))
            if start_zone[i]:
                continue
            p = C[i] + left[i] * rng.uniform(-0.4, 0.4) * W[i]
            items.append((typ, p[0], H[i] + 0.3, p[1]))

    # ---- files
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    nv, nt = mesh.write_spm(os.path.join(d, "proc_track.spm"))
    sky = "color" if indoor else str(rng.choice([s for s in B["skies"] if s == "color" or s in skies]))
    write_xml3(d, name, rng, C, Lp, Rp, H, ground_tex, water_tex, sky, skies, libs, items, cross, indoor, biome)
    return dict(name=name, kind=kind, biome=biome, length=float(L), width=float(w0), hills=float(H.max()),
                walls=float((wl.mean() + wr.mean()) / 2), props=len(libs), road="+".join(road_texs), ground=ground_tex,
                wall=wall_tex, verts=nv, tris=nt, C=C, W=W, tunnels=int(len(_runs(tunnel))), overpasses=len(overp),
                bridge=bool(bridge.any()), items=len(items), sky=sky, water=water)


ROT_SIGN = -1.0      # STK hpr heading sign relative to atan2(dz, dx) (checked visually with fence rows)


def write_xml3(d, name, rng, C, Lp, Rp, H, ground_tex, water_tex, sky, skies, libs, items, cross, indoor, biome):
    open(os.path.join(d, "track.xml"), "w").write(
        f'<?xml version="1.0"?>\n<track name="{name}" version="7" groups="proc" designer="procgen" '
        f'music="garden.music" screenshot="screenshot.jpg" smooth-normals="false" default-number-of-laps="3" '
        f'reverse="N" is-during-day="Y" shadows="N">\n</track>\n')
    mood = rng.choice(["day", "sunset", "dusk", "overcast"], p=[0.55, 0.18, 0.1, 0.17])
    el = math.radians(rng.uniform(8, 25) if mood == "sunset" else rng.uniform(20, 85))
    az = rng.uniform(0, 2 * math.pi)
    sun = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)]) * 500
    if mood == "day":
        diffuse = rng.uniform(0.75, 1.0, 3) * rng.uniform(170, 255); ambient = rng.uniform(0.7, 1.0, 3) * rng.uniform(60, 170)
    elif mood == "sunset":
        diffuse = np.array([255, rng.uniform(120, 200), rng.uniform(40, 120)]); ambient = np.array([rng.uniform(70, 140), rng.uniform(50, 100), rng.uniform(40, 90)])
    elif mood == "dusk":
        diffuse = rng.uniform(0.5, 0.9, 3) * rng.uniform(60, 130); ambient = np.array([rng.uniform(25, 60), rng.uniform(30, 65), rng.uniform(55, 110)])
    else:
        g = rng.uniform(120, 190); diffuse = np.full(3, g) * rng.uniform(0.9, 1.0, 3); ambient = np.full(3, rng.uniform(90, 150))
    if indoor:
        sun = np.array([rng.uniform(-100, 100), 500.0, rng.uniform(-100, 100)])
        diffuse = rng.uniform(0.8, 1.0, 3) * rng.uniform(150, 230); ambient = rng.uniform(0.85, 1.0, 3) * rng.uniform(110, 190)
    diffuse, ambient = np.clip(diffuse, 0, 255).astype(int), np.clip(ambient, 0, 255).astype(int)
    fog = (rng.random() < (0.7 if mood in ("overcast", "dusk") else 0.35)) and not indoor
    base = {"day": (110, 150, 210), "sunset": (200, 120, 70), "dusk": (30, 40, 80), "overcast": (150, 155, 160)}[mood]
    fogc = np.clip(np.array(base) * rng.uniform(0.7, 1.15, 3), 0, 255).astype(int)
    if sky == "color":
        skyc = np.clip(np.array(base) * rng.uniform(0.6, 1.2, 3), 0, 255).astype(int)
        if indoor:
            skyc = rng.integers(60, 230, 3)
        sky_xml = f'  <sky-color rgb="{skyc[0]} {skyc[1]} {skyc[2]}"/>\n'
    else:
        sky_xml = f'  <sky-box texture="{" ".join(skies[sky])}"/>\n'
    n = len(C)
    Dh = heading(C)
    lft = np.stack([-Dh[:, 1], Dh[:, 0]], 1)

    def cline(i):
        a, b = Lp[i] + lft[i] * 4.0, Rp[i] - lft[i] * 4.0
        return f'p1="{a[0]:.2f} {H[i]:.2f} {a[1]:.2f}" p2="{b[0]:.2f} {H[i]:.2f} {b[1]:.2f}"'

    c1, c2 = n // 3, 2 * n // 3
    if cross:                                     # keep the check lines away from both branches of the crossing
        def ok(i):
            return min(circ(i, cross[0], n), circ(i, cross[1], n)) > 100
        cand = [i for i in range(n // 6, 5 * n // 6, 5) if ok(i)]
        if cand:
            c1 = min(cand, key=lambda i: abs(i - n // 3))
            c2 = min([i for i in cand if i > c1 + n // 6] or [c1 + n // 4], key=lambda i: abs(i - 2 * n // 3))
    checks = ('  <checks>\n'
              '    <check-lap kind="lap" same-group="0" other-ids="1"/>\n'
              f'    <check-line kind="activate" other-ids="2" {cline(c1)} same-group="1"/>\n'
              f'    <check-line kind="activate" other-ids="0" {cline(c2 % n)} same-group="2"/>\n'
              '  </checks>\n')
    lib_xml = "".join(f'  <library name="{nm}" id="{nm}_{k}" xyz="{x:.2f} {y:.2f} {z:.2f}" hpr="0.0 {r:.1f} 0.0" '
                      f'scale="{s:.2f} {s:.2f} {s:.2f}"/>\n' for k, (nm, x, y, z, r, s) in enumerate(libs))
    item_xml = "".join(f'  <{t} x="{x:.2f}" y="{y:.2f}" z="{z:.2f}"/>\n' for t, x, y, z in items)
    open(os.path.join(d, "scene.xml"), "w").write(
        '<?xml version="1.0"?>\n<scene>\n'
        '  <track model="proc_track.spm" x="0" y="0" z="0"/>\n'
        f'  <sun fog="{"true" if fog else "false"}" fog-color="{fogc[0]} {fogc[1]} {fogc[2]}" fog-max="{rng.uniform(0.2, 0.8):.2f}" '
        f'fog-start="{rng.uniform(10, 80):.1f}" fog-end="{rng.uniform(150, 600):.1f}" xyz="{sun[0]:.1f} {sun[1]:.1f} {sun[2]:.1f}" '
        f'sun-diffuse="{diffuse[0]} {diffuse[1]} {diffuse[2]}" ambient="{ambient[0]} {ambient[1]} {ambient[2]}"/>\n'
        + sky_xml +
        '  <camera far="1500.0"/>\n' + checks + lib_xml + item_xml +
        '  <default-start karts-per-row="2" forwards-distance="1.10" sidewards-distance="3.00" upwards-distance="1.10"/>\n'
        '</scene>\n')
    mats = [f'  <material name="{ground_tex}" slowdown-time="{rng.uniform(0.8, 2.0):.2f}" max-speed="{rng.uniform(0.35, 0.7):.2f}"/>\n']
    if water_tex:
        mats.append(f'  <material name="{water_tex}" reset="Y" collision-detect="Y" collision-reaction="reset"/>\n')
    open(os.path.join(d, "materials.xml"), "w").write('<?xml version="1.0"?>\n<materials>\n' + "".join(mats) + '</materials>\n')
    q = np.arange(0, n, 4)
    y = H[q] + 0.05
    Lq = np.stack([Lp[q, 0], y, Lp[q, 1]], 1)
    Rq = np.stack([Rp[q, 0], y, Rp[q, 1]], 1)
    f = lambda v: f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}"
    lines = ['<?xml version="1.0"?>', "<quads>", '  <height-testing min="-1.0" max="5.0"/>']
    m = len(q)
    for k in range(m):
        p0, p1 = (f(Lq[0]), f(Rq[0])) if k == 0 else (f"{k - 1}:3", f"{k - 1}:2")
        p2, p3 = ("0:1", "0:0") if k == m - 1 else (f(Rq[k + 1]), f(Lq[k + 1]))
        lines.append(f'  <quad p0="{p0}" p1="{p1}" p2="{p2}" p3="{p3}"/>')
    lines.append("</quads>")
    open(os.path.join(d, "quads.xml"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(d, "graph.xml"), "w").write(
        f'<?xml version="1.0"?>\n<graph>\n  <node-list from-quad="0" to-quad="{m - 1}"/>\n'
        f'  <edge-loop from="0" to="{m - 1}"/>\n</graph>\n')
    json.dump(dict(biome=biome, sky=sky, cross=[int(c) for c in cross] if cross else None),
              open(os.path.join(d, "proc_info.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", type=str, default=os.path.join(DATA, "tracks"))
    ap.add_argument("--prefix", type=str, default="pv3")
    ap.add_argument("--preview", type=str, default=None)
    ap.add_argument("--rot_sign", type=float, default=-1.0)
    a = ap.parse_args()
    ROT_SIGN = a.rot_sign
    skies = install_skies()
    infos = []
    for sd in range(a.start, a.start + a.n):
        inf = generate3(sd, a.out, f"{a.prefix}_{sd:05d}", skies)
        infos.append(inf)
        print(f"{inf['name']}: {inf['biome']:7s} {inf['kind']:6s} L={inf['length']:.0f} w={inf['width']:.1f} "
              f"hills={inf['hills']:.1f} tun={inf['tunnels']} ovp={inf['overpasses']} bridge={inf['bridge']} "
              f"water={inf['water']} libs={inf['props']} items={inf['items']} sky={inf['sky']} "
              f"verts={inf['verts']} tris={inf['tris']} road={inf['road']}", flush=True)
    if a.preview:
        preview(infos[:24], a.preview)
