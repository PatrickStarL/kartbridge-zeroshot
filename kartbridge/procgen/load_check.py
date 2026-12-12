"""Load each given track in turn in one process and drive 40 steps; prints START and OK so that a crash names its track.

uv run python -m kartbridge.procgen.load_check pv3_00000 pv3_00001
"""
import sys, time, resource
import pystk2
cfg = pystk2.GraphicsConfig.ld()
cfg.screen_width, cfg.screen_height = 336, 168
pystk2.init(cfg)
for name in sys.argv[1:]:
    print("START", name, flush=True)
    t = time.time()
    rc = pystk2.RaceConfig(track=name, num_kart=1)
    rc.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
    race = pystk2.Race(rc)
    race.start()
    for _ in range(40):
        race.step(pystk2.Action(acceleration=1.0))
    race.stop(); race = None
    print("OK", name, f"{time.time()-t:.1f}s rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB", flush=True)
