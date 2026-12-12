"""Built-in AI reference per track: length, path nodes, 3-lap race time, reward, progress jumps.
  python survey_tracks.py <track>   (one race per process)
"""
import json, os, sys
from stk_env import STKRaceEnv
tr = sys.argv[1]
env = STKRaceEnv(track=tr, laps=3, ai_driver=True, seed=0)
env.reset(); ret = 0
while True:
    _, r, d, t, info = env.step(0); ret += r
    if d or t: break
e = info["episode"]
print(json.dumps(dict(track=tr, length=round(float(env.track_info.length), 1), nodes=len(env.track_info.path_nodes),
                      ai_time=round(e["race_time"], 1), ret=e["ret"], finished=e["finished"], jumps=e["jumps"])), flush=True)
os._exit(0)
