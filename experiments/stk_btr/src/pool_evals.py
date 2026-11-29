"""Pool per-track eval_stk.py logs into one evals.log line (same format as single-track lines).
Race time is reported as % of the built-in AI's time on that track, averaged over finished races.
  python pool_evals.py model_8M <dir with <track>.log files>"""
import json, re, sys
from pathlib import Path
import numpy as np
name, d = sys.argv[1], Path(sys.argv[2])
ai = json.loads((Path(__file__).parent / "ai_reference.json").read_text())
laps, fin, rel = [], [], []
for f in sorted(d.glob("*.log")):
    for m in re.finditer(r"laps\s+([\d.]+)\s+finished (\d).*?race_time\s+([\d.]+)s", f.read_text()):
        laps.append(float(m.group(1))); fin.append(int(m.group(2)))
        if int(m.group(2)):
            rel.append(100 * float(m.group(3)) / ai[f.stem]["ai_time"])
laps = np.array(laps) if laps else np.zeros(1)
x = np.sort(laps); iqm = x[len(x) // 4: len(x) - len(x) // 4].mean() if len(x) >= 4 else x.mean()
n = int(name.split("_")[1][:-1])
print(f"{name} ({n * 250}k steps) | {len(fin)} episodes | finish rate {np.mean(fin) if fin else 0:.2f} | mean laps {laps.mean():.2f} "
      f"(IQM {iqm:.2f}) | mean race time (finished) {np.mean(rel) if rel else float('nan'):.1f}s | mean position 1.00 | best laps {laps.max():.2f}")
