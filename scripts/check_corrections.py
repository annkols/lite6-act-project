"""Physics-only checks of expert pre-grasp corrections; does not record a dataset."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import random
import time
import numpy as np
from demo import Demonstrator
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--start-seed",type=int,default=200)
    args=p.parse_args()
    if args.episodes<1:p.error("episodes must be positive")
    output=ROOT/"outputs/checks"/f"corrections-{time.time_ns()}";output.mkdir(parents=True)
    rows=[]
    for seed in range(args.start_seed,args.start_seed+args.episodes):
        rng=random.Random(seed+7919)
        angle=rng.uniform(-math.pi,math.pi);radius=rng.uniform(.003,.008)
        offset=[radius*math.cos(angle),radius*math.sin(angle)]
        samples=[]
        expert=Demonstrator(seed,approach_offset=offset)
        def measure(e):
            tip=e.data.site_xpos[e.site].copy();cube=e.data.body("cube_red").xpos.copy()
            samples.append({"time_s":float(e.data.time),"tip":tip.tolist(),"cube":cube.tolist(),
                            "xy_error_mm":float(np.linalg.norm(tip[:2]-cube[:2])*1000),
                            "motor_command":float(e.data.ctrl[e.gripper])})
        expert.tick_callback=measure
        error=""
        with contextlib.redirect_stdout(io.StringIO()) as log:
            try:success=expert.run()
            except RuntimeError as err:success=False;error=str(err)
        (output/f"seed-{seed}.log").write_text(log.getvalue(),encoding="utf-8")
        closing=next((x for x in samples if x["motor_command"]>0),None)
        row={"seed":seed,"offset_mm":[x*1000 for x in offset],"offset_length_mm":radius*1000,
             "success":bool(success),"error":error,"first_closing":closing,
             "maximum_cube_height_m":max(x["cube"][2] for x in samples)}
        (output/f"seed-{seed}.json").write_text(json.dumps({**row,"trace":samples},indent=2))
        rows.append(row)
        (output/"summary.json").write_text(json.dumps({"scope":"Expert pre-contact correction only; not learned-policy evaluation or failed-grasp recovery","planned":args.episodes,"successes":sum(r["success"] for r in rows),"trials":rows},indent=2))
        print(f"seed={seed} offset={radius*1000:.2f}mm success={success} closing_error={closing['xy_error_mm'] if closing else None}",flush=True)
    print(f"Successes: {sum(r['success'] for r in rows)}/{len(rows)}; report: {output/'summary.json'}",flush=True)
    if not all(r["success"] for r in rows):raise SystemExit(1)


if __name__=="__main__":main()
