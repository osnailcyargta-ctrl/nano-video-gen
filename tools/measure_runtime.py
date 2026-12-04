"""Measures TRUE runtime peak RAM (RSS) by running the full pipeline in a fresh process."""
import json
import resource
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    t0 = time.time()
    m0 = rss_mb()
    print(f"baseline python: {m0:.0f} MB")

    from aivgen.infer import Pipeline
    p = Pipeline()
    m1 = rss_mb()
    print(f"after model load: {m1:.0f} MB")

    out1 = "/tmp/measure_text.mp4"
    r1 = p.generate(prompt="a blue bird flying at sunset", seconds=5, out_path=out1)
    m2 = rss_mb()
    print(f"after text-to-video gen: {m2:.0f} MB  ({r1['gen_seconds']}s)")

    ep1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "samples", "endpoint0_first.png")
    ep2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "samples", "endpoint0_last.png")
    out2 = "/tmp/measure_ep.mp4"
    if os.path.exists(ep1):
        r2 = p.generate(prompt="ball bouncing", seconds=6, img1=ep1, img2=ep2, out_path=out2)
        m3 = rss_mb()
        print(f"after endpoint interpolation gen: {m3:.0f} MB  ({r2['gen_seconds']}s)")

    print(json.dumps({
        "peak_rss_mb": round(rss_mb(), 1),
        "baseline_python_mb": round(m0, 1),
        "after_model_load_mb": round(m1, 1),
        "during_generation_mb": round(max(m2, m3 if 'm3' in dir() else 0), 1),
        "total_wall_s": round(time.time() - t0, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
