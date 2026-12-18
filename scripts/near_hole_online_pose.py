"""Single-environment, locked B/C/D evaluation. Only physical starts Isaac Sim."""

import argparse
import json

import joint_reintegration as r
from joint_memory_controlled import Substeps

OUT = r.OUT.parent / "near-hole-online-pose-ablation-v1"
ARMS = "BCD"
PAIRS = ("CB", "DB", "DC")


def folder(g, k, s):
    return OUT / g / k / str(s)


def design(seeds):
    assert len(seeds) == len(set(seeds)) == 4
    order = []
    for i, s in enumerate(seeds):
        for j, g in enumerate(r.GROUPS):
            shift = (i + j) % 3
            order.extend([[g, k, s] for k in ARMS[shift:] + ARMS[:shift]])
    assert len(order) == 36 and len(set(map(tuple, order))) == 36
    return order


def config(seeds, base):
    return dict(
        seeds=seeds,
        order=design(seeds),
        modes={k: r.MODES[k] for k in ARMS},
        offsets=r.GROUPS,
        source=base["source"],
        source_sha256=base["source_sha256"],
        prior=base["prior"],
        B=base["B"],
        dynamic=base["dynamic"],
        aggregation=base["aggregation"],
        scene=r.loop.nl.SCENE,
        control="predicted",
        deterministic=True,
        contrasts=list(PAIRS),
        attempts=36,
        actions_per_attempt=255,
        retries=0,
        success="safe natural inserted at action 255",
        primary="all/legal success, first inserted, terminal GT XY/signed Z/angle, substep net peak and magnitude integral, peak grip and rotation, protections",
        secondary="pre-action CAD ADD, dynamic ADD, tip by stage, terminal P1/P2/P3",
        units="matched offsets per seed then equal seed means. Keep failures, split partial trajectories and common prefix. No population claim.",
    )


def plan():
    base, _ = r.ready()
    assert r.loop.digest(r.loop.SOURCE) == base["source_sha256"]
    seeds, files, excluded = r.loop.unused(1982000, 4)
    m = config(seeds, base)
    OUT.mkdir()
    (OUT / "manifest.json").write_text(json.dumps(dict(**m, lists=files, excluded=excluded), indent=2))
    print("LOCKED", len(files), seeds, m["order"])


def locked():
    base, w = r.ready()
    m = json.loads((OUT / "manifest.json").read_text())
    assert config(m["seeds"], base) == {k: v for k, v in m.items() if k not in ("lists", "excluded")}
    assert r.loop.digest(r.loop.SOURCE) == m["source_sha256"]
    return m, w


def physical():
    m, w = locked()
    with (OUT / "started").open("x") as f:
        f.write("No retries\n")

    def worker(env):
        assert env.execution_probe is None and not env.log_force_only
        assert env.reset_distribution == "original" and env.execution_mode == "bounded-reference"
        probe = Substeps()
        env.execution_probe = probe
        try:
            r.batch(env, m, w, destination=folder, archive_substeps=probe.save)
        finally:
            env.execution_probe = None
        for key in m["order"]:
            dest = folder(*key)
            assert (dest / "record.json").exists() and (dest / "substeps.npz").exists()
        (OUT / "complete").write_text("36 attempts, frozen state checked\n")

    r.run_physical_scene(worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "physical"])
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    else:
        physical()
