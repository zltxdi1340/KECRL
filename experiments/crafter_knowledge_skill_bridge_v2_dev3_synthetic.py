"""Train and independently replay the full synthetic development-v3 matrix."""
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import argparse
import os
import time

from experiments import crafter_knowledge_skill_bridge_v2_dev3_kernel as kernel
from experiments import crafter_knowledge_skill_bridge_v2_dev3_handoff_v1 as handoff
from experiments import crafter_knowledge_skill_bridge_v2_dev3_oscillation_v1 as detour
from experiments import crafter_knowledge_skill_bridge_v2_dev3_rate_v1 as rates
from experiments import crafter_knowledge_skill_bridge_v2_dev3_rate_v2 as rate_midpoint
from experiments import crafter_knowledge_skill_bridge_v2_dev2_development as development
from experiments import crafter_knowledge_skill_bridge_v2_dev2_recovery_v1 as files

p, e = kernel.p, kernel.e
ROOT = p.ROOT / 'logs' / p.SLUG / 'development-v3-cpu-v1'
MANIFEST = {'path': 'configs/crafter_knowledge_skill_bridge_v2_development_manifest_v2.json',
            'sha256': '6e61f3e04dbdf07c32f41e4a7509fe080c6954fb712b9d69ea56af8c3f52478a'}
ASSETS = Path('/home/zl202621/.conda/envs/kecrl/lib/python3.10/site-packages/crafter/assets')
PROFILES = handoff.PROFILES | detour.PROFILES | rates.PROFILES | rate_midpoint.PROFILES


def cpu():
    p.require(all(os.environ.get(k) == v for k, v in dict(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1').items()), 'synthetic CPU boundary')
    return e.public.pre.setup_torch(20261210, 'cpu')


def deny_native(*args, **kwargs):
    raise RuntimeError('native construction denied in synthetic validation')


def factory(ground, row, role, budget, limit):
    return e.public.Virtual(row, role, budget, limit, ground)


def first_frames(rows, ground):
    return {row['scene_id']: p.digest(factory(ground, row, row['role'], e.Budget(), 12).public.rgb.tobytes())
            for row in rows}


def scope(first, profile, *, support=False):
    if profile in rate_midpoint.PROFILES:
        return rate_midpoint.scope(first, profile, support=support)
    if profile in rates.PROFILES:
        return rates.scope(first, profile, support=support)
    if profile in detour.PROFILES:
        return detour.scope(first, profile, support=support)
    return handoff.scope(first, profile, support=support) if profile else kernel.scope(first)


def qualification_worker(pipe, first, profile):
    cpu()
    ground = e.public.Ground(ASSETS)
    make_env = partial(factory, ground)
    with scope(first, profile), kernel.dev2.override(e.public, {'Native': deny_native}):
        while (job := pipe.recv()) is not None:
            slot, data, upstream, roster = job
            result = development.qualification(roster, slot, e.FrozenPolicy(data),
                {name: e.FrozenPolicy(blob) for name, blob in upstream.items()}, make_env, ground)
            pipe.send(result)


def audit_worker(pipe, location, first, profile):
    cpu()
    manifest = p.read_pin(MANIFEST)
    views = p.projections()
    seal = files.read(location / 'units.json')
    units = [p.read_pin(pin) for pin in seal['units']]

    def blob(root, arm, sha):
        payload = (location / 'weights' / str(root) / arm / f'{sha}.pt').read_bytes()
        p.require(p.digest(payload) == sha, 'frozen synthetic checkpoint SHA')
        return payload

    with scope(first, profile), kernel.dev2.override(e.public, {'Native': deny_native}):
        report = kernel.assess(units, manifest, views, blob, e.public.Ground(ASSETS), first)
    report.update(synthetic=True, native_allowed=False, pid=os.getpid(), seal=files.entry.pin(location / 'units.json'),
                  handoff_profile=profile)
    files.commit(location / 'independent-audit.json', report)
    pipe.send(report['gate']['passed'])


def run(location=ROOT, profile=None):
    cpu()
    p.require(profile is None or profile in PROFILES, 'versioned handoff profile')
    p.require(location.parent == ROOT.parent and location.name.startswith('development-v3-cpu-'), 'CPU output scope')
    location.mkdir(parents=True, exist_ok=False)
    manifest = p.read_pin(MANIFEST)
    rows = kernel.audit.validate_manifest(manifest)
    views = p.projections()
    ground = e.public.Ground(ASSETS)
    first = first_frames(rows, ground)
    p.require(len(set(first.values())) == len(rows), 'mutually exclusive synthetic first frames')
    adapt, prior, transfer = PROFILES[profile][:3] if profile else (kernel.ADAPT_LR, kernel.PRIOR_LR, kernel.TRANSFER_LR)
    modules = (kernel,)
    if profile is not None:
        modules += (handoff,)
    rate_sweep = profile in rates.PROFILES or profile in rate_midpoint.PROFILES
    if profile in detour.PROFILES or rate_sweep:
        modules += (detour,)
    if rate_sweep:
        modules += (rates,)
    if profile in rate_midpoint.PROFILES:
        modules += (rate_midpoint,)
    sources = [files.entry.pin(Path(mod.__file__)) for mod in modules]
    uses_local = rate_sweep or profile in detour.PROFILES or (
        profile in handoff.PROFILES and handoff.PROFILES[profile][-2])
    dimensions = handoff.LOCAL_FEATURES if uses_local else kernel.FEATURES
    files.commit(location / 'candidate.json', dict(encoder=dimensions, adapt_lr=adapt,
                 prior_lr=prior, transfer_lr=transfer, manifest=MANIFEST, handoff_profile=profile,
                 terminal_threshold_tuned=False, native_constructs=0, source=sources[0], sources=sources))
    context = get_context('spawn')
    parent, child = context.Pipe()
    q = context.Process(target=qualification_worker, args=(child, first, profile))
    q.start()
    child.close()
    pins = []
    start = time.monotonic()

    def qualify(root, arm, slot, actor, upstream, roster):
        parent.send((slot, actor.data, {k: a.data for k, a in upstream.items()}, roster))
        p.require(parent.poll(90), 'independent synthetic qualification timed out')
        return parent.recv()

    try:
        with scope(first, profile, support=True), kernel.dev2.override(e.public, {'Native': deny_native}):
            for root in p.DEV_ROOTS:
                for arm in p.ARMS:
                    weights = location / 'weights' / str(root) / arm
                    weights.mkdir(parents=True)

                    def save(actor):
                        path = weights / (actor.sha256 + '.pt')
                        if not path.exists():
                            with path.open('xb') as out:
                                out.write(actor.data)

                    unit = development.unit(root, arm, views[root][arm], rows, 'cpu', partial(factory, ground),
                                            ground, qualify, save)
                    path = location / f'{root}-{arm}.json'
                    files.commit(path, unit)
                    pins.append(files.entry.pin(path))
                    print(f'{root}/{arm} Synthetic sealed {len(pins)}/16', flush=True)
        parent.send(None)
        q.join(15)
        p.require(q.exitcode == 0, 'synthetic qualification worker exit')
    finally:
        parent.close()
        if q.is_alive():
            q.terminate()
            q.join()
    files.commit(location / 'units.json', dict(units=pins))
    parent, child = context.Pipe()
    worker = context.Process(target=audit_worker, args=(child, location, first, profile))
    worker.start()
    child.close()
    try:
        p.require(parent.poll(600), 'independent synthetic audit timed out')
        passed = parent.recv()
        worker.join(15)
        p.require(worker.exitcode == 0, 'synthetic audit worker exit')
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join()
    files.commit(location / 'completion.json', dict(passed=passed, seconds=time.monotonic() - start,
                 units=16, episodes=384, audit=files.entry.pin(location / 'independent-audit.json'),
                 native_constructs=0, native_steps=0, native_updates=0))
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--handoff-profile', choices=PROFILES)
    args = parser.parse_args()
    run(args.output, args.handoff_profile)
