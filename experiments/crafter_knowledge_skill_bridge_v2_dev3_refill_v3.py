"""Fixed-update, lower-step CPU transfer candidate for development only."""
from pathlib import Path

from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v2 as narrow

first = narrow.first
PROFILE = 'public-wood-far-target-transfer-v3'
OUTPUT = narrow.OUTPUT.with_name('development-v3-cpu-ssd-refill-v3')
# B and C have the same 48-update optimizer. A and the cold SPI phases
# of D also use that shared rate. Only prior-initialized fit uses transfer_lr.
RATES = 0.014, 0.018, 0.006


def install():
    first.CANDIDATE, first.OUTPUT, first.RATES = PROFILE, OUTPUT, RATES
    first.encode = narrow.encode
    first.install()


if __name__ in ('__main__', '__mp_main__'):
    install()
if __name__ == '__main__':
    first.files.commit(OUTPUT.with_name(OUTPUT.name + '-variant.json'),
                       dict(sources=[first.files.entry.pin(Path(p)) for p in (__file__, narrow.__file__)],
                            shared_clock_sha256=first.CLOCK_SHA, rates=list(RATES),
                            changes='shared cold and prior-initialized Adam rates; fixed update allocation',
                            formal_authorized=False))
    first.main()
