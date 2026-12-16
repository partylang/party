"""party.yaml's C classes against PyYAML's over libyaml: the same texts, byte for byte, and the same objects from all that
both can read. (The words of errors are PyYAML's own, not libyaml's, so they are not compared.)

    python tests/yaml/libyaml.py [cases] [seed]         a Python that has PyYAML with libyaml
"""
import collections
import sys

import same

R, M, rnd = same.R, same.M, same.rnd
cases = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
rnd.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)


def failed(x):
    return isinstance(x, str) and "Error: " in x[:40]


def both(f):
    return [same.outcome(f, Y) for Y in (R, M)]


wrote, read, shown = collections.Counter(), collections.Counter(), 0
for _ in range(cases):
    data, options = same.thing(3), {}
    for name, chance, values in (("default_flow_style", .4, (True, None)), ("allow_unicode", .5, (True,)), ("width", .3, (20, 40, 200)), ("indent", .3, (4,)), ("explicit_start", .2, (True,)),
                                 ("sort_keys", .2, (False,))):
        if rnd.random() < chance:
            options[name] = rnd.choice(values)
    a, b = both(lambda Y: Y.dump(data, Dumper=Y.CSafeDumper, **options))
    wrote["the same" if a == b else "different"] += 1
    if a != b and (shown := shown + 1) < 6:
        print(f"{data!r:.300} {options}\n  libyaml {a!r:.300}\n  party   {b!r:.300}")
    text = same.mutated() if rnd.random() < .75 else same.soup()
    a, b = both(lambda Y: same.told(Y.load(text, Y.CSafeLoader)))
    read["the same object" if a == b else "an error in both" if failed(a) and failed(b) else "an error in libyaml only" if failed(a) else "an error in party only" if failed(b)
         else "different objects"] += 1
print("written:", dict(wrote))
print("read:", dict(read))
sys.exit(1 if wrote["different"] or cases - read["the same object"] - read["an error in both"] > cases / 1000 else 0)
