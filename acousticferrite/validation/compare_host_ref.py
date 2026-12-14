"""Compare two host-reference logs written by femd_bank_run ("OUT w i a b c"
lines). Reads only; standard library only.

    python compare_host_ref.py MINE.log REFERENCE.log

Prints whether the OUT lines are textually identical and the maximum
absolute difference. Exit 0 if the same windows are present and every
value is finite; the difference itself is reported, not judged (about 1e-5
host-to-host variation has been observed; see docs/esp32s3/REPRODUCE.md).
"""
import math
import sys


def outs(path):
    rows = {}
    for line in open(path, "rb").read().decode("utf-8", "replace").splitlines():
        f = line.split()
        if len(f) >= 4 and f[0] == "OUT":
            rows[(f[1], f[2])] = [float(x) for x in f[3:]]
    return rows


def main(mine, ref):
    a, b = outs(mine), outs(ref)
    if not a or set(a) != set(b):
        print("windows differ: mine %d, reference %d" % (len(a), len(b)))
        return 1
    finite = all(math.isfinite(v) for r in a.values() for v in r)
    diff = max(abs(x - y) for k in a for x, y in zip(a[k], b[k]))
    same = all(a[k] == b[k] for k in a)
    print("rows %d; values identical: %s; max |mine - reference| = %.3e; all finite: %s"
          % (len(a), same, diff, finite))
    return 0 if finite else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
