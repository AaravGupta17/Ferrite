"""Source manifest of the device-relevant tree, line-ending independent.
Reads only (runs `git` read-only commands); standard library only.

    python make_source_manifest.py REPO_ROOT [MAIN_C_OVERRIDE] > manifest.tsv

For every file under the directories the ESP32-S3 firmware compiles from,
prints: path, sha256 of the content with CRLF -> LF, and its state relative
to git HEAD (same / modified / untracked). MAIN_C_OVERRIDE, if given, is the
acousticferrite/firmware/main/main.c content to record instead of the
working tree's (the validated Stage 2 main.c is kept separately).
Binary files (.femd) are hashed as is.
"""
import hashlib
import os
import subprocess
import sys

DIRS = ["core", "graph", "optim", "ops", "simd", "planner", "quantization",
        "tools/profiler.c", "tools/profiler.h", "runtime", "idf/ferrite",
        "acousticferrite/firmware"]
SKIP_DIRS = {"build", "build_s3", "__pycache__"}
MAIN_C = "acousticferrite/firmware/main/main.c"


def lf(b, path):
    return b if path.endswith(".femd") else b.replace(b"\r\n", b"\n")


def main(root, main_override=None):
    tracked = set(subprocess.run(["git", "-C", root, "ls-files"], capture_output=True,
                                 text=True).stdout.split())
    files = []
    for d in DIRS:
        p = os.path.join(root, d)
        if os.path.isfile(p):
            files.append(d)
            continue
        for base, dirs, names in os.walk(p):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for n in sorted(names):
                files.append(os.path.relpath(os.path.join(base, n), root).replace("\\", "/"))
    print("path\tsha256_lf\tstate_vs_HEAD")
    for f in sorted(set(files)):
        src = main_override if (f == MAIN_C and main_override) else os.path.join(root, f)
        data = lf(open(src, "rb").read(), f)
        if f in tracked:
            head = subprocess.run(["git", "-C", root, "show", "HEAD:" + f],
                                  capture_output=True).stdout
            state = "same" if lf(head, f) == data else "modified"
        else:
            state = "untracked"
        print("%s\t%s\t%s" % (f, hashlib.sha256(data).hexdigest(), state))


if __name__ == "__main__":
    main(*sys.argv[1:3])
