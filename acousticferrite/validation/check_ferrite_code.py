#!/usr/bin/env python3
"""Compare the Ferrite library code in an ESP32-S3 firmware build with the
frozen Stage 2 reference. Standard library only; reads its inputs, never
writes them.

Check your own build (after step 5 of docs/esp32s3/REPRODUCE.md):

    python3 acousticferrite/validation/check_ferrite_code.py check \\
        --elf     BUILD/acoustic_micro.elf \\
        --archive BUILD/esp-idf/ferrite/libferrite.a

    (--manifest defaults to reference/ferrite_code_stage2.json next to this
    script.)

Exit status: 0 PASS, 1 FAIL, 2 INCONCLUSIVE. The last line is always
"OVERALL PASS", "OVERALL FAIL" or "OVERALL INCONCLUSIVE".

Generate a manifest (maintainers; needs two validated builds of the same
source with different layouts, and the reference build's libferrite.a):

    python3 check_ferrite_code.py manifest \\
        --ref-elf STAGE2.elf --pair-elf STAGE1.elf --archive STAGE2_libferrite.a \\
        --repo REPOSITORY_ROOT --out reference/ferrite_code_stage2.json

What is compared
----------------
Inventory. Every FUNC symbol defined in libferrite.a (the reference has 229)
is classified; none is skipped:
  linked in the reference  -> must be linked exactly once and match;
  unlinked in the reference -> must still be unlinked;
  absent from the reference -> NEW_LINKED / NEW_UNLINKED (inventory changed).

Function bodies. Each linked function is cut into elements by the FROZEN
tiling stored in the manifest (derived jointly from Stage 1 and Stage 2; a
candidate's own boundaries are never derived). Under that tiling:
  ordinary instruction  -> bytes must be identical (compared by sha256);
  1-byte fill           -> must be 0x00;
  l32r                  -> the 32-bit literal it loads, resolved (below);
  call0/4/8/12          -> target must be a function start; compared by the
                           sorted set of FUNC names at that address;
  j                     -> offset inside the function, else as call.
Literal resolution: inside this function -> offset; inside a sized symbol ->
name+offset (compiler string objects such as __func__$N also by content);
inside a loaded section -> its NUL-terminated string, else its first 16
bytes; otherwise the number. A reference number matches only the same
number; if it differs and either value lies in an ESP32-S3 address range,
the result is INCONCLUSIVE (it might be an unsymbolised address).

Source-path normalisation (the only normalisation). A literal string is
"path-like" if it is a single path ending in a C/C++/assembler source
extension. A path-like string equal to one of the manifest's listed
repository-relative source paths, or ending with "/" or "\\" followed by
one, is replaced by "<SRC>/" + that relative path and counted. Any other
path-like string makes the function INCONCLUSIVE; non-path strings are
compared exactly. The reference contains one such path (runtime/kernels.c,
from __FILE__ in fe_log_*), loaded by ex_linear and ex_matmul.

Dispatch tables k_fns and k_scalar_ops: compared word by word as function
names (0 = empty slot). Reordering, changed targets, missing and unexpected
entries are FAIL; an entry that resolves to no function start, or to an
overlapping but different alias set, is INCONCLUSIVE.

Preconditions (otherwise INCONCLUSIVE, never FAIL): ELF32 little-endian,
Xtensa, with a symbol table; the toolchain string recorded in the manifest
is in the ELF's and every archive member's .comment; esp_app_desc.idf_ver
matches. The verdict covers the Ferrite library functions and the two
dispatch tables only, not the whole firmware image.
"""
import argparse
import bisect
import getpass
import hashlib
import json
import os
import re
import socket
import struct
import sys

SCHEMA = "ferrite-code-manifest/1"
GENERATOR = "check_ferrite_code.py"
GENERATOR_VERSION = "1.0.1"

EXIT_PASS, EXIT_FAIL, EXIT_INCONCLUSIVE = 0, 1, 2
EM_XTENSA = 94
TABLES = ("k_fns", "k_scalar_ops")
STRING_OBJ_RE = re.compile(r"^(__func__|__FUNCTION__|__PRETTY_FUNCTION__)\$\d+$")
SRC_EXT_RE = re.compile(r"\.(c|h|cc|cpp|cxx|hh|hpp|hxx|S|s|inc)$")
# ESP32-S3 address ranges (external/flash mappings, internal SRAM, ROM,
# RTC and peripherals). Used only to decide FAIL vs INCONCLUSIVE for a
# changed plain-number literal.
ESP32S3_RANGES = (
    (0x3C000000, 0x3E000000), (0x3FC80000, 0x3FD00000), (0x3FF00000, 0x3FF20000),
    (0x40000000, 0x40060000), (0x40370000, 0x403E0000), (0x42000000, 0x44000000),
    (0x50000000, 0x50002000), (0x60000000, 0x60100000),
)


class InputError(Exception):
    """An input is missing, unreadable or in an unrecognised format."""


class Unsupported(Exception):
    """An input is valid but not something this checker can compare."""


# --------------------------------------------------------------------------
# ELF32 little-endian reader

def _cstr(d, off):
    end = d.find(b"\0", off)
    if end < 0:
        raise InputError("unterminated string table entry")
    return d[off:end]


class Elf:
    def __init__(self, data, label):
        self.d, self.label = data, label
        if len(data) < 52 or bytes(data[:4]) != b"\x7fELF":
            raise InputError("%s: not an ELF file" % label)
        if data[4] != 1 or data[5] != 1:
            raise Unsupported("%s: not ELF32 little-endian" % label)
        try:
            self.e_type, self.e_machine = struct.unpack_from("<HH", data, 16)
            shoff, = struct.unpack_from("<I", data, 0x20)
            shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x2E)
            if shnum == 0 or shentsize < 40 or shoff + shnum * shentsize > len(data):
                raise InputError("%s: bad section header table" % label)
            self.secs = []
            for k in range(shnum):
                f = struct.unpack_from("<IIIIIIIIII", data, shoff + k * shentsize)
                self.secs.append(dict(name=f[0], type=f[1], flags=f[2], addr=f[3],
                                      off=f[4], size=f[5], link=f[6]))
            st = self.secs[shstrndx]
            for s in self.secs:
                s["sname"] = _cstr(data, st["off"] + s["name"]).decode("latin-1")
            self.syms = []
            for s in self.secs:
                if s["type"] != 2:                                   # SHT_SYMTAB
                    continue
                strs = self.secs[s["link"]]
                for j in range(s["size"] // 16):
                    nm, value, size, info, other, shndx = struct.unpack_from(
                        "<IIIBBH", data, s["off"] + j * 16)
                    n = _cstr(data, strs["off"] + nm).decode("utf-8", "replace")
                    self.syms.append((n, value, size, info & 15, info >> 4, shndx))
        except (struct.error, IndexError, ValueError) as e:
            raise InputError("%s: malformed ELF (%s)" % (label, e))

    def defined(self, shndx):
        return 0 < shndx < len(self.secs)

    def section(self, name):
        for s in self.secs:
            if s["sname"] == name:
                return s
        return None

    def comment_strings(self):
        s = self.section(".comment")
        if s is None or s["type"] != 1:
            return set()
        blob = bytes(self.d[s["off"]:s["off"] + s["size"]])
        return set(x.decode("utf-8", "replace") for x in blob.split(b"\0") if x)


class Image(Elf):
    """A linked firmware ELF."""

    def __init__(self, data, label):
        Elf.__init__(self, data, label)
        if self.e_machine != EM_XTENSA:
            raise Unsupported("%s: e_machine %d is not Xtensa (%d)"
                              % (label, self.e_machine, EM_XTENSA))
        if not self.syms:
            raise Unsupported("%s: no symbol table (stripped?)" % label)
        self.loaded = [s for s in self.secs if s["flags"] & 2 and s["size"]]
        self.funcs, self.objs = {}, {}
        self.fstarts = {}
        sized = []
        for n, v, z, t, b, sh in self.syms:
            if not n or not self.defined(sh):
                continue
            if t == 2:
                self.funcs.setdefault(n, []).append((v, z))
                self.fstarts.setdefault(v, set()).add(n)
            elif t == 1:
                self.objs.setdefault(n, []).append((v, z))
            if z > 0:
                sized.append((v, v + z, n))
        self.fstarts = {a: tuple(sorted(ns)) for a, ns in self.fstarts.items()}
        self.sized = sorted(sized)
        self.starts = [x[0] for x in self.sized]
        self.maxlen = max((hi - lo for lo, hi, _ in self.sized), default=0)

    def read(self, addr, n):
        for s in self.loaded:
            if s["type"] == 1 and s["addr"] <= addr < s["addr"] + s["size"]:
                o = s["off"] + addr - s["addr"]
                return bytes(self.d[o:o + min(n, s["addr"] + s["size"] - addr)])
        return None

    def in_ranges(self, v):
        if any(lo <= v < hi for lo, hi in ESP32S3_RANGES):
            return True
        return any(s["addr"] <= v < s["addr"] + s["size"] for s in self.loaded)

    def symbolise(self, v, fn):
        """Address-independent description of a 32-bit value."""
        if fn.v <= v < fn.v + fn.z:
            return ("self", v - fn.v)
        i = bisect.bisect_right(self.starts, v) - 1
        best = None
        while i >= 0 and self.sized[i][0] >= v - self.maxlen:
            lo, hi, n = self.sized[i]
            if lo <= v < hi and (best is None or (hi - lo, n) < (best[1] - best[0], best[2])):
                best = (lo, hi, n)
            i -= 1
        if best:
            lo, hi, n = best
            if STRING_OBJ_RE.match(n):
                b = self.read(lo, hi - lo) or b""
                e = b.find(b"\0")
                return ("sym", n, v - lo, (b[:e] if e >= 0 else b).decode("latin-1"))
            return ("sym", n, v - lo)
        b = self.read(v, 256)
        if b:
            e = b.find(b"\0")
            if e >= 0:
                return ("str", b[:e].decode("latin-1"))
            return ("bytes16", b[:16].hex())
        return ("num", v)

    def app_desc_idf_ver(self):
        objs = self.objs.get("esp_app_desc", [])
        if len(objs) != 1:
            return None
        v, z = objs[0]
        b = self.read(v, z)
        if not b or len(b) < 144:
            return None
        return b[112:144].split(b"\0")[0].decode("latin-1")


class Fn:
    def __init__(self, img, v, z):
        self.img, self.v, self.z = img, v, z
        self.s = img.read(v, z)
        if self.s is None or len(self.s) != z:
            raise InputError("function at 0x%x is not in a loaded section" % v)
        self.sec = next(x for x in img.loaded if x["addr"] <= v < x["addr"] + x["size"])


def ilen(b0):
    """ESP32-S3 Xtensa instruction length from the first byte (op0)."""
    op0 = b0 & 0x0F
    return 3 if op0 <= 7 else (2 if op0 <= 13 else 4)


def elem_key(fn, p, n):
    """Internal key of the element at offset p of length n, or None if the
    element is address-carrying but does not resolve under the rules."""
    b, pc = fn.s[p:p + n], fn.v + p
    if n == 3 and (b[0] & 0x0F) == 1:                               # l32r
        imm = b[1] | (b[2] << 8)
        lit = ((pc + 3) & ~3) + ((imm - 0x10000) << 2)
        if not (fn.sec["addr"] <= lit and lit + 4 <= fn.v):
            return None
        w = fn.img.read(lit, 4)
        if w is None or len(w) != 4:
            return None
        val = struct.unpack("<I", w)[0]
        return ("l32r", b[0] >> 4, fn.img.symbolise(val, fn), val)
    if n == 3 and (b[0] & 0x0F) == 5:                               # callN
        w = b[0] | (b[1] << 8) | (b[2] << 16)
        o = w >> 6
        o -= (o & 0x20000) << 1
        names = fn.img.fstarts.get((pc & ~3) + (o << 2) + 4)
        return ("call", (b[0] >> 4) & 3, names) if names else None
    if n == 3 and (b[0] & 0x3F) == 0x06:                            # j
        w = b[0] | (b[1] << 8) | (b[2] << 16)
        o = w >> 6
        o -= (o & 0x20000) << 1
        tgt = pc + 4 + o
        if fn.v <= tgt < fn.v + fn.z:
            return ("j", "self", tgt - fn.v)
        names = fn.img.fstarts.get(tgt)
        return ("j", "fn", names) if names else None
    return ("raw",)


def _eq(fa, fb, p, n):
    """Joint-tiling element equality (the equiv_check_v2 rule): ordinary
    elements by their exact bytes, address-carrying ones by resolved key
    (an l32r's raw literal value, element 3, is not part of the key)."""
    ka, kb = elem_key(fa, p, n), elem_key(fb, p, n)
    if ka is None or kb is None or ka[0] != kb[0]:
        return False
    if ka[0] == "raw":
        return fa.s[p:p + n] == fb.s[p:p + n]
    if ka[0] == "l32r":
        return ka[:3] == kb[:3]
    return ka == kb


# --------------------------------------------------------------------------
# Source-path normalisation

def path_like(text):
    t = text.strip()
    if t != text or not t or len(t) > 4096 or any(c in t for c in "\n\r\t%"):
        return False
    return bool(SRC_EXT_RE.search(t)) and " " not in t.split("/")[-1].split("\\")[-1]


def normalise_path(text, source_paths):
    """Repository-relative path for a path-like string, or None."""
    t = text.replace("\\", "/")
    for rel in source_paths:
        if t == rel or t.endswith("/" + rel):
            return rel
    return None


# --------------------------------------------------------------------------
# Archive (ar) reader

def read_archive(data, label):
    """Return {member: Elf} for a GNU or BSD ar archive."""
    if bytes(data[:8]) != b"!<arch>\n":
        raise InputError("%s: not an ar archive" % label)
    p, longnames, members = 8, b"", {}
    try:
        while p < len(data):
            if p + 60 > len(data):
                raise InputError("%s: truncated member header" % label)
            h = bytes(data[p:p + 60])
            if h[58:60] != b"`\n":
                raise InputError("%s: bad member header" % label)
            name = h[:16].decode("latin-1").rstrip()
            size = int(h[48:58].decode("latin-1").strip())
            body = data[p + 60:p + 60 + size]
            if len(body) != size:
                raise InputError("%s: truncated member" % label)
            if name == "//":
                longnames = bytes(body)
            elif name in ("/", "/SYM64/", "__.SYMDEF", "__.SYMDEF SORTED"):
                pass
            else:
                if name.startswith("#1/"):                           # BSD long name
                    k = int(name[3:])
                    name, body = bytes(body[:k]).rstrip(b"\0").decode("latin-1"), body[k:]
                elif name.startswith("/") and name[1:].isdigit():   # GNU long name
                    o = int(name[1:])
                    name = longnames[o:longnames.index(b"/\n", o)].decode("latin-1")
                name = name.rstrip("/")
                key, k = name, 1
                while key in members:                               # duplicate member names
                    k += 1
                    key = "%s#%d" % (name, k)
                members[key] = Elf(bytes(body), "%s(%s)" % (label, name))
            p += 60 + size + (size & 1)
    except (ValueError, IndexError) as e:
        raise InputError("%s: malformed archive (%s)" % (label, e))
    if not members:
        raise InputError("%s: archive has no members" % label)
    return members


def archive_inventory(members):
    """FUNC and OBJECT names defined in the archive, and its .comment set."""
    funcs, objs, comments = {}, {}, {}
    for m, e in members.items():
        if e.e_machine != EM_XTENSA or e.e_type != 1:
            raise Unsupported("%s: not an Xtensa relocatable object" % e.label)
        comments[m] = e.comment_strings()
        for n, v, z, t, b, sh in e.syms:
            if not n or not (0 < sh < 0xFF00):
                continue
            if t == 2:
                funcs.setdefault(n, []).append(m)
            elif t == 1:
                objs.setdefault(n, []).append(m)
    return funcs, objs, comments


# --------------------------------------------------------------------------
# Manifest helpers

def rle(lengths):
    out, i = [], 0
    while i < len(lengths):
        j = i
        while j < len(lengths) and lengths[j] == lengths[i]:
            j += 1
        out.append("%d" % lengths[i] if j - i == 1 else "%d*%d" % (lengths[i], j - i))
        i = j
    return ",".join(out)


def unrle(text):
    out = []
    for tok in text.split(","):
        if "*" in tok:
            a, b = tok.split("*")
            out += [int(a)] * int(b)
        else:
            out.append(int(tok))
    if any(x not in (1, 2, 3, 4) for x in out):
        raise InputError("manifest: bad tiling element length")
    return out


def raw_digests(fn, tiling, chunk=16):
    """sha256 over the ordinary (non-address) elements, plus 16-element chunk
    digests for locating a difference."""
    h, ch, chunks, n, p = hashlib.sha256(), hashlib.sha256(), [], 0, 0
    for L in tiling:
        if L > 1:
            k = elem_key(fn, p, L) if L == 3 else ("raw",)
            if k is not None and k[0] == "raw":
                rec = struct.pack("<IB", p, L) + fn.s[p:p + L]
                h.update(rec)
                ch.update(rec)
                n += 1
                if n % chunk == 0:
                    chunks.append(ch.hexdigest()[:16])
                    ch = hashlib.sha256()
        p += L
    if n % chunk:
        chunks.append(ch.hexdigest()[:16])
    return h.hexdigest(), chunks


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def self_hash(manifest):
    m = dict(manifest)
    m.pop("manifest_sha256", None)
    return hashlib.sha256(canonical(m).encode()).hexdigest()


def serialise_key(off, k, source_paths, on_path):
    """JSON form of an address-carrying element's key."""
    if k[0] == "l32r":
        sub = k[2]
        if sub[0] == "str" and path_like(sub[1]):
            rel = normalise_path(sub[1], source_paths)
            sub = ("srcpath", rel) if rel else ("badpath", sub[1])
            on_path(sub)
        return [off, "l32r", k[1]] + list(sub)
    if k[0] == "call":
        return [off, "call", k[1], list(k[2])]
    if k[1] == "self":
        return [off, "j", "self", k[2]]
    return [off, "j", "fn", list(k[2])]


def table_entries(img, name):
    """Symbolised words of a dispatch table: None (0), list of FUNC names, or
    ('unresolved', hex)."""
    objs = img.objs.get(name, [])
    if len(objs) != 1:
        return len(objs), None
    v, z = objs[0]
    b = img.read(v, z)
    if b is None or len(b) != z or z % 4:
        return 1, "unreadable"
    out = []
    for (w,) in struct.iter_unpack("<I", b):
        if w == 0:
            out.append(None)
        elif w in img.fstarts:
            out.append(list(img.fstarts[w]))
        else:
            out.append(["?unresolved"])
    return 1, out


# --------------------------------------------------------------------------
# Privacy scan

def privacy_findings(text, extra=()):
    pats = [
        (r"\b[A-Za-z]:[\\/]", "Windows drive path"),
        (r"(?i)[\\/](users|home|root|mnt|tmp|var|private|opt|srv)[\\/]", "absolute home/system path"),
        (r"(?i)documents and settings|appdata|\.espressif|\.cache", "machine-local directory name"),
        (r"(?i)\b[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}\b", "MAC address"),
        (r"(?<![<\w])/[\w.+-]+/[\w.+-]+", "absolute POSIX path"),
    ]
    found = []
    for pat, what in pats:
        m = re.search(pat, text)
        if m:
            found.append("%s: %r" % (what, m.group(0)))
    ids = set(x for x in extra if x)
    for env in ("USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "HOSTNAME"):
        ids.add(os.environ.get(env, ""))
    try:
        ids.add(getpass.getuser())
    except Exception:
        pass
    try:
        ids.add(socket.gethostname())
    except Exception:
        pass
    try:
        ids.add(os.path.basename(os.path.expanduser("~")))
    except Exception:
        pass
    for ident in sorted(i for i in ids if i and len(i) >= 3):
        if re.search(r"(?i)(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(ident), text):
            found.append("machine identifier %r" % ident)
    return found


# --------------------------------------------------------------------------
# manifest command

def _load(path, what):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as e:
        raise InputError("cannot read %s: %s" % (what, e.strerror or e))


def joint_tiling(fa, fb):
    """Tiling valid in both builds with equal keys (the equiv_check_v2 rule)."""
    z = fa.z
    ok, choice = [False] * (z + 1), [None] * (z + 1)
    ok[z] = True
    for p in range(z - 1, -1, -1):
        n = ilen(fa.s[p])
        if p + n <= z and ok[p + n] and (fa.s[p] & 0x0F) == (fb.s[p] & 0x0F):
            if _eq(fa, fb, p, n):
                ok[p], choice[p] = True, n
                continue
        if fa.s[p] == 0 and fb.s[p] == 0 and ok[p + 1]:
            ok[p], choice[p] = True, 1
    if not ok[0]:
        return None
    out, p = [], 0
    while p < z:
        out.append(choice[p])
        p += choice[p]
    return out


def find_source_path(text, repo):
    """Longest suffix of a path-like string that names a file in repo."""
    parts = [x for x in text.replace("\\", "/").split("/") if x]
    for k in range(len(parts)):
        rel = "/".join(parts[k:])
        if os.path.isfile(os.path.join(repo, *parts[k:])):
            return rel
    return None


def cmd_manifest(a):
    ref = Image(_load(a.ref_elf, "--ref-elf"), "reference ELF")
    pair = Image(_load(a.pair_elf, "--pair-elf"), "pair ELF")
    arch = read_archive(_load(a.archive, "--archive"), "archive")
    afuncs, aobjs, acomments = archive_inventory(arch)

    errors = []
    dup = sorted(n for n, ms in afuncs.items() if len(ms) > 1)
    if dup:
        errors.append("FUNC names defined in more than one archive member: %s" % dup)
    toolchains = set()
    for m, cs in acomments.items():
        gcc = sorted(c for c in cs if c.startswith("GCC:"))
        if len(gcc) != 1:
            errors.append("archive member %s: expected one GCC .comment, found %s" % (m, gcc))
        toolchains.update(gcc)
    if len(toolchains) != 1:
        errors.append("archive is not built by a single toolchain: %s" % sorted(toolchains))
    toolchain = sorted(toolchains)[0] if toolchains else ""
    for img in (ref, pair):
        if toolchain not in img.comment_strings():
            errors.append("%s: .comment lacks %r" % (img.label, toolchain))
    idf = ref.app_desc_idf_ver()
    if not idf or pair.app_desc_idf_ver() != idf:
        errors.append("esp_app_desc.idf_ver missing or differs between the builds")

    # Source paths referenced as literals (found while keying functions).
    paths_seen = {}

    def note_path_text(text):
        rel = find_source_path(text, a.repo)
        if rel is None:
            errors.append("path literal not found under --repo: %r" % os.path.basename(text))
        else:
            paths_seen[text] = rel

    functions, absent = [], []
    stats = {"raw": 0, "l32r": 0, "call": 0, "j": 0, "fill": 0, "num_in_ranges": 0}
    for name in sorted(afuncs):
        ra, pa = ref.funcs.get(name, []), pair.funcs.get(name, [])
        if not ra and not pa:
            absent.append(name)
            continue
        if len(ra) != 1 or len(pa) != 1:
            errors.append("%s: linked %d times in reference, %d in pair" % (name, len(ra), len(pa)))
            continue
        fa, fb = Fn(ref, *ra[0]), Fn(pair, *pa[0])
        if fa.z != fb.z or fa.z == 0:
            errors.append("%s: size %d vs %d" % (name, fa.z, fb.z))
            continue
        til = joint_tiling(fa, fb)
        if til is None:
            errors.append("%s: no joint tiling (builds differ)" % name)
            continue
        # First pass: collect path literals so normalisation is defined.
        p = 0
        for L in til:
            if L == 3:
                k = elem_key(fa, p, L)
                if k and k[0] == "l32r" and k[2][0] == "str" and path_like(k[2][1]):
                    note_path_text(k[2][1])
            p += L
        functions.append((name, fa, til))

    source_paths = sorted(set(paths_seen.values()))
    out_funcs = []
    for name, fa, til in functions:
        addr, p = [], 0
        for L in til:
            if L == 1:
                stats["fill"] += 1
            else:
                k = elem_key(fa, p, L) if L == 3 else ("raw",)
                if k[0] == "raw":
                    stats["raw"] += 1
                else:
                    stats[k[0]] += 1
                    if k[0] == "l32r" and k[2][0] == "num" and fa.img.in_ranges(k[2][1]):
                        stats["num_in_ranges"] += 1
                    addr.append(serialise_key(p, k, source_paths, lambda s: None))
            p += L
        raw_sha, chunks = raw_digests(fa, til)
        out_funcs.append({
            "name": name, "size": fa.z, "tiling": rle(til),
            "raw_sha256": raw_sha, "raw_chunks16": chunks,
            "ref_bytes_sha256": hashlib.sha256(fa.s).hexdigest(),
            "addr": addr,
        })
    tables = {}
    for name in TABLES:
        cnt, ent = table_entries(ref, name)
        cnt2, ent2 = table_entries(pair, name)
        if cnt != 1 or not isinstance(ent, list) or ent != ent2 or \
                any(e == ["?unresolved"] for e in ent):
            errors.append("dispatch table %s: not uniquely resolvable or differs in pair" % name)
            continue
        tables[name] = ent
    objects = {}
    for n in sorted(aobjs):
        if n in TABLES:
            objects[n] = "dispatch_table"
        elif STRING_OBJ_RE.match(n):
            objects[n] = "string_constant_compared_by_content_where_referenced"
        elif not ref.objs.get(n) and not pair.objs.get(n):
            objects[n] = "unlinked"
        else:
            errors.append("archive OBJECT %s is linked but has no comparison rule" % n)
    if not out_funcs:
        errors.append("no linked functions: refusing to write an empty manifest")
    if errors:
        for e in errors:
            print("ERROR", e, file=sys.stderr)
        return EXIT_INCONCLUSIVE

    manifest = {
        "schema": SCHEMA,
        "generator": {"name": GENERATOR, "version": GENERATOR_VERSION},
        "reference": {
            "label": a.ref_label, "pair_label": a.pair_label,
            "ref_elf_sha256": hashlib.sha256(ref.d).hexdigest(),
            "pair_elf_sha256": hashlib.sha256(pair.d).hexdigest(),
            "archive_sha256": hashlib.sha256(_load(a.archive, "--archive")).hexdigest(),
            "tiling": "derived jointly from the reference and pair builds (equiv_check_v2 rule) and frozen",
        },
        "preconditions": {
            "elf_class": "ELF32", "byte_order": "little", "e_machine": EM_XTENSA,
            "toolchain_comment": toolchain, "idf_ver": idf,
        },
        "inventory": {
            "archive_functions": sorted(afuncs),
            "linked": [f["name"] for f in out_funcs],
            "unlinked": absent,
            "archive_objects": objects,
        },
        "normalisation": {
            "source_paths": source_paths,
            "rule": "a path-like literal string equal to a listed path, or ending with '/' or '\\\\' "
                    "plus a listed path, compares as '<SRC>/<path>'; other path-like strings are "
                    "INCONCLUSIVE; non-path strings compare exactly",
        },
        "statistics": stats,
        "functions": out_funcs,
        "tables": tables,
    }
    manifest["manifest_sha256"] = self_hash(manifest)
    text = json.dumps(manifest, sort_keys=True, indent=1, ensure_ascii=True) + "\n"
    findings = privacy_findings(text, list(a.forbid or []) + [a.repo, os.path.abspath(a.repo)])
    if findings:
        for f in findings:
            print("PRIVACY", f, file=sys.stderr)
        print("ERROR manifest not written: privacy scan failed", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    try:
        with open(a.out, "x", newline="\n") as f:
            f.write(text)
    except FileExistsError:
        print("ERROR %s exists; not overwritten" % a.out, file=sys.stderr)
        return EXIT_INCONCLUSIVE
    print("wrote %s: %d linked, %d unlinked, %d tables, source paths %s, sha256 %s"
          % (a.out, len(out_funcs), len(absent), len(tables), source_paths,
             manifest["manifest_sha256"]))
    return EXIT_PASS


# --------------------------------------------------------------------------
# check command

REQUIRED = ("schema", "generator", "preconditions", "inventory", "normalisation",
            "functions", "tables", "manifest_sha256")


def load_manifest(path):
    data = _load(path, "--manifest")
    try:
        m = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise InputError("manifest: not valid JSON (%s)" % e)
    if not isinstance(m, dict) or any(k not in m for k in REQUIRED):
        raise InputError("manifest: missing required fields")
    if m["schema"] != SCHEMA:
        raise InputError("manifest: unsupported schema %r" % m["schema"])
    if m["manifest_sha256"] != self_hash(m):
        raise InputError("manifest: self-hash mismatch (edited or corrupted)")
    inv = m["inventory"]
    linked = [f["name"] for f in m["functions"]]
    if sorted(linked) != sorted(inv["linked"]) or \
            sorted(inv["linked"] + inv["unlinked"]) != sorted(inv["archive_functions"]):
        raise InputError("manifest: inventory is inconsistent")
    if not linked or not m["tables"]:
        raise InputError("manifest: empty comparison (no functions or tables)")
    for f in m["functions"]:
        if sum(unrle(f["tiling"])) != f["size"]:
            raise InputError("manifest: tiling of %s does not cover its size" % f["name"])
    return m


def compare_function(img, fref, v, z, source_paths):
    """Compare one linked candidate function with its manifest record.
    Returns (verdict, detail, normalisations)."""
    if z != fref["size"]:
        return "DIFF", "size %d, reference %d" % (z, fref["size"]), 0
    fn = Fn(img, v, z)
    til = unrle(fref["tiling"])
    expected = {e[0]: e for e in fref["addr"]}
    diffs, inconcl, norm, p = [], [], 0, 0
    for L in til:
        if L == 1:
            if fn.s[p] != 0:
                diffs.append("+%d: fill byte is 0x%02x, not 0x00" % (p, fn.s[p]))
        elif ilen(fn.s[p]) != L:
            diffs.append("+%d: instruction length %d, reference %d" % (p, ilen(fn.s[p]), L))
        else:
            k = elem_key(fn, p, L) if L == 3 else ("raw",)
            ref = expected.get(p)
            if ref is None:
                if k is None or k[0] != "raw":
                    diffs.append("+%d: address-carrying instruction where the reference has "
                                 "an ordinary one" % p)
            elif k is None:
                diffs.append("+%d: %s target does not resolve to a function start or literal"
                             % (p, ref[1]))
            elif k[0] != ref[1]:
                diffs.append("+%d: %s, reference %s" % (p, k[0], ref[1]))
            else:
                res = _match_addr(img, k, ref, source_paths)
                if res == "ok-norm":
                    norm += 1
                elif res != "ok":
                    (inconcl if res.startswith("?") else diffs).append(
                        "+%d: %s" % (p, res.lstrip("?")))
        p += L
    raw_sha, chunks = raw_digests(fn, til)
    if raw_sha != fref["raw_sha256"]:
        where = next((i for i, (a, b) in enumerate(zip(chunks, fref["raw_chunks16"])) if a != b),
                     min(len(chunks), len(fref["raw_chunks16"])))
        diffs.append("ordinary instruction bytes differ (first differing group of 16 "
                     "ordinary instructions: #%d)" % where)
    if diffs:
        return "DIFF", "; ".join(diffs[:3]) + (" (+%d more)" % (len(diffs) - 3)
                                                if len(diffs) > 3 else ""), norm
    if inconcl:
        return "INCONCLUSIVE", "; ".join(inconcl[:3]), norm
    if hashlib.sha256(fn.s).hexdigest() == fref["ref_bytes_sha256"]:
        return "SAME_RAW", "", norm
    if norm:
        return "SAME_AFTER_PATH_NORMALISATION", "%d path literal(s) normalised" % norm, norm
    return "SAME_SYMBOLIC", "", norm


def _names_match(got, want):
    if list(got) == list(want):
        return "ok"
    if set(got) & set(want):
        return "?ambiguous alias set %s, reference %s" % (list(got), list(want))
    return "target %s, reference %s" % (list(got), list(want))


def _match_addr(img, k, ref, source_paths):
    if k[0] == "call":
        if k[1] != ref[2]:
            return "call%d, reference call%d" % (4 * k[1], 4 * ref[2])
        return _names_match(k[2], ref[3])
    if k[0] == "j":
        if ref[2] == "self":
            if k[1] == "self" and k[2] == ref[3]:
                return "ok"
            return "jump target changed"
        if k[1] != "fn":
            return "jump target changed"
        return _names_match(k[2], ref[3])
    # l32r
    if k[1] != ref[2]:
        return "l32r register a%d, reference a%d" % (k[1], ref[2])
    sub, cls = k[2], ref[3]
    if cls == "num":
        if k[3] == ref[4]:
            return "ok"
        if img.in_ranges(k[3]) or img.in_ranges(ref[4]):
            return "?literal 0x%08x, reference 0x%08x: one lies in an address range " \
                   "(possible unsymbolised address)" % (k[3], ref[4])
        return "literal 0x%08x, reference 0x%08x" % (k[3], ref[4])
    if cls == "srcpath":
        if sub[0] == "str" and path_like(sub[1]):
            rel = normalise_path(sub[1], source_paths)
            if rel == ref[4]:
                return "ok-norm"
            if rel is None:
                return "?unrecognised source path literal (file %r)" % \
                       os.path.basename(sub[1].replace("\\", "/"))
            return "source path %s, reference %s" % (rel, ref[4])
        return "literal is not the reference source path"
    if sub[0] == "str" and path_like(sub[1]) and normalise_path(sub[1], source_paths) is None:
        return "?unrecognised source path literal (file %r)" % \
               os.path.basename(sub[1].replace("\\", "/"))
    if [cls] + list(ref[4:]) == list(sub):
        return "ok"
    return "literal %s, reference %s" % (_show(sub), _show([cls] + list(ref[4:])))


def _show(sub):
    s = json.dumps(list(sub), ensure_ascii=True)
    return s if len(s) <= 80 else s[:77] + "..."


def compare_table(img, name, want):
    cnt, got = table_entries(img, name)
    if cnt == 0:
        return "FAIL", "table missing"
    if cnt > 1:
        return "INCONCLUSIVE", "%d objects named %s" % (cnt, name)
    if not isinstance(got, list):
        return "INCONCLUSIVE", "table unreadable"
    fails, inc = [], []
    for i in range(max(len(got), len(want))):
        g = got[i] if i < len(got) else "<absent>"
        w = want[i] if i < len(want) else "<absent>"
        if g == w:
            continue
        if g == "<absent>":
            fails.append("[%d] missing entry (reference %s)" % (i, w))
        elif w == "<absent>":
            fails.append("[%d] unexpected entry %s" % (i, g))
        elif g == ["?unresolved"]:
            inc.append("[%d] does not resolve to a function start" % i)
        elif w is None:
            fails.append("[%d] unexpected entry %s (reference empty)" % (i, g))
        elif g is None:
            fails.append("[%d] missing entry (reference %s)" % (i, w))
        elif set(g) & set(w):
            inc.append("[%d] ambiguous alias set %s, reference %s" % (i, g, w))
        else:
            fails.append("[%d] %s, reference %s" % (i, g, w))
    if fails:
        key = lambda x: json.dumps(x)
        if len(got) == len(want) and sorted(map(key, got)) == sorted(map(key, want)):
            fails.insert(0, "entries reordered")
        return "FAIL", "; ".join(fails[:4]) + (" (+%d more)" % (len(fails) - 4)
                                               if len(fails) > 4 else "")
    if inc:
        return "INCONCLUSIVE", "; ".join(inc[:4])
    return "SAME", "%d entries" % len(want)


def cmd_check(a):
    out = []
    say = out.append
    counts = {}
    status = {"fail": 0, "inconclusive": 0}

    def item(kind, verdict, name, detail=""):
        counts[verdict] = counts.get(verdict, 0) + 1
        bad = verdict in ("DIFF", "MISSING", "UNEXPECTED_LINKED", "NEW_LINKED",
                          "NEW_UNLINKED", "REMOVED_FROM_LIBRARY", "FAIL")
        if bad:
            status["fail"] += 1
        elif verdict == "INCONCLUSIVE":
            status["inconclusive"] += 1
        say("%-6s %-30s %s%s" % (kind, verdict, name, ("  " + detail) if detail else ""))

    def finish(overall, why=""):
        for line in out:
            print(line)
        if why:
            print("NOTE  ", why)
        print("OVERALL", overall)
        return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL}.get(overall, EXIT_INCONCLUSIVE)

    try:
        m = load_manifest(a.manifest)
    except InputError as e:
        return finish("INCONCLUSIVE", str(e))
    say("MANIFEST %s %s (generator %s), reference %s, sha256 %s" % (
        m["schema"], os.path.basename(a.manifest), m["generator"].get("version"),
        m.get("reference", {}).get("label", "?"), m["manifest_sha256"][:16]))
    if not a.elf:
        return finish("INCONCLUSIVE", "no --elf given")
    try:
        img = Image(_load(a.elf, "--elf"), "ELF")
    except (InputError, Unsupported) as e:
        return finish("INCONCLUSIVE", str(e))

    pre = m["preconditions"]
    pre_ok = True
    tc = img.comment_strings()
    if pre["toolchain_comment"] in tc:
        say("PRECOND ok      toolchain %s" % pre["toolchain_comment"])
    else:
        pre_ok = False
        say("PRECOND FAILED  toolchain: reference %r not in ELF .comment %s"
            % (pre["toolchain_comment"], sorted(tc)))
    idf = img.app_desc_idf_ver()
    if idf == pre["idf_ver"]:
        say("PRECOND ok      esp_app_desc.idf_ver %s" % idf)
    else:
        pre_ok = False
        say("PRECOND FAILED  esp_app_desc.idf_ver %r, reference %r" % (idf, pre["idf_ver"]))

    inv = m["inventory"]
    afuncs = None
    if not a.archive:
        pre_ok = False
        say("PRECOND FAILED  no --archive given: inventory incomplete")
    else:
        try:
            afuncs, aobjs, acomments = archive_inventory(
                read_archive(_load(a.archive, "--archive"), "archive"))
            badtc = sorted(mm for mm, cs in acomments.items() if pre["toolchain_comment"] not in cs)
            if badtc:
                pre_ok = False
                say("PRECOND FAILED  archive members not built with the reference toolchain: %s"
                    % badtc[:5])
            else:
                say("PRECOND ok      archive: %d members, %d FUNC names"
                    % (len(acomments), len(afuncs)))
        except (InputError, Unsupported) as e:
            pre_ok = False
            say("PRECOND FAILED  %s" % e)

    source_paths = m["normalisation"]["source_paths"]
    fref = {f["name"]: f for f in m["functions"]}
    linked, unlinked = set(inv["linked"]), set(inv["unlinked"])
    names = set(inv["archive_functions"]) | set(afuncs or ())
    compared = norm_total = 0
    for name in sorted(names):
        in_elf = img.funcs.get(name, [])
        in_arch = afuncs is None or name in afuncs
        if name in linked:
            if len(in_elf) == 0:
                item("FUNC", "MISSING", name, "linked in the reference, not in this ELF"
                     + ("" if in_arch else "; also removed from libferrite.a"))
            elif len(in_elf) > 1:
                item("FUNC", "INCONCLUSIVE", name, "%d FUNC symbols with this name" % len(in_elf))
            elif not in_arch:
                item("FUNC", "INCONCLUSIVE", name, "linked, but not defined in the given "
                     "libferrite.a (archive from another build?)")
            else:
                try:
                    verdict, detail, nn = compare_function(img, fref[name], *in_elf[0], source_paths)
                except InputError as e:
                    verdict, detail, nn = "INCONCLUSIVE", str(e), 0
                compared += 1
                norm_total += nn
                item("FUNC", verdict, name, ("size=%d " % fref[name]["size"]) + detail)
        elif name in unlinked:
            if in_elf:
                item("FUNC", "UNEXPECTED_LINKED", name, "unlinked in the reference, linked here")
            elif not in_arch:
                item("FUNC", "REMOVED_FROM_LIBRARY", name, "in the reference libferrite.a, not in this one")
            else:
                item("FUNC", "UNLINKED_AS_EXPECTED", name)
        else:
            if in_elf:
                item("FUNC", "NEW_LINKED", name, "not in the reference inventory; linked here")
            else:
                item("FUNC", "NEW_UNLINKED", name, "not in the reference inventory")
    for name in sorted(m["tables"]):
        verdict, detail = compare_table(img, name, m["tables"][name])
        item("TABLE", verdict, name, detail)
    for name, cls in sorted(inv.get("archive_objects", {}).items()):
        if cls == "unlinked" and img.objs.get(name):
            item("OBJECT", "UNEXPECTED_LINKED", name, "unlinked in the reference, linked here")
        elif cls != "dispatch_table":
            say("OBJECT %-30s %s  (%s)" % ("NOTED", name, cls))
    if afuncs is not None:
        for name in sorted(set(aobjs) - set(inv.get("archive_objects", {}))):
            item("OBJECT", "NEW_UNLINKED" if not img.objs.get(name) else "NEW_LINKED", name,
                 "archive OBJECT not in the reference inventory")

    say("SUMMARY inventory=%d compared_functions=%d/%d tables=%d path_normalisations=%d %s" % (
        len(names), compared, len(linked), len(m["tables"]), norm_total,
        " ".join("%s=%d" % kv for kv in sorted(counts.items()))))
    if not pre_ok:
        return finish("INCONCLUSIVE", "preconditions not met: differences above are not "
                      "conclusive for this build")
    if status["fail"]:
        return finish("FAIL")
    if status["inconclusive"]:
        return finish("INCONCLUSIVE", "some items could not be decided")
    if compared != len(linked) or compared == 0 or \
            counts.get("SAME", 0) != len(m["tables"]):
        return finish("INCONCLUSIVE", "comparison incomplete")
    return finish("PASS")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare the Ferrite library code in an ESP32-S3 firmware build "
                    "with the frozen Stage 2 reference.")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("check", help="check a firmware build against a manifest")
    c.add_argument("--elf", help="your build's acoustic_micro.elf")
    c.add_argument("--archive", help="your build's esp-idf/ferrite/libferrite.a")
    c.add_argument("--manifest", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "reference", "ferrite_code_stage2.json"),
        help="reference manifest (default: reference/ferrite_code_stage2.json)")
    g = sub.add_parser("manifest", help="generate a manifest from two validated builds")
    g.add_argument("--ref-elf", required=True, help="reference build ELF (Stage 2)")
    g.add_argument("--pair-elf", required=True,
                   help="second validated build of the same Ferrite source (Stage 1)")
    g.add_argument("--archive", required=True, help="reference build's libferrite.a")
    g.add_argument("--repo", required=True, help="repository root (resolves source-path literals)")
    g.add_argument("--out", required=True, help="output file (must not exist)")
    g.add_argument("--ref-label", default="reference")
    g.add_argument("--pair-label", default="pair")
    g.add_argument("--forbid", action="append",
                   help="extra identifier that must not appear in the manifest (repeatable)")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return cmd_check(a)
    if a.cmd == "manifest":
        try:
            return cmd_manifest(a)
        except (InputError, Unsupported) as e:
            print("ERROR", e, file=sys.stderr)
            return EXIT_INCONCLUSIVE
    ap.print_help()
    return EXIT_INCONCLUSIVE


if __name__ == "__main__":
    sys.exit(main())
