#!/usr/bin/env python3
"""Tests for check_ferrite_code.py. Standard library only; no firmware needed.

    python3 acousticferrite/validation/test_check_ferrite_code.py

The tests build small synthetic ELF32 Xtensa "firmware" images and ar
archives in a temporary directory: a few functions with ordinary
instructions, l32r literals (numbers, strings, a source path, a compiler
string object, symbol addresses), call8 and j instructions, a fill byte,
and the two dispatch tables. Three layouts of the same program play the
reference (Stage 2), the pair (Stage 1) and a reproducer's build.

Optional sweep over the real reference functions (private ELF; skipped
unless set):

    FERRITE_SWEEP_ELF=path/to/acoustic_micro.elf  [FERRITE_SWEEP_MANIFEST=...]
    [FERRITE_SWEEP_ALL_BITS=1]   # all 8 bits of every byte, not one seeded bit
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_ferrite_code as cfc  # noqa: E402

TOOLCHAIN = "GCC: (crosstool-NG esp-14.2.0_20260121) 14.2.0"
TEXT_BASE, RO_BASE = 0x42000000, 0x3C000000
REF_PATH = "C:/build/agent/proj/runtime/kernels.c"   # normalised away in the manifest

RAW3 = ("raw", b"\x22\x02\x00")       # op0 2: 3-byte ordinary instruction
RAW3B = ("raw", b"\x32\x12\x04")
RAW2 = ("raw", b"\x0c\x02")           # op0 12: 2-byte (movi.n)
RET = ("raw", b"\x1d\xf0")            # retw.n

BASE_SPEC = {
    "funcs": {
        "fe_alpha": {"bind": 1, "ops": [
            RAW3, ("l32r", 2, ("num", 0x12345678)), ("call", "fe_beta"), RAW2,
            ("l32r", 3, ("addr", "k_fns")), ("j", "self", 3), RET]},
        "fe_beta": {"bind": 1, "ops": [
            RAW3, ("l32r", 11, ("str", REF_PATH)), ("l32r", 13, ("str", "hello %d")),
            ("call", "memcpy"), ("l32r", 4, ("num", 0x400011F4)), RET, ("fill",)]},
        "fe_gamma": {"bind": 1, "ops": [
            ("l32r", 8, ("strobj", "__func__$0")), ("call", "helper_static"), RAW3B,
            ("j", "fn", "fe_alpha")]},
        "helper_static": {"bind": 0, "ops": [RAW3, RAW3B, RET]},
        "memcpy": {"bind": 1, "ops": [RAW2, RET], "external": True},
    },
    "tables": {"k_fns": [None, "fe_alpha", "fe_beta", "fe_gamma"],
               "k_scalar_ops": [None, "helper_static"]},
    "strobjs": {"__func__$0": "fe_gamma"},
    "toolchain": [TOOLCHAIN, "GCC: (crosstool-NG esp-2021r1) 8.4.0"],
    "idf": "v5.4.4",
    "aliases": [],          # (alias, existing function)
    "dups": [],             # (name, existing function whose address it takes)
    "extra_objs": [],       # OBJECT names to link in addition
    "table_override": {},   # name -> list of raw 32-bit words
    "machine": 94,
    "ident": (1, 1),
}

BASE_ARCHIVE = {
    "alpha.c.obj": {"funcs": ["fe_alpha", "fe_beta"], "objs": []},
    "a_member_with_a_long_name.c.obj": {
        "funcs": ["fe_gamma", "fe_delta", "helper_static"],
        "objs": ["k_fns", "k_scalar_ops", "__func__$0", "s_ws"]},
    "toolchain": TOOLCHAIN,
}


# ---------------------------------------------------------------- writers

def elf_bytes(sections, symbols, e_type=2, machine=94, ident=(1, 1)):
    strtab, recs = b"\0", [struct.pack("<IIIBBH", 0, 0, 0, 0, 0, 0)]
    for n, v, z, typ, bind, shndx in symbols:
        recs.append(struct.pack("<IIIBBH", len(strtab), v, z, (bind << 4) | typ, 0, shndx))
        strtab += n.encode() + b"\0"
    n = len(sections)
    secs = [dict(s) for s in sections] + [
        dict(name=".symtab", type=2, flags=0, addr=0, data=b"".join(recs), link=n + 2,
             entsize=16, info=1),
        dict(name=".strtab", type=3, flags=0, addr=0, data=strtab),
        dict(name=".shstrtab", type=3, flags=0, addr=0, data=b"")]
    shstr = b"\0"
    for s in secs:
        s["_n"] = len(shstr)
        shstr += s["name"].encode() + b"\0"
    secs[-1]["data"] = shstr
    body, offs = bytearray(52), []
    for s in secs:
        while len(body) % 4:
            body.append(0)
        offs.append(len(body))
        body += s["data"]
    while len(body) % 4:
        body.append(0)
    shoff = len(body)
    body += b"\0" * 40
    for s, o in zip(secs, offs):
        body += struct.pack("<IIIIIIIIII", s["_n"], s["type"], s["flags"], s["addr"], o,
                            len(s["data"]), s.get("link", 0), s.get("info", 0), 4,
                            s.get("entsize", 0))
    hdr = b"\x7fELF" + bytes([ident[0], ident[1], 1, 0]) + b"\0" * 8
    hdr += struct.pack("<HHIIIIIHHHHHH", e_type, machine, 1, 0, 0, shoff, 0, 52, 0, 0, 40,
                       len(secs) + 1, len(secs))
    body[:52] = hdr
    return bytes(body)


def comment(strings):
    return b"".join(s.encode() + b"\0" for s in strings)


def op_size(op):
    return {"raw": len(op[1]) if op[0] == "raw" else 0, "fill": 1}.get(op[0], 3)


def assemble(spec, layout=0):
    """Link the synthetic program; layout changes padding and order only."""
    pad_t, pad_r = (0, 12, 40)[layout], (0, 20, 68)[layout]
    order = list(spec["funcs"])
    if layout == 1:
        order = order[::-1]
    elif layout == 2:
        order = order[::2] + order[1::2]      # changes every adjacency
    addr = {}
    # rodata: tables, app descriptor, strings, string objects
    ro = bytearray(b"\x55" * pad_r)
    objsyms = []

    def place(name, size, sized=True):
        while len(ro) % 4:
            ro.append(0x55)
        addr[name] = RO_BASE + len(ro)
        ro.extend(b"\0" * size)
        if sized:
            objsyms.append((name, addr[name], size))
    for t, ents in spec["tables"].items():
        words = spec["table_override"].get(t)
        place(t, 4 * len(words if words is not None else ents))
    place("esp_app_desc", 256)
    o = addr["esp_app_desc"] - RO_BASE
    ro[o + 16:o + 16 + 9] = b"synthetic"
    ro[o + 48:o + 48 + 5] = b"proj\0"
    ro[o + 112:o + 112 + len(spec["idf"])] = spec["idf"].encode()
    strings = []
    for f in spec["funcs"].values():
        for op in f["ops"]:
            if op[0] == "l32r" and op[2][0] == "str" and op[2][1] not in strings:
                strings.append(op[2][1])
    if layout == 1:
        strings = strings[::-1]
    stra = {}
    for s in strings:
        stra[s] = RO_BASE + len(ro)
        ro.extend(s.encode("latin-1") + b"\0")
    for name, text in spec["strobjs"].items():
        data = text.encode() + b"\0"
        place(name, len(data))
        o = addr[name] - RO_BASE
        ro[o:o + len(data)] = data
    for name in spec["extra_objs"]:
        place(name, 8)
    # text: per function, literal pool then code
    text = bytearray(b"\0" * pad_t)
    lay = {}
    for name in order:
        f = spec["funcs"][name]
        while len(text) % 4:
            text.append(0)
        lits = [op[2] for op in f["ops"] if op[0] == "l32r"]
        pool = TEXT_BASE + len(text)
        text.extend(b"\0" * (4 * len(lits)))
        while len(text) % 4:
            text.append(0)
        addr[name] = TEXT_BASE + len(text)
        size = sum(op_size(op) for op in f["ops"])
        lay[name] = (pool, size)
        text.extend(b"\0" * size)
    for name in order:
        f, (pool, size) = spec["funcs"][name], lay[name]
        pc, li = addr[name], 0
        for op in f["ops"]:
            o = pc - TEXT_BASE
            if op[0] == "raw":
                text[o:o + len(op[1])] = op[1]
            elif op[0] == "fill":
                text[o] = 0
            elif op[0] == "l32r":
                kind, val = op[2]
                v = {"num": lambda: val, "addr": lambda: addr[val],
                     "str": lambda: stra[val], "strobj": lambda: addr[val]}[kind]()
                lit = pool + 4 * li
                li += 1
                text[lit - TEXT_BASE:lit - TEXT_BASE + 4] = struct.pack("<I", v)
                imm = ((lit - ((pc + 3) & ~3)) >> 2) + 0x10000
                assert 0 <= imm <= 0xFFFF
                text[o:o + 3] = bytes([(op[1] << 4) | 1, imm & 0xFF, imm >> 8])
            elif op[0] == "call":
                off = (addr[op[1]] - (pc & ~3) - 4) >> 2
                w = 5 | (2 << 4) | ((off & 0x3FFFF) << 6)
                text[o:o + 3] = w.to_bytes(3, "little")
            elif op[0] == "j":
                tgt = addr[name] + op[2] if op[1] == "self" else addr[op[2]]
                w = 6 | (((tgt - pc - 4) & 0x3FFFF) << 6)
                text[o:o + 3] = w.to_bytes(3, "little")
            pc += op_size(op)
    for t, ents in spec["tables"].items():
        words = spec["table_override"].get(t)
        if words is None:
            words = [0 if e is None else addr[e] for e in ents]
        o = addr[t] - RO_BASE
        ro[o:o + 4 * len(words)] = b"".join(struct.pack("<I", w) for w in words)
    syms = []
    for name in order:
        syms.append((name, addr[name], lay[name][1], 2, spec["funcs"][name]["bind"], 1))
    for alias, target in spec["aliases"]:
        syms.append((alias, addr[target], lay[target][1], 2, 1, 1))
    for name, target in spec["dups"]:
        syms.append((name, addr[target], lay[target][1], 2, 0, 1))
    for name, v, z in objsyms:
        syms.append((name, v, z, 1, 1, 2))
    syms.sort(key=lambda s: s[4])          # locals first, as in a real ELF
    sections = [
        dict(name=".flash.text", type=1, flags=6, addr=TEXT_BASE, data=bytes(text)),
        dict(name=".flash.rodata", type=1, flags=2, addr=RO_BASE, data=bytes(ro)),
        dict(name=".comment", type=1, flags=0x30, addr=0, data=comment(spec["toolchain"])),
    ]
    return elf_bytes(sections, syms, machine=spec["machine"], ident=spec["ident"])


def archive_bytes(arch):
    members = [(m, d) for m, d in arch.items() if m != "toolchain"]
    longnames, out = b"", bytearray(b"!<arch>\n")

    def member(name, data):
        hdr = (name.ljust(16) + "0".ljust(12) + "0".ljust(6) + "0".ljust(6) + "644".ljust(8)
               + str(len(data)).ljust(10) + "`\n").encode()
        assert len(hdr) == 60
        out.extend(hdr + data + (b"\n" if len(data) % 2 else b""))
    member("/", b"\0\0\0\0")
    names = {}
    for m, _ in members:
        if len(m) > 15:
            names[m] = "/%d" % len(longnames)
            longnames += (m + "/\n").encode()
        else:
            names[m] = m + "/"
    if longnames:
        member("//", longnames)
    for m, d in members:
        syms = [(n, 4 * i, 4, 2, 1, 1) for i, n in enumerate(d["funcs"])]
        syms += [(n, 4 * i, 4, 1, 1, 2) for i, n in enumerate(d["objs"])]
        sections = [dict(name=".text", type=1, flags=6, addr=0, data=b"\0" * 64),
                    dict(name=".rodata", type=1, flags=2, addr=0, data=b"\0" * 64),
                    dict(name=".comment", type=1, flags=0x30, addr=0,
                         data=comment([arch["toolchain"]]))]
        member(names[m], elf_bytes(sections, syms, e_type=1))
    return bytes(out)


def func_addr(elf, name):
    img = cfc.Image(elf, "t")
    (v, z), = img.funcs[name]
    sec = next(s for s in img.loaded if s["addr"] <= v < s["addr"] + s["size"])
    return sec["off"] + v - sec["addr"], z


def flip(elf, name, pos, bit):
    off, z = func_addr(elf, name)
    b = bytearray(elf)
    b[off + pos] ^= 1 << bit
    return bytes(b)


def spec_with(**changes):
    s = copy.deepcopy(BASE_SPEC)
    for k, v in changes.items():
        s[k] = v
    return s


def readb(p):
    with open(p, "rb") as f:
        return f.read()


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cfc.main(argv)
    return code, out.getvalue() + err.getvalue()


# ---------------------------------------------------------------- tests

class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = cls.tmp.name
        cls.repo = os.path.join(cls.dir, "repo")
        os.makedirs(os.path.join(cls.repo, "runtime"))
        open(os.path.join(cls.repo, "runtime", "kernels.c"), "w").close()
        cls.n = 0
        cls.ref = assemble(BASE_SPEC, 0)
        cls.pair = assemble(BASE_SPEC, 1)
        cls.cand = assemble(BASE_SPEC, 2)
        cls.arch = archive_bytes(BASE_ARCHIVE)
        cls.manifest = cls.make_manifest(cls.ref, cls.pair, cls.arch)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def path(cls, data, suffix):
        cls.n += 1
        p = os.path.join(cls.dir, "f%03d%s" % (cls.n, suffix))
        with open(p, "wb") as f:
            f.write(data)
        return p

    @classmethod
    def make_manifest(cls, ref, pair, arch, extra=(), expect=0):
        cls.n += 1
        out = os.path.join(cls.dir, "m%03d.json" % cls.n)
        code, text = run(["manifest", "--ref-elf", cls.path(ref, ".elf"),
                          "--pair-elf", cls.path(pair, ".elf"),
                          "--archive", cls.path(arch, ".a"), "--repo", cls.repo,
                          "--ref-label", "synthetic reference", "--out", out] + list(extra))
        assert code == expect, text
        cls.last_manifest_text = text
        return out if code == 0 else None

    def check(self, elf, arch=None, manifest=None, with_archive=True):
        argv = ["check", "--elf", self.path(elf, ".elf"),
                "--manifest", manifest or self.manifest]
        if with_archive:
            argv += ["--archive", self.path(arch if arch is not None else self.arch, ".a")]
        return run(argv)

    def expect(self, result, overall, *needles):
        code, text = result
        self.assertIn("OVERALL " + overall, text)
        self.assertEqual(code, {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[overall], text)
        for n in needles:
            self.assertIn(n, text)
        return text

    def line(self, text, name):
        return [l for l in text.splitlines() if l.split()[2:3] == [name]
                or (l.startswith("TABLE") and name in l.split())]


class ManifestTests(Base):
    def test_manifest_content(self):
        m = json.loads(readb(self.manifest))
        self.assertEqual(m["inventory"]["linked"], ["fe_alpha", "fe_beta", "fe_gamma", "helper_static"])
        self.assertEqual(m["inventory"]["unlinked"], ["fe_delta"])
        self.assertEqual(m["normalisation"]["source_paths"], ["runtime/kernels.c"])
        self.assertEqual(m["tables"]["k_fns"], [None, ["fe_alpha"], ["fe_beta"], ["fe_gamma"]])
        self.assertEqual(m["inventory"]["archive_objects"]["s_ws"], "unlinked")
        raw = readb(self.manifest).decode("ascii")
        self.assertNotIn("agent", raw)
        self.assertNotIn("C:/", raw)
        self.assertEqual(cfc.privacy_findings(raw), [])

    def test_manifest_deterministic(self):
        again = self.make_manifest(self.ref, self.pair, self.arch)
        self.assertEqual(readb(again), readb(self.manifest))

    def test_manifest_refuses_overwrite(self):
        code, text = run(["manifest", "--ref-elf", self.path(self.ref, ".elf"),
                          "--pair-elf", self.path(self.pair, ".elf"),
                          "--archive", self.path(self.arch, ".a"), "--repo", self.repo,
                          "--out", self.manifest])
        self.assertEqual(code, 2)
        self.assertIn("not overwritten", text)

    def test_privacy_rejection(self):
        cases = [
            ("unix home path", "log saved under /home/alice/logs"),
            ("windows user path", "cfg C:\\Users\\bob\\cfg.ini"),
            ("mac address", "dev aa:bb:cc:dd:ee:0f"),
            ("absolute build path", "built in /srv/ci/build42/out"),
        ]
        for what, s in cases:
            spec = copy.deepcopy(BASE_SPEC)
            spec["funcs"]["fe_alpha"]["ops"][1] = ("l32r", 2, ("str", s))
            with self.subTest(what):
                out = self.make_manifest(assemble(spec, 0), assemble(spec, 1), self.arch, expect=2)
                self.assertIsNone(out)
                self.assertIn("privacy scan failed", self.last_manifest_text)
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_alpha"]["ops"][1] = ("l32r", 2, ("str", "host xyzzy-box ok"))
        self.make_manifest(assemble(spec, 0), assemble(spec, 1), self.arch,
                           extra=["--forbid", "xyzzy-box"], expect=2)
        self.assertIn("machine identifier", self.last_manifest_text)
        spec = copy.deepcopy(BASE_SPEC)       # path literal not in the repository
        spec["funcs"]["fe_beta"]["ops"][1] = ("l32r", 11, ("str", "/home/alice/x/runtime/missing.c"))
        self.make_manifest(assemble(spec, 0), assemble(spec, 1), self.arch, expect=2)
        self.assertIn("path literal not found under --repo", self.last_manifest_text)

    def test_manifest_requires_equal_pair(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_alpha"]["ops"][0] = RAW3B
        self.make_manifest(self.ref, assemble(spec, 1), self.arch, expect=2)
        self.assertIn("no joint tiling", self.last_manifest_text)


class CheckTests(Base):
    def test_identical_pass(self):
        text = self.expect(self.check(self.cand), "PASS", "path_normalisations=1")
        self.assertIn("SAME_AFTER_PATH_NORMALISATION", self.line(text, "fe_beta")[0])
        self.assertIn("UNLINKED_AS_EXPECTED", self.line(text, "fe_delta")[0])
        for n in ("fe_alpha", "fe_gamma"):
            self.assertIn("SAME_SYMBOLIC", self.line(text, n)[0])
        self.assertIn("SAME_RAW", self.line(text, "helper_static")[0])   # no address fields

    def test_reference_itself_pass(self):
        text = self.expect(self.check(self.ref), "PASS")
        self.assertIn("SAME_RAW", self.line(text, "fe_alpha")[0])

    def test_every_name_reported_once(self):
        code, text = self.check(self.cand)
        names = [l.split()[2] for l in text.splitlines() if l.startswith("FUNC")]
        self.assertEqual(sorted(names), ["fe_alpha", "fe_beta", "fe_delta", "fe_gamma", "helper_static"])

    def test_ordinary_instruction_bit_flip(self):
        text = self.expect(self.check(flip(self.cand, "fe_alpha", 1, 3)), "FAIL")
        self.assertIn("DIFF", self.line(text, "fe_alpha")[0])
        self.assertIn("ordinary instruction bytes differ", self.line(text, "fe_alpha")[0])

    def test_address_target_change(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_alpha"]["ops"][2] = ("call", "fe_gamma")
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("target ['fe_gamma'], reference ['fe_beta']", self.line(text, "fe_alpha")[0])

    def test_literal_string_change(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_beta"]["ops"][2] = ("l32r", 13, ("str", "hello %x"))
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("DIFF", self.line(text, "fe_beta")[0])

    def test_string_object_content_change(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["strobjs"]["__func__$0"] = "fe_gamma2"
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("DIFF", self.line(text, "fe_gamma")[0])

    def test_number_literal_change(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_alpha"]["ops"][1] = ("l32r", 2, ("num", 0x12345679))
        self.expect(self.check(assemble(spec, 2)), "FAIL", "literal 0x12345679, reference 0x12345678")
        spec = copy.deepcopy(BASE_SPEC)        # inside an ESP32-S3 address range
        spec["funcs"]["fe_beta"]["ops"][4] = ("l32r", 4, ("num", 0x400011E8))
        self.expect(self.check(assemble(spec, 2)), "INCONCLUSIVE", "possible unsymbolised address")

    def test_function_size_change(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["helper_static"]["ops"].insert(0, RAW2)
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("size 10, reference 8", self.line(text, "helper_static")[0])

    def test_fill_byte_changed(self):
        off, z = func_addr(self.cand, "fe_beta")
        text = self.expect(self.check(flip(self.cand, "fe_beta", z - 1, 0)), "FAIL")
        self.assertIn("fill byte", self.line(text, "fe_beta")[0])

    def test_missing_required_function(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["helper_static"]["ops"] = [RAW3, RAW3B, RET]
        funcs = spec["funcs"]
        funcs["helper_renamed"] = funcs.pop("helper_static")
        spec["funcs"]["fe_gamma"]["ops"][1] = ("call", "helper_renamed")
        spec["tables"]["k_scalar_ops"] = [None, "helper_renamed"]
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("MISSING", self.line(text, "helper_static")[0])

    def test_unexpected_new_linked_function(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_epsilon"] = {"bind": 1, "ops": [RAW3, RET]}
        arch = copy.deepcopy(BASE_ARCHIVE)
        arch["alpha.c.obj"]["funcs"].append("fe_epsilon")
        text = self.expect(self.check(assemble(spec, 2), archive_bytes(arch)), "FAIL")
        self.assertIn("NEW_LINKED", self.line(text, "fe_epsilon")[0])

    def test_expected_unlinked_now_linked(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["funcs"]["fe_delta"] = {"bind": 1, "ops": [RAW3, RET]}
        text = self.expect(self.check(assemble(spec, 2)), "FAIL")
        self.assertIn("UNEXPECTED_LINKED", self.line(text, "fe_delta")[0])

    def test_inventory_changes_without_linking(self):
        arch = copy.deepcopy(BASE_ARCHIVE)
        arch["a_member_with_a_long_name.c.obj"]["funcs"].remove("fe_delta")
        arch["alpha.c.obj"]["funcs"].append("fe_zeta")
        text = self.expect(self.check(self.cand, archive_bytes(arch)), "FAIL")
        self.assertIn("REMOVED_FROM_LIBRARY", self.line(text, "fe_delta")[0])
        self.assertIn("NEW_UNLINKED", self.line(text, "fe_zeta")[0])

    def test_unlinked_object_now_linked(self):
        text = self.expect(self.check(assemble(spec_with(extra_objs=["s_ws"]), 2)), "FAIL")
        self.assertIn("UNEXPECTED_LINKED", text)

    def test_table_reordered(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_fns"] = [None, "fe_beta", "fe_alpha", "fe_gamma"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "entries reordered")

    def test_table_target_changed(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_fns"] = [None, "fe_alpha", "memcpy", "fe_gamma"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "[2] ['memcpy'], reference ['fe_beta']")

    def test_table_missing_entry(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_scalar_ops"] = [None, None]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "[1] missing entry")
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_fns"] = [None, "fe_alpha", "fe_beta"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "[3] missing entry")

    def test_table_unexpected_entry(self):
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_scalar_ops"] = ["fe_alpha", "helper_static"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "[0] unexpected entry")
        spec = copy.deepcopy(BASE_SPEC)
        spec["tables"]["k_scalar_ops"] = [None, "helper_static", "fe_beta"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "[2] unexpected entry")

    def test_table_missing(self):
        spec = copy.deepcopy(BASE_SPEC)
        del spec["tables"]["k_scalar_ops"]
        self.expect(self.check(assemble(spec, 2)), "FAIL", "table missing")

    def test_table_entry_unresolved(self):
        img = cfc.Image(assemble(BASE_SPEC, 2), "t")   # same layout: table size unchanged
        good = [0] + [img.funcs[n][0][0] for n in ("fe_alpha", "fe_beta", "fe_gamma")]
        spec = spec_with(table_override={"k_fns": [0, 0x12345678, good[2], good[3]]})
        self.expect(self.check(assemble(spec, 2)), "INCONCLUSIVE",
                    "does not resolve to a function start")

    def test_ambiguous_alias(self):
        text = self.expect(self.check(assemble(spec_with(aliases=[("fe_beta_alias", "fe_beta")]), 2)),
                           "INCONCLUSIVE", "ambiguous alias set")
        self.assertIn("INCONCLUSIVE", self.line(text, "fe_alpha")[0])
        self.assertIn("ambiguous alias set", [l for l in text.splitlines()
                                              if l.startswith("TABLE")][0])

    def test_duplicate_function_name(self):
        text = self.expect(self.check(assemble(spec_with(dups=[("fe_alpha", "memcpy")]), 2)),
                           "INCONCLUSIVE")
        self.assertIn("2 FUNC symbols", self.line(text, "fe_alpha")[0])

    def test_unsupported_architecture(self):
        self.expect(self.check(assemble(spec_with(machine=3), 2)), "INCONCLUSIVE", "not Xtensa")
        self.expect(self.check(assemble(spec_with(ident=(2, 1)), 2)), "INCONCLUSIVE",
                    "not ELF32 little-endian")
        self.expect(self.check(b"MZ" + b"\0" * 100), "INCONCLUSIVE", "not an ELF file")

    def test_toolchain_or_idf_mismatch_is_inconclusive(self):
        other = ["GCC: (crosstool-NG esp-13.2.0_20240530) 13.2.0"]
        self.expect(self.check(assemble(spec_with(toolchain=other), 2)), "INCONCLUSIVE",
                    "PRECOND FAILED  toolchain")
        self.expect(self.check(assemble(spec_with(idf="v5.3.1"), 2)), "INCONCLUSIVE",
                    "idf_ver")
        arch = copy.deepcopy(BASE_ARCHIVE)
        arch["toolchain"] = other[0]
        self.expect(self.check(self.cand, archive_bytes(arch)), "INCONCLUSIVE",
                    "archive members not built with the reference toolchain")
        # a real code difference under a different toolchain is still not FAIL
        spec = spec_with(toolchain=other)
        self.expect(self.check(flip(assemble(spec, 2), "fe_alpha", 1, 3)), "INCONCLUSIVE")

    def test_source_path_normalisation(self):
        ok = ["/opt/b/ferrite/runtime/kernels.c", "D:\\w\\ferrite\\runtime\\kernels.c",
              "runtime/kernels.c", "/x/some/other/root/runtime/kernels.c"]
        for p in ok:
            spec = copy.deepcopy(BASE_SPEC)
            spec["funcs"]["fe_beta"]["ops"][1] = ("l32r", 11, ("str", p))
            with self.subTest(p):
                text = self.expect(self.check(assemble(spec, 2)), "PASS", "path_normalisations=1")
                self.assertIn("SAME_AFTER_PATH_NORMALISATION", self.line(text, "fe_beta")[0])
        for p, verdict in (("/x/runtime/other.c", "INCONCLUSIVE"), ("kernels.c", "INCONCLUSIVE"),
                           ("/x/myruntime/kernels.c", "INCONCLUSIVE"),
                           ("/x/runtime/kernels.c.bak", "FAIL")):
            spec = copy.deepcopy(BASE_SPEC)
            spec["funcs"]["fe_beta"]["ops"][1] = ("l32r", 11, ("str", p))
            with self.subTest(p):
                text = self.expect(self.check(assemble(spec, 2)), verdict)
                self.assertNotIn("/x/", text)          # only the file name is printed

    def test_corrupt_or_incomplete_manifest(self):
        good = json.loads(readb(self.manifest))

        def write(obj, rehash=True, raw=None):
            if raw is None:
                if rehash:
                    obj["manifest_sha256"] = cfc.self_hash(obj)
                raw = json.dumps(obj).encode()
            return self.path(raw, ".json")
        cases = {
            "truncated": write(None, raw=readb(self.manifest)[:500]),
            "not json": write(None, raw=b"\x00\x01garbage"),
            "edited without rehash": write(dict(good, tables={}), rehash=False),
            "wrong schema": write(dict(good, schema="ferrite-code-manifest/99")),
            "missing field": write({k: v for k, v in good.items() if k != "tables"}),
            "empty comparison": write(dict(good, functions=[], inventory=dict(
                good["inventory"], linked=[],
                unlinked=good["inventory"]["unlinked"] + good["inventory"]["linked"]))),
            "no tables": write(dict(good, tables={})),
            "inconsistent inventory": write(dict(good, inventory=dict(
                good["inventory"], unlinked=[]))),
            "tiling short": write(dict(good, functions=[dict(good["functions"][0], tiling="3")]
                                       + good["functions"][1:])),
            "nonexistent": os.path.join(self.dir, "no_such_manifest.json"),
        }
        for what, m in cases.items():
            with self.subTest(what):
                self.expect(self.check(self.cand, manifest=m), "INCONCLUSIVE")

    def test_missing_or_corrupt_inputs(self):
        self.expect(run(["check", "--manifest", self.manifest]), "INCONCLUSIVE", "no --elf")
        self.expect(run(["check", "--elf", os.path.join(self.dir, "none.elf"),
                         "--manifest", self.manifest]), "INCONCLUSIVE", "cannot read")
        self.expect(self.check(self.cand, with_archive=False), "INCONCLUSIVE",
                    "no --archive given")
        self.expect(self.check(self.cand, arch=b"!<arch>\nbroken"), "INCONCLUSIVE")
        self.expect(self.check(self.cand, arch=b"not an archive"), "INCONCLUSIVE")

    def test_cli_exit_codes(self):
        script = os.path.join(HERE, "check_ferrite_code.py")
        for elf, code in ((self.cand, 0), (flip(self.cand, "fe_alpha", 1, 3), 1),
                          (assemble(spec_with(machine=3), 2), 2)):
            p = subprocess.run([sys.executable, "-I", "-B", script, "check",
                                "--elf", self.path(elf, ".elf"),
                                "--archive", self.path(self.arch, ".a"),
                                "--manifest", self.manifest], capture_output=True, text=True)
            self.assertEqual(p.returncode, code, p.stdout + p.stderr)
            self.assertTrue(p.stdout.rstrip().splitlines()[-1].startswith("OVERALL"))

    def test_systematic_synthetic_sweep(self):
        """Every bit of every byte of every linked synthetic function."""
        m = cfc.load_manifest(self.manifest)
        sp = m["normalisation"]["source_paths"]
        img = cfc.Image(bytearray(self.cand), "cand")
        total, missed = 0, []
        for f in m["functions"]:
            (v, z), = img.funcs[f["name"]]
            sec = next(s for s in img.loaded if s["addr"] <= v < s["addr"] + s["size"])
            base = sec["off"] + v - sec["addr"]
            self.assertTrue(cfc.compare_function(img, f, v, z, sp)[0].startswith("SAME"))
            for pos in range(z):
                for bit in range(8):
                    img.d[base + pos] ^= 1 << bit
                    verdict = cfc.compare_function(img, f, v, z, sp)[0]
                    img.d[base + pos] ^= 1 << bit
                    total += 1
                    if verdict.startswith("SAME"):
                        missed.append((f["name"], pos, bit))
        print("\nsynthetic sweep: %d single-bit mutations, %d not detected %s"
              % (total, len(missed), missed[:5]))
        self.assertGreater(total, 300)
        self.assertEqual(missed, [])


@unittest.skipUnless(os.environ.get("FERRITE_SWEEP_ELF"),
                     "set FERRITE_SWEEP_ELF to sweep the real reference functions")
class ReferenceSweep(unittest.TestCase):
    def test_every_byte_of_every_reference_function(self):
        elf = os.environ["FERRITE_SWEEP_ELF"]
        mpath = os.environ.get("FERRITE_SWEEP_MANIFEST",
                               os.path.join(HERE, "reference", "ferrite_code_stage2.json"))
        all_bits = os.environ.get("FERRITE_SWEEP_ALL_BITS") == "1"
        m = cfc.load_manifest(mpath)
        sp = m["normalisation"]["source_paths"]
        img = cfc.Image(bytearray(readb(elf)), "reference")
        counts, missed, funcs, nbytes = {}, [], 0, 0
        for f in m["functions"]:
            (v, z), = img.funcs[f["name"]]
            sec = next(s for s in img.loaded if s["addr"] <= v < s["addr"] + s["size"])
            base = sec["off"] + v - sec["addr"]
            self.assertTrue(cfc.compare_function(img, f, v, z, sp)[0].startswith("SAME"),
                            f["name"])
            funcs += 1
            nbytes += z
            for pos in range(z):
                bits = range(8) if all_bits else \
                    [hashlib.sha256(("%s:%d" % (f["name"], pos)).encode()).digest()[0] & 7]
                for bit in bits:
                    img.d[base + pos] ^= 1 << bit
                    verdict = cfc.compare_function(img, f, v, z, sp)[0]
                    img.d[base + pos] ^= 1 << bit
                    counts[verdict] = counts.get(verdict, 0) + 1
                    if verdict.startswith("SAME"):
                        missed.append((f["name"], pos, bit))
        total = sum(counts.values())
        print("\nreference sweep: %d functions, %d bytes, %d mutations (%s), verdicts %s, "
              "not detected %d %s" % (funcs, nbytes, total,
                                      "all 8 bits" if all_bits else "one seeded bit per byte",
                                      dict(sorted(counts.items())), len(missed), missed[:20]))
        self.assertEqual(funcs, len(m["functions"]))
        self.assertEqual(missed, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
