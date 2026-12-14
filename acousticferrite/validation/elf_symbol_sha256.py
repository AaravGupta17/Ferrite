"""Print size and sha256 of named data symbols in a 32-bit little-endian ELF
(e.g. the ESP32-S3 firmware). Reads only; standard library only.

    python elf_symbol_sha256.py FIRMWARE.elf SYMBOL [SYMBOL ...]

Exit status 1 if a symbol is missing or does not lie in a section with file
contents.
"""
import hashlib
import struct
import sys


def main(path, names):
    d = open(path, "rb").read()
    if d[:4] != b"\x7fELF" or d[4] != 1 or d[5] != 1:
        sys.exit("not a 32-bit little-endian ELF: " + path)
    shoff, = struct.unpack_from("<I", d, 0x20)
    shentsize, shnum = struct.unpack_from("<HH", d, 0x2E)
    secs = [struct.unpack_from("<IIIIIIIIII", d, shoff + i * shentsize) for i in range(shnum)]
    syms = {}
    for name_off, typ, flags, addr, off, size, link, info, align, entsize in secs:
        if typ != 2:                                  # SHT_SYMTAB
            continue
        stroff = secs[link][4]
        for j in range(size // 16):
            st_name, st_value, st_size, st_info, st_other, st_shndx = \
                struct.unpack_from("<IIIBBH", d, off + j * 16)
            end = d.index(b"\0", stroff + st_name)
            syms[d[stroff + st_name:end].decode()] = (st_value, st_size, st_shndx)
    rc = 0
    for n in names:
        if n not in syms:
            print("%s\tMISSING" % n)
            rc = 1
            continue
        value, size, shndx = syms[n]
        s = secs[shndx] if 0 < shndx < len(secs) else None
        if s is None or s[1] == 8:                   # SHT_NOBITS (.bss)
            print("%s\t%d\tNO_FILE_CONTENT" % (n, size))
            rc = 1
            continue
        start = s[4] + (value - s[3])
        print("%s\t%d\t%s" % (n, size, hashlib.sha256(d[start:start + size]).hexdigest()))
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
