#!/bin/sh
# Grain de film : chaque image lue par test_recon est comparée à celles de dav1d (programme
# dav1d requis), sans tenir compte de l'ordre (test_recon écrit en ordre de décodage).
# Usage : tests/verif_grain.sh test_recon video.ivf [...]
B=$1; shift
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for f in "$@"; do
    dav1d -q -i "$f" -o "$T/r.y4m" && "$B" -play -fast -t 4 -o "$T/o.y4m" "$f" >/dev/null 2>&1
    python3 -I - "$T/o.y4m" "$T/r.y4m" "$(basename "$f")" <<'PY'
import sys, hashlib
def images(p):
    d = open(p, 'rb').read(); i = d.index(b'\n') + 1; n = 0; r = set()
    j = i + 6
    k = d.find(b'FRAME\n', j + 1000); n = (k if k > 0 else len(d)) - j
    while i < len(d): r.add(hashlib.md5(d[i + 6:i + 6 + n]).digest()); i += 6 + n
    return r
a, b = images(sys.argv[1]), images(sys.argv[2])
print('%-16s %s' % (sys.argv[3], 'identique (%d images)' % len(b) if b <= a else 'DIFFERENT : %d images sur %d' % (len(b - a), len(b))))
PY
done
