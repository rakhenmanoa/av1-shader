#!/bin/sh
# Vérification de bout en bout du décodeur av1gpu : chaque image rendue (film grain
# compris) est comparée à dav1d seul. Chaque vidéo est décodée deux fois : normalement,
# puis avec une trame sur deux forcée sur le CPU (passages de références GPU <-> CPU).
# Usage : tests/verif_dec.sh [dossier] [programme av1gpu]
D=${1:-/tmp/media}
B=${2:-./build/av1gpu}
err=0
for f in "$D"/*.ivf "$D"/*.obu; do
    [ -e "$f" ] || continue
    for opt in "" "--cpu-every 2"; do
        printf '%-20s %-14s ' "$(basename "$f")" "${opt:-GPU}"
        out=$("$B" "$f" --verify $opt 2>&1)
        st=$?
        echo "$out" | grep -E 'VÉRIFICATION' || echo "$out" | tail -1
        [ $st -eq 0 ] || err=1
    done
done
[ $err -eq 0 ] && echo "TOUT EST IDENTIQUE À DAV1D" || echo "ÉCHECS"
exit $err
