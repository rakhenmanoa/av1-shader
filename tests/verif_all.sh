#!/bin/sh
# Vérification bit-exact de toutes les vidéos de test d'un dossier (par défaut /tmp/media).
# Usage : tests/verif_all.sh [dossier] [programme test_recon]
D=${1:-/tmp/media}
B=${2:-./build_asm/test_recon}
for f in "$D"/*.ivf; do
    printf '%-20s ' "$(basename "$f")"
    "$B" "$f" 2>&1 | grep RÉSULTAT
done
