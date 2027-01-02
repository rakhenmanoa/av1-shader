#!/bin/sh
# Fabrique les vidéos de vérification (petites, synthétiques) : ffmpeg, aomenc et SvtAv1EncApp requis.
# Usage : tests/gen_media.sh [dossier]     puis     tests/verif_all.sh [dossier] [test_recon]
set -e
D=${1:-/tmp/media}
mkdir -p "$D"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
F="ffmpeg -v error -y"
A="aomenc -q --end-usage=q --cq-level=32 --ivf"

$F -f lavfi -i "testsrc2=s=640x360:r=30:d=1" -f lavfi -i "mandelbrot=s=640x360:r=30:end_scale=0.05" \
   -filter_complex "[0][1]blend=all_expr='if(gt(X,W/2),A,B)',noise=alls=6:allf=t,format=yuv420p" -frames:v 24 "$T/s.y4m"
$F -f lavfi -i "mandelbrot=s=480x272:r=15:end_scale=0.02:end_pts=60" \
   -vf "rotate=t/6:fillcolor=gray,noise=alls=5:allf=t,format=yuv420p" -frames:v 14 "$T/r.y4m"
$F -f lavfi -i "mandelbrot=s=1920x1080:r=30:end_scale=0.1" -f lavfi -i "testsrc2=s=1920x1080:r=30" \
   -filter_complex "[0][1]blend=all_expr='if(gt(Y,H/2),A,B)',noise=alls=4:allf=t,format=yuv420p" -frames:v 16 "$T/h.y4m"
$F -f lavfi -i "testsrc2=s=854x482:r=30:d=0.4,drawgrid=w=40:h=24:c=white" -pix_fmt yuv420p "$T/e.y4m"

# outils courants, tuiles, 10 bits, grain, tout intra
$A --cpu-used=5 -o "$D/aom.ivf" "$T/s.y4m"
$A --cpu-used=5 -b 10 -o "$D/aom10.ivf" "$T/s.y4m"
$A --cpu-used=5 --tile-columns=1 --tile-rows=1 -o "$D/tiles.ivf" "$T/s.y4m"
$A --cpu-used=5 --film-grain-test=3 -o "$D/grain.ivf" "$T/s.y4m"
$A --cpu-used=5 --kf-max-dist=0 -o "$D/intra.ivf" "$T/s.y4m"
# OBMC, inter-intra, warp simple et composé, masques (réglages lents)
$A --cpu-used=1 --limit=12 -o "$D/slow.ivf" "$T/r.y4m"
$A --cpu-used=1 --limit=12 -b 10 -o "$D/slow10.ivf" "$T/r.y4m"
SvtAv1EncApp -i "$T/h.y4m" -b "$D/svt1080.ivf" --preset 6 --crf 35 >/dev/null 2>&1
# contenu d'écran : IntraBC, palette
$A --cpu-used=5 --tune-content=screen --kf-max-dist=3 -o "$D/ibc.ivf" "$T/e.y4m"
# super-résolution et changement de taille (références d'une autre taille)
$A --cpu-used=5 --superres-mode=1 --superres-denominator=12 --superres-kf-denominator=10 -o "$D/sr.ivf" "$T/s.y4m"
$A --cpu-used=5 --superres-mode=2 -o "$D/srrand.ivf" "$T/s.y4m"
$A --cpu-used=5 --superres-mode=2 -b 10 -o "$D/sr10.ivf" "$T/s.y4m"
$A --cpu-used=3 --resize-mode=1 --resize-denominator=13 --resize-kf-denominator=9 -o "$D/resize.ivf" "$T/s.y4m"
# 4:2:2 et 4:4:4
for p in 422:2 444:1; do
    $F -i "$T/s.y4m" -frames:v 8 -strict -1 -pix_fmt yuv${p%:*}p "$T/x.y4m"
    $A --cpu-used=5 --profile=${p#*:} -o "$D/yuv${p%:*}.ivf" "$T/x.y4m"
    $A --cpu-used=5 --profile=${p#*:} --superres-mode=1 --superres-denominator=14 -o "$D/sr_yuv${p%:*}.ivf" "$T/x.y4m"
done
ls -l "$D"
