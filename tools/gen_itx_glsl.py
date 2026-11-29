#!/usr/bin/env python3
"""
Génère shaders/itx_1d.glsl à partir de src/itx_1d.c de dav1d.

Les transformées 1D de dav1d sont du C entier pur (papillons + arrondis),
donc elles se traduisent presque ligne à ligne en GLSL. Les pointeurs
(int32_t *c, stride) deviennent un indice de base dans le tableau
partagé T[] du workgroup.

Usage : gen_itx_glsl.py chemin/vers/dav1d/src/itx_1d.c > shaders/itx_1d.glsl
"""
import re
import sys

src = open(sys.argv[1]).read()

# Licence BSD-2 de dav1d (à conserver dans le code dérivé)
lic = src[: src.index("*/") + 2]

start = src.index("static NOINLINE void\ninv_dct4_1d_internal_c")
end = src.index("const itx_1d_fn dav1d_tx1d_fns")
body = src[start:end]

wht_start = src.index("void dav1d_inv_wht4_1d_c")
wht_end = src.index("}", wht_start) + 1
body += "\n" + src[wht_start:wht_end] + "\n"

# La macro inv_adst_1d(sz) est réécrite à la main plus bas
body = re.sub(r"#define inv_adst_1d\(sz\).*?inv_adst_1d\(16\)\s*\n\s*#undef inv_adst_1d",
              "", body, flags=re.S)

body = body.replace("NOINLINE ", "").replace("static ", "")
body = re.sub(r"^\s*assert\(.*?\);\s*$", "", body, flags=re.M)

# in / out sont des mots réservés en GLSL
body = re.sub(r"\bin\b", "ip", body)
body = re.sub(r"\bout\b", "op", body)
body = re.sub(r"\bmin\b", "mn", body)
body = re.sub(r"\bmax\b", "mx", body)

body = re.sub(r"(const\s+)?int32_t\s*\*\s*const\s+(\w+)", r"int \2", body)
body = body.replace("ptrdiff_t", "int")
# Les "const" locaux à initialiseur non constant sont refusés par GLSL
body = re.sub(r"\bconst\s+", "", body)

# GLSL n'accepte pas un int comme condition
body = body.replace("if (tx64)", "if (tx64 != 0)")

# c[expr] -> T[c + (expr)]
body = re.sub(r"\b(c|ip|op)\[([^\[\]]*)\]", r"T[\1 + (\2)]", body)

wrappers = []
for sz in (4, 8, 16):
    wrappers.append(f"""
void inv_adst{sz}_1d_c(int c, int stride, int mn, int mx) {{
    inv_adst{sz}_1d_internal_c(c, stride, mn, mx, c, stride);
}}
void inv_flipadst{sz}_1d_c(int c, int stride, int mn, int mx) {{
    inv_adst{sz}_1d_internal_c(c, stride, mn, mx, c + ({sz} - 1) * stride, -stride);
}}""")

print("/* Fichier GÉNÉRÉ par tools/gen_itx_glsl.py — ne pas modifier à la main.")
print(" * Dérivé de dav1d/src/itx_1d.c, dont voici la licence d'origine : */")
print(lic)
print()
print("#define CLIP(a) clamp((a), mn, mx)")
print(body)
print("\n".join(wrappers))
