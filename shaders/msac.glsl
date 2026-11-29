/*
 * av1gpu — décodeur arithmétique multi-symboles AV1 (msac) en GLSL.
 *
 * Portage de dav1d/src/msac.c avec une fenêtre de 32 bits (ec_win = uint),
 * la variante que dav1d utilise sur les processeurs 32 bits : les symboles
 * décodés sont identiques à ceux de la fenêtre 64 bits.
 *
 * Le fichier qui inclut celui-ci doit déclarer :
 *   - MSAC_DATA : tableau uint contenant les octets du flux (4 par uint, petit-boutiste)
 *   - MSAC_CDF  : tableau uint contenant les CDF (une valeur 16 bits par uint)
 *
 * Copyright © 2018, VideoLAN and dav1d authors
 * Copyright © 2018, Two Orioles, LLC
 * Licence BSD-2 (voir shaders/itx_1d.glsl pour le texte complet).
 */

#define EC_PROB_SHIFT 6
#define EC_MIN_PROB 4
#define EC_WIN_SIZE 32

struct Msac {
    uint pos;      // position de lecture (octets)
    uint end;      // fin des données (octets)
    uint dif;
    uint rng;
    int  cnt;
    bool allow_update_cdf;
};

uint msac_byte(uint pos)
{
    return (MSAC_DATA[pos >> 2] >> ((pos & 3u) * 8u)) & 0xffu;
}

void msac_refill(inout Msac s)
{
    // Boucle "for" bornée plutôt que do/while : même résultat, mais plus
    // simple pour les compilateurs de shaders (llvmpipe plantait sur la
    // forme d'origine en flot divergent).
    int c = EC_WIN_SIZE - s.cnt - 24;
    uint dif = s.dif;
    for (int it = 0; it < 4; it++) {
        if (s.pos >= s.end) {
            // bits restants à 1
            dif |= ~(~0xffu << c);
            break;
        }
        dif |= (msac_byte(s.pos) ^ 0xffu) << c;
        s.pos++;
        c -= 8;
        if (c < 0) break;
    }
    s.dif = dif;
    s.cnt = EC_WIN_SIZE - c - 24;
}

void msac_init(out Msac s, uint data_off, uint size, bool disable_cdf_update)
{
    s.pos = data_off;
    s.end = data_off + size;
    s.dif = 0u;
    s.rng = 0x8000u;
    s.cnt = -15;
    s.allow_update_cdf = !disable_cdf_update;
    msac_refill(s);
}

void msac_norm(inout Msac s, uint dif, uint rng)
{
    int d = 15 - findMSB(rng);   // = 15 ^ (31 ^ clz(rng))
    int cnt = s.cnt;
    s.dif = dif << d;
    s.rng = rng << d;
    s.cnt = cnt - d;
    if (uint(cnt) < uint(d))     // comparaison non signée, comme dav1d
        msac_refill(s);
}

uint msac_decode_bool_equi(inout Msac s)
{
    uint r = s.rng;
    uint dif = s.dif;
    uint v = ((r >> 8) << 7) + EC_MIN_PROB;
    uint vw = v << (EC_WIN_SIZE - 16);
    uint ret = dif >= vw ? 1u : 0u;
    dif -= ret * vw;
    v += ret * (r - 2u * v);
    msac_norm(s, dif, v);
    return ret ^ 1u;
}

uint msac_decode_bool(inout Msac s, uint f)
{
    uint r = s.rng;
    uint dif = s.dif;
    uint v = ((r >> 8) * (f >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
    uint vw = v << (EC_WIN_SIZE - 16);
    uint ret = dif >= vw ? 1u : 0u;
    dif -= ret * vw;
    v += ret * (r - 2u * v);
    msac_norm(s, dif, v);
    return ret ^ 1u;
}

// cdf : indice du premier élément de la CDF dans MSAC_CDF.
// n_symbols = nombre de symboles - 1 ; MSAC_CDF[cdf + n_symbols] est le compteur.
uint msac_decode_symbol_adapt(inout Msac s, uint cdf, uint n_symbols)
{
    uint c = s.dif >> (EC_WIN_SIZE - 16), r = s.rng >> 8;
    uint u = s.rng, v = s.rng, val = 0u;
    // Le compteur (MSAC_CDF[cdf + n_symbols] <= 32) donne v = 0 au dernier
    // tour : la boucle s'arrête toujours à val <= n_symbols.
    for (; val <= n_symbols; val++) {
        u = v;
        v = r * (MSAC_CDF[cdf + val] >> EC_PROB_SHIFT);
        v >>= 7 - EC_PROB_SHIFT;
        v += EC_MIN_PROB * (n_symbols - val);
        if (c >= v) break;
    }
    msac_norm(s, s.dif - (v << (EC_WIN_SIZE - 16)), u - v);
    if (s.allow_update_cdf) {
        uint count = MSAC_CDF[cdf + n_symbols];
        uint rate = 4u + (count >> 4) + (n_symbols > 2u ? 1u : 0u);
        uint i;
        for (i = 0u; i < val; i++)
            MSAC_CDF[cdf + i] += (32768u - MSAC_CDF[cdf + i]) >> rate;
        for (; i < n_symbols; i++)
            MSAC_CDF[cdf + i] -= MSAC_CDF[cdf + i] >> rate;
        MSAC_CDF[cdf + n_symbols] = count + (count < 32u ? 1u : 0u);
    }
    return val;
}

uint msac_decode_bool_adapt(inout Msac s, uint cdf)
{
    uint bit = msac_decode_bool(s, MSAC_CDF[cdf]);
    if (s.allow_update_cdf) {
        uint count = MSAC_CDF[cdf + 1u];
        uint rate = 4u + (count >> 4);
        if (bit != 0u)
            MSAC_CDF[cdf] += (32768u - MSAC_CDF[cdf]) >> rate;
        else
            MSAC_CDF[cdf] -= MSAC_CDF[cdf] >> rate;
        MSAC_CDF[cdf + 1u] = count + (count < 32u ? 1u : 0u);
    }
    return bit;
}

uint msac_decode_hi_tok(inout Msac s, uint cdf)
{
    uint tok_br = msac_decode_symbol_adapt(s, cdf, 3u);
    uint tok = 3u + tok_br;
    if (tok_br == 3u) {
        tok_br = msac_decode_symbol_adapt(s, cdf, 3u);
        tok = 6u + tok_br;
        if (tok_br == 3u) {
            tok_br = msac_decode_symbol_adapt(s, cdf, 3u);
            tok = 9u + tok_br;
            if (tok_br == 3u)
                tok = 12u + msac_decode_symbol_adapt(s, cdf, 3u);
        }
    }
    return tok;
}

uint msac_decode_bools(inout Msac s, uint n)
{
    uint v = 0u;
    while (n-- > 0u)
        v = (v << 1) | msac_decode_bool_equi(s);
    return v;
}

uint msac_inv_recenter(uint r, uint v)
{
    if (v > (r << 1)) return v;
    else if ((v & 1u) == 0u) return (v >> 1) + r;
    else return r - ((v + 1u) >> 1);
}

int msac_decode_subexp(inout Msac s, int ref, int n, uint k)
{
    uint a = 0u;
    if (msac_decode_bool_equi(s) != 0u) {
        if (msac_decode_bool_equi(s) != 0u)
            k += msac_decode_bool_equi(s) + 1u;
        a = 1u << k;
    }
    uint v = msac_decode_bools(s, k) + a;
    return ref * 2 <= n ? int(msac_inv_recenter(uint(ref), v))
                        : n - 1 - int(msac_inv_recenter(uint(n - 1 - ref), v));
}

uint msac_decode_uniform(inout Msac s, uint n)
{
    int l = findMSB(n) + 1;
    uint m = (1u << l) - n;
    uint v = msac_decode_bools(s, uint(l - 1));
    return v < m ? v : (v << 1) - m + msac_decode_bool_equi(s);
}
