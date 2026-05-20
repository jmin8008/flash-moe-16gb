/*
 * tokenizer_spm.h — Single-header SentencePiece-style BPE tokenizer
 *                   (LLaMA / Mixtral / Mistral family)
 *
 * Format produced by export_tokenizer_mixtral.py (magic "BPES").
 *
 * Differences from tokenizer.h (Qwen3/GPT-2 byte BPE):
 *   - No GPT-2 byte_to_unicode mapping; vocab strings are raw UTF-8.
 *   - Word starts are encoded with U+2581 ('▁'); a single '▁' is prepended
 *     to the input text and every regular space ' ' is replaced with '▁'.
 *   - Bytes that cannot otherwise be represented fall back to the
 *     <0xNN> vocab entries (Mixtral IDs 3..258).
 *   - Decoder converts '▁' back to ' ' and resolves <0xNN> entries to bytes.
 *
 * Usage:
 *   #define TOKENIZER_SPM_IMPL  // in exactly one .c file
 *   #include "tokenizer_spm.h"
 *
 *   spm_tokenizer tok;
 *   spm_load(&tok, "tokenizer.bin");
 *   uint32_t ids[4096];
 *   int n = spm_encode(&tok, "Hello, world!", ids, 4096, 1); // add_bos=1
 *   char piece[64];
 *   for (int i = 0; i < n; i++) {
 *       int k = spm_decode_piece(&tok, ids[i], piece, sizeof(piece));
 *       fwrite(piece, 1, k, stdout);
 *   }
 *   spm_free(&tok);
 */
#ifndef TOKENIZER_SPM_H
#define TOKENIZER_SPM_H

#include <stdint.h>
#include <stdbool.h>

#define SPM_MAX_TOKEN_LEN 256
#define SPM_MAX_PIECES    32768
#define SPM_INVALID_ID    0xFFFFFFFFu

typedef struct {
    char    *str;
    uint16_t len;
    uint32_t id;
} spm_vocab_entry;

typedef struct {
    char    *a, *b;
    uint16_t len_a, len_b;
} spm_merge;

typedef struct {
    char    *str;
    uint16_t len;
    uint32_t id;
} spm_added_token;

typedef struct {
    spm_vocab_entry *vocab;
    uint32_t         vocab_size;
    spm_merge       *merges;
    uint32_t         num_merges;
    spm_added_token *added;
    uint32_t         num_added;
    uint32_t  ht_mask, *ht_ids;  char **ht_keys; uint16_t *ht_klens;
    uint32_t  mt_mask, *mt_prio; char **mt_keys; uint16_t *mt_klens;
    uint32_t  byte_fallback_ids[256];
    uint32_t  bos_id, eos_id, unk_id;
} spm_tokenizer;

int  spm_load(spm_tokenizer *tok, const char *path);
int  spm_encode(const spm_tokenizer *tok, const char *text,
                uint32_t *out_ids, int max_ids, int add_bos);
int  spm_decode_piece(const spm_tokenizer *tok, uint32_t id,
                      char *out, int out_cap);
void spm_free(spm_tokenizer *tok);

#endif // TOKENIZER_SPM_H


#ifdef TOKENIZER_SPM_IMPL

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- hash table helpers ---------- */
static uint32_t spm_hash(const char *s, uint16_t len) {
    uint32_t h = 2166136261u;
    for (uint16_t i = 0; i < len; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static void spm_ht_insert(uint32_t *ids, char **keys, uint16_t *klens,
                          uint32_t mask, const char *key, uint16_t klen, uint32_t id) {
    uint32_t h = spm_hash(key, klen) & mask;
    while (ids[h] != SPM_INVALID_ID) h = (h + 1) & mask;
    ids[h] = id;
    keys[h] = (char*)key;
    klens[h] = klen;
}

static uint32_t spm_ht_lookup(const uint32_t *ids, char *const *keys, const uint16_t *klens,
                              uint32_t mask, const char *key, uint16_t klen) {
    uint32_t h = spm_hash(key, klen) & mask;
    while (ids[h] != SPM_INVALID_ID) {
        if (klens[h] == klen && memcmp(keys[h], key, klen) == 0)
            return ids[h];
        h = (h + 1) & mask;
    }
    return SPM_INVALID_ID;
}

static uint32_t spm_next_pow2(uint32_t n) {
    if (n < 2) return 2;
    n--;
    n |= n >> 1; n |= n >> 2; n |= n >> 4; n |= n >> 8; n |= n >> 16;
    return n + 1;
}

static int spm_read_u32(FILE *f, uint32_t *v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }
static int spm_read_u16(FILE *f, uint16_t *v) { return fread(v, 2, 1, f) == 1 ? 0 : -1; }

/* ---------- load ---------- */
int spm_load(spm_tokenizer *tok, const char *path) {
    memset(tok, 0, sizeof(*tok));
    tok->bos_id = SPM_INVALID_ID;
    tok->eos_id = SPM_INVALID_ID;
    tok->unk_id = SPM_INVALID_ID;
    for (int i = 0; i < 256; i++) tok->byte_fallback_ids[i] = SPM_INVALID_ID;

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "spm_load: cannot open %s\n", path); return -1; }

    char magic[4];
    uint32_t version;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "BPES", 4) != 0) goto fail;
    if (spm_read_u32(f, &version) || version != 1) goto fail;
    if (spm_read_u32(f, &tok->vocab_size)) goto fail;
    if (spm_read_u32(f, &tok->num_merges)) goto fail;
    if (spm_read_u32(f, &tok->num_added))  goto fail;

    tok->vocab = (spm_vocab_entry*)calloc(tok->vocab_size, sizeof(spm_vocab_entry));
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        if (spm_read_u32(f, &tok->vocab[i].id)) goto fail;
        if (spm_read_u16(f, &tok->vocab[i].len)) goto fail;
        tok->vocab[i].str = (char*)malloc(tok->vocab[i].len + 1);
        if (fread(tok->vocab[i].str, 1, tok->vocab[i].len, f) != tok->vocab[i].len) goto fail;
        tok->vocab[i].str[tok->vocab[i].len] = '\0';
    }

    tok->merges = (spm_merge*)calloc(tok->num_merges, sizeof(spm_merge));
    for (uint32_t i = 0; i < tok->num_merges; i++) {
        if (spm_read_u16(f, &tok->merges[i].len_a)) goto fail;
        tok->merges[i].a = (char*)malloc(tok->merges[i].len_a + 1);
        if (fread(tok->merges[i].a, 1, tok->merges[i].len_a, f) != tok->merges[i].len_a) goto fail;
        tok->merges[i].a[tok->merges[i].len_a] = '\0';
        if (spm_read_u16(f, &tok->merges[i].len_b)) goto fail;
        tok->merges[i].b = (char*)malloc(tok->merges[i].len_b + 1);
        if (fread(tok->merges[i].b, 1, tok->merges[i].len_b, f) != tok->merges[i].len_b) goto fail;
        tok->merges[i].b[tok->merges[i].len_b] = '\0';
    }

    tok->added = (spm_added_token*)calloc(tok->num_added, sizeof(spm_added_token));
    for (uint32_t i = 0; i < tok->num_added; i++) {
        if (spm_read_u32(f, &tok->added[i].id)) goto fail;
        if (spm_read_u16(f, &tok->added[i].len)) goto fail;
        tok->added[i].str = (char*)malloc(tok->added[i].len + 1);
        if (fread(tok->added[i].str, 1, tok->added[i].len, f) != tok->added[i].len) goto fail;
        tok->added[i].str[tok->added[i].len] = '\0';
    }
    fclose(f);

    uint32_t ht_size = spm_next_pow2(tok->vocab_size * 2);
    tok->ht_mask = ht_size - 1;
    tok->ht_ids   = (uint32_t*)malloc(ht_size * sizeof(uint32_t));
    tok->ht_keys  = (char**)calloc(ht_size, sizeof(char*));
    tok->ht_klens = (uint16_t*)calloc(ht_size, sizeof(uint16_t));
    memset(tok->ht_ids, 0xFF, ht_size * sizeof(uint32_t));
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        spm_ht_insert(tok->ht_ids, tok->ht_keys, tok->ht_klens, tok->ht_mask,
                      tok->vocab[i].str, tok->vocab[i].len, tok->vocab[i].id);
    }

    uint32_t mt_size = spm_next_pow2(tok->num_merges * 2);
    tok->mt_mask = mt_size - 1;
    tok->mt_prio  = (uint32_t*)malloc(mt_size * sizeof(uint32_t));
    tok->mt_keys  = (char**)calloc(mt_size, sizeof(char*));
    tok->mt_klens = (uint16_t*)calloc(mt_size, sizeof(uint16_t));
    memset(tok->mt_prio, 0xFF, mt_size * sizeof(uint32_t));
    for (uint32_t i = 0; i < tok->num_merges; i++) {
        uint16_t klen = tok->merges[i].len_a + 1 + tok->merges[i].len_b;
        char *key = (char*)malloc(klen);
        memcpy(key, tok->merges[i].a, tok->merges[i].len_a);
        key[tok->merges[i].len_a] = '\xff';
        memcpy(key + tok->merges[i].len_a + 1, tok->merges[i].b, tok->merges[i].len_b);
        spm_ht_insert(tok->mt_prio, tok->mt_keys, tok->mt_klens, tok->mt_mask, key, klen, i);
    }

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        const char *s = tok->vocab[i].str;
        uint16_t L = tok->vocab[i].len;
        if (L == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            int hi = -1, lo = -1;
            char ch1 = s[3], ch2 = s[4];
            if (ch1 >= '0' && ch1 <= '9') hi = ch1 - '0';
            else if (ch1 >= 'A' && ch1 <= 'F') hi = 10 + (ch1 - 'A');
            else if (ch1 >= 'a' && ch1 <= 'f') hi = 10 + (ch1 - 'a');
            if (ch2 >= '0' && ch2 <= '9') lo = ch2 - '0';
            else if (ch2 >= 'A' && ch2 <= 'F') lo = 10 + (ch2 - 'A');
            else if (ch2 >= 'a' && ch2 <= 'f') lo = 10 + (ch2 - 'a');
            if (hi >= 0 && lo >= 0) {
                tok->byte_fallback_ids[(hi << 4) | lo] = tok->vocab[i].id;
            }
        }
        if (L == 3 && memcmp(s, "<s>", 3) == 0)   tok->bos_id = tok->vocab[i].id;
        if (L == 4 && memcmp(s, "</s>", 4) == 0)  tok->eos_id = tok->vocab[i].id;
        if (L == 5 && memcmp(s, "<unk>", 5) == 0) tok->unk_id = tok->vocab[i].id;
    }

    fprintf(stderr, "spm_load: %u vocab, %u merges, %u added (BOS=%u EOS=%u UNK=%u)\n",
            tok->vocab_size, tok->num_merges, tok->num_added,
            tok->bos_id, tok->eos_id, tok->unk_id);
    return 0;

fail:
    fclose(f);
    fprintf(stderr, "spm_load: parse error in %s\n", path);
    return -1;
}

void spm_free(spm_tokenizer *tok) {
    for (uint32_t i = 0; i < tok->vocab_size; i++) free(tok->vocab[i].str);
    free(tok->vocab);
    for (uint32_t i = 0; i < tok->num_merges; i++) {
        free(tok->merges[i].a); free(tok->merges[i].b);
    }
    free(tok->merges);
    for (uint32_t i = 0; i < tok->num_added; i++) free(tok->added[i].str);
    free(tok->added);
    free(tok->ht_ids); free(tok->ht_keys); free(tok->ht_klens);
    uint32_t mt_cap = tok->mt_mask + 1;
    for (uint32_t i = 0; i < mt_cap; i++)
        if (tok->mt_prio[i] != SPM_INVALID_ID) free(tok->mt_keys[i]);
    free(tok->mt_prio); free(tok->mt_keys); free(tok->mt_klens);
    memset(tok, 0, sizeof(*tok));
}

/* ---------- encode ---------- */
typedef struct { char *str; uint16_t len; int prev, next; } spm_piece;

static uint32_t spm_merge_lookup(const spm_tokenizer *tok,
                                 const char *a, uint16_t la,
                                 const char *b, uint16_t lb) {
    uint16_t klen = la + 1 + lb;
    if (klen > SPM_MAX_TOKEN_LEN * 2 + 1) return SPM_INVALID_ID;
    char key[SPM_MAX_TOKEN_LEN * 2 + 2];
    memcpy(key, a, la);
    key[la] = '\xff';
    memcpy(key + la + 1, b, lb);
    return spm_ht_lookup(tok->mt_prio, tok->mt_keys, tok->mt_klens, tok->mt_mask, key, klen);
}

static int spm_emit_byte_fallback(const spm_tokenizer *tok, uint8_t byte,
                                  uint32_t *out_ids, int *out_n, int max_ids) {
    if (*out_n >= max_ids) return -1;
    uint32_t id = tok->byte_fallback_ids[byte];
    if (id == SPM_INVALID_ID) {
        id = tok->unk_id;
        if (id == SPM_INVALID_ID) return -1;
    }
    out_ids[(*out_n)++] = id;
    return 0;
}

int spm_encode(const spm_tokenizer *tok, const char *text,
               uint32_t *out_ids, int max_ids, int add_bos) {
    int out_n = 0;
    if (add_bos && tok->bos_id != SPM_INVALID_ID && out_n < max_ids)
        out_ids[out_n++] = tok->bos_id;

    int text_len = (int)strlen(text);
    static const char SPM_SP[3] = { (char)0xE2, (char)0x96, (char)0x81 };  /* '▁' */

    int norm_cap = (text_len + 1) * 3 + 16;
    char *norm = (char*)malloc(norm_cap);
    int npos = 0;
    memcpy(norm + npos, SPM_SP, 3); npos += 3;
    for (int i = 0; i < text_len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == ' ') { memcpy(norm + npos, SPM_SP, 3); npos += 3; }
        else norm[npos++] = (char)c;
    }
    norm[npos] = '\0';

    int pos = 0;
    while (pos < npos && out_n < max_ids) {
        int chunk_end = npos;
        uint32_t found_added_id = SPM_INVALID_ID;
        int      found_added_len = 0;
        int      found_added_at  = chunk_end;
        for (uint32_t i = 0; i < tok->num_added; i++) {
            int alen = tok->added[i].len;
            if (alen == 0) continue;
            for (int j = pos; j <= npos - alen; j++) {
                if (memcmp(norm + j, tok->added[i].str, alen) == 0) {
                    if (j < found_added_at ||
                        (j == found_added_at && alen > found_added_len)) {
                        found_added_at  = j;
                        found_added_len = alen;
                        found_added_id  = tok->added[i].id;
                    }
                    break;
                }
            }
        }
        if (found_added_id != SPM_INVALID_ID) chunk_end = found_added_at;

        int chunk_len = chunk_end - pos;
        if (chunk_len > 0) {
            spm_piece pieces[SPM_MAX_PIECES];
            int num_pieces = 0;
            int i = 0;
            while (i < chunk_len && num_pieces < SPM_MAX_PIECES) {
                uint8_t c = (uint8_t)norm[pos + i];
                int clen;
                if (c < 0x80) clen = 1;
                else if (c < 0xE0) clen = 2;
                else if (c < 0xF0) clen = 3;
                else clen = 4;
                if (i + clen > chunk_len) clen = chunk_len - i;
                pieces[num_pieces].str  = norm + pos + i;
                pieces[num_pieces].len  = (uint16_t)clen;
                pieces[num_pieces].prev = num_pieces - 1;
                pieces[num_pieces].next = num_pieces + 1;
                num_pieces++;
                i += clen;
            }
            if (num_pieces > 0) pieces[num_pieces - 1].next = -1;

            static char arena[1024 * 64];
            int arena_pos = 0;
            int active = num_pieces;

            while (active > 1) {
                uint32_t best_prio = SPM_INVALID_ID;
                int best_idx = -1;
                int ci = 0;
                while (ci != -1) {
                    int ni = pieces[ci].next;
                    if (ni == -1) break;
                    uint32_t prio = spm_merge_lookup(tok,
                                                    pieces[ci].str, pieces[ci].len,
                                                    pieces[ni].str, pieces[ni].len);
                    if (prio < best_prio) { best_prio = prio; best_idx = ci; }
                    ci = ni;
                }
                if (best_idx == -1) break;
                int ni = pieces[best_idx].next;
                uint16_t new_len = pieces[best_idx].len + pieces[ni].len;
                if (new_len > SPM_MAX_TOKEN_LEN) break;
                if (pieces[best_idx].str + pieces[best_idx].len == pieces[ni].str) {
                    pieces[best_idx].len = new_len;
                } else {
                    if (arena_pos + new_len > (int)sizeof(arena)) arena_pos = 0;
                    memcpy(arena + arena_pos, pieces[best_idx].str, pieces[best_idx].len);
                    memcpy(arena + arena_pos + pieces[best_idx].len, pieces[ni].str, pieces[ni].len);
                    pieces[best_idx].str = arena + arena_pos;
                    pieces[best_idx].len = new_len;
                    arena_pos += new_len;
                }
                pieces[best_idx].next = pieces[ni].next;
                if (pieces[ni].next != -1) pieces[pieces[ni].next].prev = best_idx;
                active--;
            }

            int ci2 = 0;
            while (ci2 != -1 && out_n < max_ids) {
                uint32_t id = spm_ht_lookup(tok->ht_ids, tok->ht_keys, tok->ht_klens,
                                            tok->ht_mask, pieces[ci2].str, pieces[ci2].len);
                if (id != SPM_INVALID_ID) {
                    out_ids[out_n++] = id;
                } else {
                    for (int b = 0; b < pieces[ci2].len; b++) {
                        if (spm_emit_byte_fallback(tok, (uint8_t)pieces[ci2].str[b],
                                                   out_ids, &out_n, max_ids) < 0) break;
                    }
                }
                ci2 = pieces[ci2].next;
            }
        }

        if (found_added_id != SPM_INVALID_ID && out_n < max_ids) {
            out_ids[out_n++] = found_added_id;
            pos = found_added_at + found_added_len;
        } else {
            pos = chunk_end;
        }
    }

    free(norm);
    return out_n;
}

/* ---------- decode ---------- */
int spm_decode_piece(const spm_tokenizer *tok, uint32_t id, char *out, int out_cap) {
    if (id >= tok->vocab_size) return 0;
    if (id == tok->bos_id || id == tok->eos_id || id == tok->unk_id) return 0;

    for (int b = 0; b < 256; b++) {
        if (tok->byte_fallback_ids[b] == id) {
            if (out_cap < 1) return 0;
            out[0] = (char)b;
            return 1;
        }
    }

    const char *s = tok->vocab[id].str;
    uint16_t L = tok->vocab[id].len;
    int o = 0;
    for (uint16_t i = 0; i < L; ) {
        if (i + 3 <= L &&
            (uint8_t)s[i] == 0xE2 && (uint8_t)s[i+1] == 0x96 && (uint8_t)s[i+2] == 0x81) {
            if (o >= out_cap) break;
            out[o++] = ' ';
            i += 3;
        } else {
            if (o >= out_cap) break;
            out[o++] = s[i++];
        }
    }
    return o;
}

#endif /* TOKENIZER_SPM_IMPL */
