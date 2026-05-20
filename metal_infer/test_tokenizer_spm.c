/*
 * test_tokenizer_spm.c — standalone correctness test for tokenizer_spm.h
 *
 * Build: clang -O2 -o test_tokenizer_spm test_tokenizer_spm.c
 *
 * Reads tokenizer.bin from the cwd, encodes a fixed list of test strings,
 * prints the token IDs. Compare manually (or via the Python harness)
 * against transformers AutoTokenizer.encode().
 */
#include <stdio.h>
#include <string.h>

#define TOKENIZER_SPM_IMPL
#include "tokenizer_spm.h"

static const char *TESTS[] = {
    "Hello",
    "Hello, world!",
    "The capital of France is",
    "Paris",
    " Paris",
    "[INST] What is 2+2? [/INST]",
    "The quick brown fox jumps over the lazy dog.",
    "한국어 테스트",
    NULL,
};

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "tokenizer.bin";
    spm_tokenizer tok;
    if (spm_load(&tok, path) != 0) return 1;

    uint32_t ids[1024];
    for (int t = 0; TESTS[t] != NULL; t++) {
        int n = spm_encode(&tok, TESTS[t], ids, 1024, 1 /* add_bos */);
        printf("INPUT  : %s\n", TESTS[t]);
        printf("IDS(%d): ", n);
        for (int i = 0; i < n; i++) printf("%u ", ids[i]);
        printf("\nDECODE : ");
        char piece[64];
        for (int i = 0; i < n; i++) {
            int k = spm_decode_piece(&tok, ids[i], piece, sizeof(piece));
            fwrite(piece, 1, k, stdout);
        }
        printf("\n\n");
    }

    spm_free(&tok);
    return 0;
}
