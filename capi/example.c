/* The C ABI from C. Build the library, then (Linux):
 *   cc capi/example.c -Icapi -Lbuild -lheme_c -Wl,-rpath,'$ORIGIN' -o build/example
 *   build/example build/tiny "The "
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "heme.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: example <model dir> <prompt>\n");
        return 2;
    }
    uint8_t err[1024] = {0};
    uint64_t model = heme_model_load((const uint8_t *)argv[1], strlen(argv[1]), 0, err, sizeof err);
    if (!model) {
        fprintf(stderr, "%s\n", (const char *)err);
        return 1;
    }
    heme_capi_Sampling greedy = {0.0f, 1.0f, 0.0f, 1.0f, 0};
    uint64_t text = heme_generate_text(model, (const uint8_t *)argv[2], strlen(argv[2]), 16, &greedy, 0,
                                       err, sizeof err);
    uint32_t kind = 0;
    uint64_t length = 0;
    int status = 1;
    if (text && heme_buffer_info(text, &kind, &length)) {
        uint8_t *out = malloc(length + 1);
        if (out && heme_buffer_read_bytes(text, out, length)) {
            out[length] = 0;
            printf("%s%s\n", argv[2], (const char *)out);
            status = 0;
        }
        free(out);
    } else {
        fprintf(stderr, "%s\n", err[0] ? (const char *)err : "the call failed");
    }
    heme_buffer_free(text);
    heme_model_free(model);
    return status;
}
