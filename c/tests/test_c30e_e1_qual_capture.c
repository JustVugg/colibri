/* Model-free structural writer test; no backend, inference or snapshot. */
#include "../c30e_e1_qual_capture.h"
int main(void) {
    int meta[] = { 2, 2, 2, 2, 3, 2, 1, 2 }, ids[] = { 4, 5 };
    int route[] = { 1, 0 };
    float weights[] = { .75f, .25f };
    uint16_t half[] = { 0x3c00, 0x4000 };
    float rec[] = { 2.f, 3.f }, conv[] = { 4.f, 5.f };
    float logits[] = { 1.f, 2.f, 3.f };
    int pos = c30e_qual_pos();
    if (pos != 2) return 2;
    for (int l = 0; l < 2; l++)
        for (int r = 0; r < 2; r++) {
            c30e_qual_write(C30E_QUAL_ROUTE_IDS, pos, l, r, route, sizeof route);
            c30e_qual_write(C30E_QUAL_ROUTE_WEIGHTS, pos, l, r, weights, sizeof weights);
        }
    c30e_qual_write(C30E_QUAL_META, pos, -1, -1, meta, sizeof meta);
    c30e_qual_write(C30E_QUAL_IDS, pos, -1, -1, ids, sizeof ids);
    c30e_qual_write(C30E_QUAL_REC, pos, 0, -1, rec, sizeof rec);
    c30e_qual_write(C30E_QUAL_CONV, pos, 0, -1, conv, sizeof conv);
    for (int t = 0; t < 2; t++) {
        c30e_qual_write(C30E_QUAL_K, pos, 1, t, half, sizeof half);
        c30e_qual_write(C30E_QUAL_V, pos, 1, t, half, sizeof half);
    }
    c30e_qual_write(C30E_QUAL_LOGITS, pos, -1, 1, logits, sizeof logits);
    c30e_qual_finish(pos);
    return 0;
}
