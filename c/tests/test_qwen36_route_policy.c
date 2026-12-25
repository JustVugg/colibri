#include <assert.h>
#include <stdio.h>
#include "../qwen36_route_policy.h"
int main(void) {
    for (int win = 0; win < QR_MODES; win++) {
        Q36RouteCost c = {0};
        for (int n = 0; n < 6; n++) {
            int a = q36_route_choose(&c, QR_AUTO, 8, 24);
            assert(a == n % QR_MODES);
            q36_route_sample(&c, a, (a == win ? 1.0 : 4.0) * (n + 1), n + 1);
        }
        assert(q36_route_choose(&c, QR_AUTO, 8, 24) == win);
        c.cost[(win + 1) % QR_MODES] = 0.96;
        assert(q36_route_choose(&c, QR_AUTO, 8, 24) == win);
        assert(q36_route_choose(&c, QR_AUTO, 0, 32) == QR_HYBRID);
        assert(q36_route_choose(&c, QR_CPU, 0, 32) == QR_CPU);
    }
    Q36RouteCost c = {0};
    for (int j = 0; j < 20; j++) {
        int a = q36_route_choose(&c, QR_AUTO, 32, 0);
        assert(a != QR_HYBRID);
        q36_route_sample(&c, a, a == QR_CPU ? 1.0 : 2.0, 32);
    }
    assert(c.best == QR_CPU);
    puts("PASS qwen36 adaptive expert placement");
    return 0;
}
