#include "../qwen36_kv_layout.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
int main(void) {
    Q36KVLayout p;
    assert(q36_layout_parse(&p, NULL, NULL, 0, 0, 0) && !p.devices);
    assert(!q36_layout_parse(&p, NULL, "1", 1, 0, 10));
    assert(!q36_layout_parse(&p, "3", "0", 1, 0, 10));
    assert(!q36_layout_parse(&p, "1", "11", 1, 0, 10));
    assert(!q36_layout_parse(&p, "4", "7", 1, 0, 10));
    assert(!q36_layout_parse(&p, "1", "1a", 1, 0, 10));
    assert(!q36_layout_parse(&p, "1", "0", INT_MAX, 1, INT_MAX));
    assert(!q36_layout_parse(&p, "1", "0", 262144, 1, 262144));
    assert(q36_layout_parse(&p, "1", NULL, 8448, 512, 262144));
    assert(p.positions == 8960 && q36_layout_bytes(&p, p.positions, 0)==183500800);
    assert(q36_layout_parse(&p, "1", "10", 2845, 16, 262144));
    assert(p.positions==3072 && q36_layout_bytes(&p, p.positions, 0)==0);
    for (int d=1; d<=4; d*=2) for (int h=0; h<=10; ++h) {
        char dev[2]={(char)('0'+d),0}, host[8];
        snprintf(host,sizeof host,"%d",h);
        int valid = (d==1 || 10-h>=d);
        assert(q36_layout_parse(&p,dev,host,1009984,16,1010000)==valid);
        if (!valid) continue;
        assert(p.positions==1010000);
        size_t tot = q36_layout_bytes(&p,p.positions,-1);
        assert(tot==(size_t)2048*h*p.positions);
        for (int i=0;i<d;i++) {
            size_t bytes=q36_layout_bytes(&p,p.positions,i);
            assert(bytes<=q36_layout_bytes(&p,p.positions,0));
            tot += bytes;
        }
        assert(tot==20684800000ULL);
        for (int i=0;i<10;i++) assert(q36_layout_owner(&p,i)==(i>=10-h?-1:i%d));
    }
    puts("PASS request limits, 1/2/4 GPU placement, host spill and byte conservation");
}
