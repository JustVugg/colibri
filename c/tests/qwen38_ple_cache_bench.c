/* Optional generated-fixture A/B: repeated greedy requests through the real core.
 * stdout is one JSON record. Hash every logit's bits, not just the chosen token. */
#define QWEN38_NO_MAIN
#include "../qwen38.c"
static uint64_t digest(uint64_t h,const void *p,size_t n) {
    const uint8_t *b=p;for(size_t i=0;i<n;i++){h^=b[i];h*=1099511628211ULL;}return h;
}
static uint64_t request(Model *m,int rounds,double *seconds) {
    const int prompt[]={1,3,4,5,6};uint64_t hash=1469598103934665603ULL;
    for(int r=0;r<rounds;r++){
        reset_recurrent(m);m->kv_len=0;
        float *lo=q38_forward(m,prompt,5,0,1,NULL);m->kv_len=5;
        for(int j=0;j<64;j++){
            int token=0;for(int v=1;v<m->c.vocab;v++)if(lo[v]>lo[token])token=v;
            hash=digest(hash,&token,sizeof token);hash=digest(hash,lo,(size_t)m->c.vocab*sizeof(float));
            free(lo);double t=now_s();
            lo=q38_forward(m,&token,1,5+j,1,NULL);m->kv_len++;
            *seconds+=now_s()-t;
        }
        free(lo);
    }
    return hash;
}
int main(int argc,char **argv) {
    if(argc!=2){fprintf(stderr,"usage: %s snapshot\n",argv[0]);return 2;}
    Model m;model_init(&m,argv[1],4,8);m.max_t=128;ensure_kv(&m);
    double warm=0;request(&m,1,&warm);
    uint64_t reads=m.ple_reads,bytes=m.ple_read_bytes,hits=m.ple_hot.hits,queries=m.ple_hot.queries;
    double seconds=0;uint64_t hash=request(&m,8,&seconds);
    printf("{\"tok_s\":%.9f,\"hash\":\"%016llx\",\"reads\":%llu,\"read_bytes\":%llu,"
           "\"hits\":%llu,\"queries\":%llu,\"cache_bytes\":%zu}\n",512/seconds,(unsigned long long)hash,
           (unsigned long long)(m.ple_reads-reads),(unsigned long long)(m.ple_read_bytes-bytes),
           (unsigned long long)(m.ple_hot.hits-hits),(unsigned long long)(m.ple_hot.queries-queries),m.ple_hot.bytes);
    q38_model_free(&m);return 0;
}
