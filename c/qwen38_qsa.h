#ifndef COLI_QWEN38_QSA_H
#define COLI_QWEN38_QSA_H

/* Derived keys belong to a single serve turn. Raw IK stays authoritative.
 * Only consecutive single-row CPU calls may reuse a complete block. */
typedef struct Q38IndexCache {
    float *keys;
    int capacity, valid, next, reused;
} Q38IndexCache;

static void q38_index_begin(Model *m,int prompt,int limit) {
    const Cfg *c=&m->c;
    if(m->index_cache || m->mpos || (m->vis_map && m->vis_rows_n) || m->mtp ||
       c->idx_dim!=128 || c->idx_ratio!=4 ||
       c->idx_budget!=2048 || limit<2 || prompt<0 || prompt>=m->max_t)return;
    int end=limit>m->max_t-prompt?m->max_t:prompt+limit;
    if(end/4<=512)return;
    m->index_cache=calloc((size_t)c->layers,sizeof(Q38IndexCache));
    if(m->index_cache)
        for(int i=0;i<c->layers;i++)m->index_cache[i].capacity=end/4;
}

static void q38_index_end(Model *m) {
    if(!m->index_cache)return;
    int reused=0;
    for(int i=0;i<m->c.layers;i++){
        reused+=m->index_cache[i].reused;
        free(m->index_cache[i].keys);
    }
    const char *timers=getenv("COLI_TIMERS");
    if(reused && timers && *timers=='1')
        fprintf(stderr,"[qwen38] QSA cached index reused in %d layers\n",reused);
    free(m->index_cache);
    m->index_cache=NULL;
}

static Q38IndexCache *q38_index_prepare(Model *m,int layer,int pos,int rows,int mux,int blocks) {
    if(!m->index_cache || layer<0 || layer>=m->c.layers)return NULL;
    Q38IndexCache *cache=m->index_cache+layer;
    if(rows!=1 || mux || m->mpos || blocks<=512 || blocks>cache->capacity){
        cache->valid=0;
        return NULL;
    }
    if(!cache->keys){
        if((size_t)cache->capacity>SIZE_MAX/(128*sizeof(float)))return NULL;
        cache->keys=malloc((size_t)cache->capacity*128*sizeof(float));
        if(!cache->keys){cache->capacity=0;return NULL;}
    }
    if(cache->next!=pos)cache->valid=0;
    if(cache->valid)cache->reused=1;
    cache->next=pos+1;
    return cache;
}

/* The worst retained block is the root. Preserve the reference tie break
 * and sort the retained prefix before attention accumulates in that order. */
static void q38_index_sink(Q38Block *a,int i,int n) {
    Q38Block item=a[i];
    while(i<n/2){
        int j=2*i+1;
        if(j+1<n && q38_block_desc(a+j,a+j+1)<0)j++;
        if(q38_block_desc(&item,a+j)>=0)break;
        a[i]=a[j];
        i=j;
    }
    a[i]=item;
}

static void q38_index_select(Q38Block *a,int n,int k) {
    if(k<=0)return;
    for(int i=0;i<n;i++){
        uint32_t bits;
        memcpy(&bits,&a[i].score,sizeof(bits));
        if((bits&0x7f800000u)==0x7f800000u){
            qsort(a,n,sizeof(*a),q38_block_desc);
            return;
        }
    }
    if(n>k){
        for(int i=k/2-1;i>=0;i--)q38_index_sink(a,i,k);
        for(int i=k;i<n;i++)if(q38_block_desc(a+i,a)<0){
            a[0]=a[i];
            q38_index_sink(a,0,k);
        }
    }
    qsort(a,n<k?n:k,sizeof(*a),q38_block_desc);
}
#endif
