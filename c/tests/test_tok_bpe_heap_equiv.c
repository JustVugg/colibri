/* #3378: tok.h's bpe_piece by a heap and the added-token scan by a first-byte index, against
 * verbatim copies of the code they replaced (old_*): the same ids, byte for byte, on random bytes,
 * random text over a small alphabet, concatenated vocabulary pieces, long runs of one character,
 * base64-like text, unicode, and text around (and across fragments of) the added tokens. Every
 * tokenizer fixture in the repo, and the merges ones again in tiktoken's rank-of-concatenation mode
 * (rankbpe). Then a benchmark print (no assertion) of a piece of 2k / 8k / 32k 'a', old and new.
 * Extra arguments: more tokenizer.json files; a real one makes the benchmark meaningful (the tiny
 * fixtures have no merge of "a a"). Run from c/. */
#define _GNU_SOURCE
#define TOK_NFC   /* as olmoe.c / mimo.c: the gpt2 and laya fixtures declare an NFC normalizer */
#include "../tok.h"
#include <time.h>

/* ---------- verbatim copies of tok.h at 5e609dfb (renamed old_*) ---------- */
static void old_bpe_piece(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a;
    /* stringa byte-level (concatenazione di byte2str): <=2 byte per byte di input */
    char *s=malloc(2*nb+1); int sl=0;
    for(int i=a;i<b;i++){ int bb=p[i]; memcpy(s+sl,T->byte2str[bb],T->byte2cp_len[bb]); sl+=T->byte2cp_len[bb]; }
    s[sl]=0;
    /* ignore_merges: se l'intero pezzo e' un token, emettilo diretto */
    int whole=hm_get(&T->vocab,s,sl);
    if(whole>=0){ if(*no<max) out[(*no)++]=whole; free(s); return; }
    /* simboli iniziali = codepoint della stringa byte-level */
    int *soff=malloc((sl+1)*sizeof(int)), *slen=malloc((sl+1)*sizeof(int)); int ns=0;
    for(int i=0;i<sl;){ uint32_t cp; int k=u8_next((const unsigned char*)s,sl,i,&cp);
        soff[ns]=i; slen[ns]=k; ns++; i+=k; }
    char *kbuf=malloc(2*sl+2);
    for(;;){
        int best=INT_MAX, bp=-1;
        for(int i=0;i+1<ns;i++){
            int ll=slen[i], rl=slen[i+1];
            int rk;
            if(T->rankbpe){                                /* tiktoken: rank of the CONCATENATION */
                rk=hm_get(&T->vocab,s+soff[i],ll+rl);      /* contigui in s */
            } else {
                memcpy(kbuf,s+soff[i],ll); kbuf[ll]=0; memcpy(kbuf+ll+1,s+soff[i+1],rl);
                rk=hm_get(&T->merges,kbuf,ll+1+rl);
            }
            if(rk>=0 && rk<best){ best=rk; bp=i; }
        }
        if(bp<0) break;
        slen[bp]=soff[bp+1]+slen[bp+1]-soff[bp];          /* fonde bp e bp+1 (contigui in s) */
        for(int j=bp+1;j<ns-1;j++){ soff[j]=soff[j+1]; slen[j]=slen[j+1]; }
        ns--;
    }
    for(int i=0;i<ns;i++){
        int id=hm_get(&T->vocab,s+soff[i],slen[i]);
        if(id>=0 && *no<max) out[(*no)++]=id;
    }
    free(s); free(soff); free(slen); free(kbuf);
}

static void old_spm_span(Tok *T, const char *text, int a, int b, int *out, int *no, int max){
    int cnt=0; for(int i=a;i<b;i++) cnt += text[i]==' ';
    int n=(b-a)+2*cnt; char *s=malloc((size_t)n+1);
    if(!s){ fprintf(stderr,"tok: OOM normalizing\n"); exit(1); }
    int o=0;
    for(int i=a;i<b;i++){ if(text[i]==' '){ s[o++]=(char)0xE2; s[o++]=(char)0x96; s[o++]=(char)0x81; } else s[o++]=text[i]; }
    int i=0;
    while(i<n){
        int hitpos=-1, hitlen=0, hitid=-1;
        for(int j=i;j<n && hitpos<0;j++)
            for(int k=0;k<T->nspn;k++){
                int sl=T->spn[k].len;
                if(sl>0 && j+sl<=n && !memcmp(s+j,T->spn[k].str,(size_t)sl)){ hitpos=j; hitlen=sl; hitid=T->spn[k].id; break; }
            }
        int end = hitpos<0 ? n : hitpos;
        spm_word(T,s+i,end-i,out,no,max);
        if(hitpos<0) break;
        if(*no<max) out[(*no)++]=hitid;
        i=hitpos+hitlen;
    }
    free(s);
}

static int old_tok_encode(Tok *T, const char *text, int len, int *out, int max){
    const unsigned char *p=(const unsigned char*)text; int no=0; int i=0;
    while(i<len){
        /* prossima occorrenza di un added-token a partire da >= i (match piu' lungo) */
        int hitpos=-1, hitlen=0, hitid=-1;
        for(int j=i;j<len && hitpos<0;j++){
            for(int k=0;k<T->nsp;k++){
                int sl=T->sp[k].len;
                if(sl>0 && j+sl<=len && !memcmp(p+j,T->sp[k].str,sl)){ hitpos=j; hitlen=sl; hitid=T->sp[k].id; break; }
            }
        }
        int chunk_end = (hitpos<0) ? len : hitpos;
        if(chunk_end>i){
            /* added tokens are matched on the raw bytes above (normalized:false);
             * only the ordinary span between them is normalized, as HF does */
            const unsigned char *s=p; int a=i, b=chunk_end; char *norm=NULL;
#ifdef TOK_NFC
            if(T->nfc){
                size_t nl=0;
                if(q38_nfc_normalize(text+i,(size_t)(chunk_end-i),&norm,&nl) || nl>(size_t)INT_MAX){
                    free(norm); fprintf(stderr,"tok_encode: NFC normalization failed\n"); exit(1);
                }
                s=(const unsigned char*)norm; a=0; b=(int)nl;
            }
#endif
            if(T->spm)        old_spm_span(T,(const char*)s,a,b,out,&no,max);
            else if(T->gpt2)  pretok_chunk_gpt2(T,s,a,b,out,&no,max);
            else if(T->deepseek) pretok_chunk_deepseek(T,s,a,b,out,&no,max);
            else if(T->kimi)  pretok_chunk_kimi(T,s,a,b,out,&no,max);
            else if(T->o200k) pretok_chunk_o200k(T,s,a,b,out,&no,max);
            else              pretok_chunk(T,s,a,b,out,&no,max);
            free(norm);
        }
        if(hitpos<0) break;
        if(no<max) out[no++]=hitid;
        i=hitpos+hitlen;
    }
    return no;
}

/* the old tok_encode's scan loop alone, for the synthetic added-token lists */
static int old_scan(const Special *sp, int nsp, const unsigned char *p, int i, int len, int *hl, int *hid){
    int hitpos=-1, hitlen=0, hitid=-1;
    for(int j=i;j<len && hitpos<0;j++){
        for(int k=0;k<nsp;k++){
            int sl=sp[k].len;
            if(sl>0 && j+sl<=len && !memcmp(p+j,sp[k].str,sl)){ hitpos=j; hitlen=sl; hitid=sp[k].id; break; }
        }
    }
    *hl=hitlen; *hid=hitid; return hitpos;
}

/* ---------- the comparisons ---------- */
static long g_samples, g_fail;
static uint64_t g_rng=0x9E3779B97F4A7C15ULL;
static uint32_t rnd(void){ g_rng^=g_rng<<13; g_rng^=g_rng>>7; g_rng^=g_rng<<17; return (uint32_t)(g_rng>>11); }
static int rndn(int n){ return n>0 ? (int)(rnd()%(uint32_t)n) : 0; }

static void report(const char *what, const char *name, const unsigned char *s, int n,
                   const int *x, int nx, const int *y, int ny){
    if(++g_fail>8) return;
    fprintf(stderr,"MISMATCH %s [%s] len=%d new(%d) old(%d)\n  text:",what,name,n,nx,ny);
    for(int i=0;i<n && i<64;i++) fprintf(stderr," %02x",s[i]);
    fprintf(stderr,"\n  new:"); for(int i=0;i<nx && i<32;i++) fprintf(stderr," %d",x[i]);
    fprintf(stderr,"\n  old:"); for(int i=0;i<ny && i<32;i++) fprintf(stderr," %d",y[i]);
    fprintf(stderr,"\n");
}

/* bpe_piece on [a, a+n) of a buffer with a random prefix, full output and a truncated one */
static void cmp_piece(Tok *T, const char *name, const unsigned char *s, int n){
    int pre=rndn(8); unsigned char *buf=malloc((size_t)n+pre+1);
    int cap=2*n+4, *x=malloc((size_t)cap*sizeof(int)), *y=malloc((size_t)cap*sizeof(int));
    if(!buf||!x||!y){ fprintf(stderr,"OOM\n"); exit(1); }
    for(int i=0;i<pre;i++) buf[i]=(unsigned char)rnd();
    memcpy(buf+pre,s,(size_t)n);
    for(int pass=0;pass<2;pass++){
        int max = pass ? 1+rndn(4) : cap, nx=0, ny=0;
        bpe_piece(T,buf,pre,pre+n,x,&nx,max); old_bpe_piece(T,buf,pre,pre+n,y,&ny,max);
        g_samples++;
        if(nx!=ny || memcmp(x,y,(size_t)nx*sizeof(int))) report("bpe_piece",name,s,n,x,nx,y,ny);
    }
    free(buf); free(x); free(y);
}
static void cmp_encode(Tok *T, const char *name, const unsigned char *s, int n){
    int cap=2*n+16, *x=malloc((size_t)cap*sizeof(int)), *y=malloc((size_t)cap*sizeof(int));
    if(!x||!y){ fprintf(stderr,"OOM\n"); exit(1); }
    int nx=tok_encode(T,(const char*)s,n,x,cap), ny=old_tok_encode(T,(const char*)s,n,y,cap);
    g_samples++;
    if(nx!=ny || memcmp(x,y,(size_t)nx*sizeof(int))) report("tok_encode",name,s,n,x,nx,y,ny);
    free(x); free(y);
}

/* ---------- text generators: append to b (cap bytes), return the new length ---------- */
static int put_cp(unsigned char *b, int n, int cap, uint32_t cp){
    char tmp[4]; int k=u8_put(tmp,cp); if(n+k>cap) return n; memcpy(b+n,tmp,(size_t)k); return n+k;
}
static int gen_bytes(unsigned char *b, int cap, int len){ int n=0; while(n<len && n<cap) b[n++]=(unsigned char)rnd(); return n; }
static int gen_alpha(unsigned char *b, int cap, int len){
    static const char al[]="aaabbbab  \n\t0123<|>.,'";
    int n=0; while(n<len && n<cap) b[n++]=(unsigned char)al[rndn((int)sizeof al-1)]; return n;
}
static int *g_ids, g_nids;   /* the tokenizer's ordinary (not added) ids */
static int gen_vocab(Tok *T, unsigned char *b, int cap, int len){
    int n=0; char tmp[256];
    while(n<len && g_nids>0){
        int id=g_ids[rndn(g_nids)];
        int k=tok_decode(T,&id,1,tmp,(int)sizeof tmp-1);
        if(n+k+1>cap) break;
        memcpy(b+n,tmp,(size_t)k); n+=k;
        if(rndn(4)==0) b[n++]=' ';
    }
    return n;
}
static int gen_run(unsigned char *b, int cap, int len, unsigned char c){ int n=0; while(n<len && n<cap) b[n++]=c; return n; }
static int gen_b64(unsigned char *b, int cap, int len){
    static const char al[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    int n=0; while(n<len && n<cap) b[n++]=(unsigned char)al[rndn(64)];
    for(int k=rndn(3);k>0 && n<cap;k--) b[n++]='=';
    return n;
}
static int gen_unicode(unsigned char *b, int cap, int ncp){
    static const uint32_t lo[]={0x61,0xC0,0x300,0x391,0x410,0x4E00,0xAC00,0x3040,0x1F600,0x20,0x2581};
    static const uint32_t hi[]={0x7A,0xFF,0x36F,0x3C9,0x44F,0x4E40,0xAC40,0x309F,0x1F64F,0x20,0x2581};
    int n=0;
    for(int i=0;i<ncp;i++){ int r=rndn((int)(sizeof lo/sizeof lo[0])); n=put_cp(b,n,cap,lo[r]+(uint32_t)rndn((int)(hi[r]-lo[r]+1))); }
    return n;
}
/* vocabulary text with the added tokens (raw and normalized) and fragments of them spliced in */
static int gen_special(Tok *T, unsigned char *b, int cap, int len){
    int n=0;
    while(n<len){
        int r=rndn(6); const Special *t=NULL;
        if(r<2 && T->nsp) t=&T->sp[rndn(T->nsp)];
        else if(r<3 && T->nspn) t=&T->spn[rndn(T->nspn)];
        if(t){
            int k = rndn(3)==0 ? rndn(t->len+1) : t->len;   /* a prefix fragment, or the whole token */
            if(n+k>cap) break;
            memcpy(b+n,t->str,(size_t)k); n+=k;
        } else {
            int m=gen_vocab(T,b+n,cap-n,1+rndn(12)); if(m==0) break; n+=m;
        }
    }
    return n;
}

static void run_tokenizer(Tok *T, const char *name, int reps){
    enum { CAP=8192 };
    static unsigned char b[CAP];
    long s0=g_samples;
    for(int r=0;r<reps;r++){
        int n;
        n=gen_bytes(b,CAP,rndn(48));            cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_alpha(b,CAP,rndn(200));           cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_vocab(T,b,CAP,rndn(300));         cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_unicode(b,CAP,rndn(80));          cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_special(T,b,CAP,rndn(300));       cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_b64(b,CAP,rndn(120));             cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        static const unsigned char runc[]={'a','b',' ','\n','0','=','<'};
        n=gen_run(b,CAP,1+rndn(64),runc[rndn((int)sizeof runc)]); cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
    }
    /* a few long ones: the old code is quadratic on them */
    for(int r=0;r<6;r++){
        int n;
        n=gen_b64(b,CAP,1500+rndn(1500));       cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_vocab(T,b,CAP,1500+rndn(1500));   cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
        n=gen_special(T,b,CAP,1500+rndn(1500)); cmp_encode(T,name,b,n);
        n=gen_run(b,CAP,500+rndn(1500),'a');    cmp_piece(T,name,b,n); cmp_encode(T,name,b,n);
    }
    printf("  %-48s %6ld samples\n",name,g_samples-s0);
}

/* the scan itself on synthetic added-token lists: many tokens sharing first bytes and prefixes,
 * duplicates of one content under two ids, an empty token */
static void run_scan(void){
    static const char al[]="<|ab";
    long s0=g_samples;
    for(int r=0;r<300;r++){
        int nsp=1+rndn(40); Special *sp=calloc((size_t)nsp,sizeof(Special)); char *pool=malloc((size_t)nsp*8);
        if(!sp||!pool){ fprintf(stderr,"OOM\n"); exit(1); }
        for(int k=0;k<nsp;k++){
            char *s=pool+k*8; int len=rndn(7);
            if(k>0 && rndn(5)==0){ memcpy(s,sp[k-1].str,8); len=sp[k-1].len; }   /* a duplicate content */
            else { for(int i=0;i<len;i++) s[i]=al[rndn(4)]; s[len]=0; }
            sp[k].str=s; sp[k].len=len; sp[k].id=1000+k;
        }
        qsort(sp,(size_t)nsp,sizeof(Special),cmp_sp_len);   /* as tok_load */
        int first[257]; int *idx=tk_added_index(sp,nsp,first);
        unsigned char text[256]; int n=rndn(256);
        for(int i=0;i<n;i++) text[i]=(unsigned char)"<|abc"[rndn(5)];
        for(int i=0;i<=n;i++){
            int hl0=0,id0=-1,hl1=0,id1=-1;
            int p0=old_scan(sp,nsp,text,i,n,&hl0,&id0), p1=tk_added_find(sp,first,idx,text,i,n,&hl1,&id1);
            g_samples++;
            if(p0!=p1 || (p0>=0 && (hl0!=hl1 || id0!=id1))){
                int x[3]={p1,hl1,id1}, y[3]={p0,hl0,id0}; report("added-token scan","synthetic",text,n,x,3,y,3);
            }
        }
        free(idx); free(sp); free(pool);
    }
    printf("  %-48s %6ld samples\n","synthetic added-token lists",g_samples-s0);
}

static void bench(Tok *T, const char *name){
    static const int ns[]={2000,8000,32000};
    printf("  benchmark [%s], a piece of n 'a':\n",name);
    for(int k=0;k<3;k++){
        int n=ns[k]; unsigned char *s=malloc((size_t)n);
        int *x=malloc((size_t)(2*n+4)*sizeof(int)), *y=malloc((size_t)(2*n+4)*sizeof(int));
        if(!s||!x||!y){ fprintf(stderr,"OOM\n"); exit(1); }
        memset(s,'a',(size_t)n);
        int nx=0, ny=0;
        clock_t t0=clock(); old_bpe_piece(T,s,0,n,y,&ny,2*n+4);
        clock_t t1=clock(); bpe_piece(T,s,0,n,x,&nx,2*n+4);
        clock_t t2=clock();
        int same = nx==ny && !memcmp(x,y,(size_t)nx*sizeof(int));
        clock_t t3=clock(); int ne=tok_encode(T,(const char*)s,n,x,2*n+4);
        clock_t t4=clock();
        printf("    n=%-6d old bpe_piece %8.4f s   new bpe_piece %8.4f s   new tok_encode %8.4f s   (%d ids, %s)\n",
               n,(double)(t1-t0)/CLOCKS_PER_SEC,(double)(t2-t1)/CLOCKS_PER_SEC,(double)(t4-t3)/CLOCKS_PER_SEC,ne,
               same ? "same ids" : "IDS DIFFER");
        g_samples++; if(!same) g_fail++;
        free(s); free(x); free(y);
    }
}

int main(int argc, char **argv){
    static const char *fixtures[]={
        "tests/tok_deepseek_tiny.json","tests/tok_tekken_tiny.json","tests/tok_gpt2_tiny.json",
        "tests/tok_o200k_tiny.json","tests/tok_kimi_tiny.json","tests/tok_spm_tiny.json",
        "laya_tiny/tokenizer/tokenizer.json","deepseek_v4_tiny/tokenizer.json",
    };
    const int nfix=(int)(sizeof fixtures/sizeof fixtures[0]);
    printf("test_tok_bpe_heap_equiv: new vs old (5e609dfb) bpe_piece / added-token scan\n");
    run_scan();
    for(int f=0;f<nfix+argc-1;f++){
        const char *path = f<nfix ? fixtures[f] : argv[f-nfix+1];
        int real = f>=nfix;
        Tok T; tok_load(&T,path);
        g_ids=malloc((size_t)T.n_ids*sizeof(int)); g_nids=0;
        if(!g_ids){ fprintf(stderr,"OOM\n"); return 1; }
        for(int id=0;id<T.n_ids;id++) if(T.id2str[id] && !T.id_added[id]) g_ids[g_nids++]=id;
        run_tokenizer(&T,path,real?150:400);
        if(!T.rankbpe && !T.spm){   /* the same vocabulary in tiktoken's mode */
            char nm[512]; snprintf(nm,sizeof nm,"%s (rankbpe)",path);
            T.rankbpe=1; run_tokenizer(&T,nm,real?60:200); T.rankbpe=0;
        }
        if(real || f==0) bench(&T,path);
        tok_free(&T); free(g_ids);
    }
    printf("test_tok_bpe_heap_equiv: %ld samples, %ld mismatches\n",g_samples,g_fail);
    return g_fail ? 1 : 0;
}
