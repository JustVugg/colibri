/* Qwen3.8-Flash-Next text inference in dependency-free C.
 *
 * The language model is 12 repetitions of three Gated DeltaNet layers and one
 * Qwen Sparse Attention (QSA) layer.  Four Gated-Residual streams replace the
 * usual scalar residual; layer 2 injects pageable hashed n-gram embeddings
 * (PLE), and every layer has a 512-way sparse MoE plus a shared expert.
 *
 * Resident tensors are loaded from the official multimodal checkpoint's text
 * namespace.  The MTP head's tensors are read only under Q38_MTP=1, which
 * turns on speculative decoding with it (qwen38_core.h).  Official
 * block-FP8 experts remain native in a bounded per-layer LRU; the 51B-parameter
 * PLE table remains on disk and only its sixteen 160-byte rows/token are read.
 *
 * Runtime: SNAP=<dir>, optional Q38_MAXT, Q38_EXPERT_PREFETCH=0 and
 * Q38_EXPERT_PARALLEL_READS=0 A/B controls, and argv
 * `qwen38 <cache/layer> <reserved> [ref.json]`.  The second positional remains
 * reserved so Colibri's common cache-aware launcher ABI stays stable.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>
#include <errno.h>
#include <time.h>
#include <stdarg.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Hard context ceiling: the model's max_position_embeddings. Every buffer that
 * scales with position (KV cache, attention score row) is allocated from max_t,
 * so this is a policy limit, not a buffer limit -- but it is ONE limit, named
 * once. It used to be the literal 8192 in two unrelated places: the size of a
 * stack array in attention() and the default of Q38_MAXT in serve_one(). They
 * agreed by luck, and raising Q38_MAXT moved the guard without moving the
 * buffer, so a longer prompt overran the stack instead of being refused.
 * Context costs 54 KB/token in KV/index state (12 QSA layers, f32) -- 128k is 6.75 GiB
 * -- which is why Q38_MAXT still defaults far below this. */
#define QWEN38_ATTN_MAX_CTX 1048576
#define QWEN38_DEFAULT_MAX_CTX 8192

/* Effective ceiling: Q38_MAXT if set and sane, the conservative default
 * otherwise; never above the hard limit. */
static int qwen38_max_ctx(void) {
    const char *e = getenv("Q38_MAXT");
    if (!e || !*e) return QWEN38_DEFAULT_MAX_CTX;
    char *end = NULL;
    errno = 0;
    long v = strtol(e, &end, 10);
    if (errno || end == e || *end || v < 1) return QWEN38_DEFAULT_MAX_CTX;
    return v > QWEN38_ATTN_MAX_CTX ? QWEN38_ATTN_MAX_CTX : (int)v;
}
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#include "cpu_check.h"   /* the processor runs what this build assumes, or it says so (#1979) */
#include "cli_args.h"
#include "st.h"
#include "omp_tune.h"
#include "qwen38_vision.h"
#include "json.h"   /* tokenizer.json parsing (reuse minimal parser) */
#include "tok_unicode.h"
#include "tok_unicode_o200k.h"
#include "qwen38_nfc.h"
#include "coli_env.h"
/* quant.h owns Colibri's authoritative E4M3 table.  This engine retains the
 * Qwen sibling's established dense kernels, so rename quant.h's two generic
 * helpers while including it; every format-specific symbol keeps its shared
 * name and implementation. */
#define matmul coli_quant_matmul
#define matmul_q coli_quant_matmul_q
#include "quant.h"
#undef matmul
#undef matmul_q
#include "route_trace.h"             /* shared ROUTE_TRACE + .coli_usage contract */
#include "serve_codec.h"             /* shared SUBMIT/STOP/CANCEL framing */
#include "pin_pool.h"                /* piu scatti annidati dello stato */
#include "argmax_first.h"            /* serve_sample's greedy pick */
/* ---------- tokenizer (optional, for human-readable output) ---------- */
static char **g_tok = NULL;   /* id -> piece string (strdup'd) */
static int    g_tok_n = 0;

static int hexnib(char c){
    if (c>='0'&&c<='9') return c-'0';
    if (c>='a'&&c<='f') return c-'a'+10;
    if (c>='A'&&c<='F') return c-'A'+10;
    return 0;
}

/* ===== text -> ids : BPE encoder (mirrors HF/Qwen tokenizer.json) =====
 * Builds piece->id (reverse vocab) + pair->rank (merges) maps, plus the
 * GPT-2 byte-to-unicode mapping. Encode = special-token split + GPT-2 regex
 * pre-tokenize + per-piece ByteLevel map + BPE merges. */
typedef struct { char **keys; int *vals; uint8_t *used; size_t cap; } SMap;
static unsigned shash(const char *s){ unsigned h=2166136261u; while(*s){ h^=(unsigned char)*s++; h*=16777619u; } return h; }
static int smap_init(SMap *m,size_t cap){
    if(!m||cap<2||(cap&(cap-1))||cap>SIZE_MAX/sizeof(char*)||
       cap>SIZE_MAX/sizeof(int))return -1;
    memset(m,0,sizeof(*m));m->cap=cap;
    m->keys=(char**)calloc(cap,sizeof(char*));
    m->vals=(int*)malloc(cap*sizeof(int));
    m->used=(uint8_t*)calloc(cap,sizeof(uint8_t));
    if(!m->keys||!m->vals||!m->used){free(m->keys);free(m->vals);free(m->used);memset(m,0,sizeof(*m));return -1;}
    return 0;
}
static int smap_init_entries(SMap *m,size_t entries){
    if(entries>SIZE_MAX/2u)return -1;
    size_t need=entries*2u,cap=2u;
    while(cap<need){if(cap>SIZE_MAX/2u)return -1;cap*=2u;}
    return smap_init(m,cap);
}
static int smap_put(SMap *m,const char *k,int v){
    if(!m||!m->cap||!k)return -1;
    size_t h=(size_t)shash(k)&(m->cap-1u);
    for(size_t probes=0;probes<m->cap;probes++,h=(h+1u)&(m->cap-1u)){
        if(!m->used[h]){m->used[h]=1;m->keys[h]=(char*)k;m->vals[h]=v;return 0;}
        if(m->keys[h]&&!strcmp(m->keys[h],k)){m->vals[h]=v;return 0;}
    }
    return -1;
}
static int smap_get(const SMap *m,const char *k){
    if(!m||!m->cap||!k)return -1;
    size_t h=(size_t)shash(k)&(m->cap-1u);
    for(size_t probes=0;probes<m->cap&&m->used[h];probes++,h=(h+1u)&(m->cap-1u))
        if(m->keys[h]&&!strcmp(m->keys[h],k))return m->vals[h];
    return -1;
}

static SMap  g_rev;                 /* piece string -> id (encode) */
static SMap  g_merge;               /* "a\x1F b" pair -> rank (encode) */
static char  byte_sym_utf8[256][8]; /* byte -> UTF-8 of mapped codepoint */
static short g_unmap[512];          /* mapped codepoint -> original byte (-1 = unused) */
static int   g_nspecial = 0;
static char **g_sp_str = NULL; static int *g_sp_id = NULL; static int *g_sp_len = NULL;
static int g_tok_nfc = 0;
static int g_tok_ignore_merges = 0;

static void free_tokenizer(void){
    for(int i=0;i<g_tok_n;i++) free(g_tok ? g_tok[i] : NULL);
    free(g_tok); g_tok=NULL; g_tok_n=0;
    free(g_rev.keys); free(g_rev.vals); free(g_rev.used); memset(&g_rev,0,sizeof g_rev);
    if(g_merge.keys) for(size_t i=0;i<g_merge.cap;i++)
        if(g_merge.used && g_merge.used[i]) free(g_merge.keys[i]);
    free(g_merge.keys); free(g_merge.vals); free(g_merge.used); memset(&g_merge,0,sizeof g_merge);
    for(int i=0;i<g_nspecial;i++) free(g_sp_str ? g_sp_str[i] : NULL);
    free(g_sp_str); free(g_sp_id); free(g_sp_len);
    g_sp_str=NULL; g_sp_id=NULL; g_sp_len=NULL; g_nspecial=0; g_tok_nfc=0; g_tok_ignore_merges=0;
}

static const char *jstr(jval *o,const char *k){ jval *v=json_get(o,k); return (v&&v->t==J_STR)?v->str:NULL; }
static double jnum(jval *o,const char *k){ jval *v=json_get(o,k); return (v&&v->t==J_NUM)?v->num:0; }

enum { U_W=0, U_L=1, U_M=2, U_N=3, U_P=4, U_O=5 };
static int uclass(unsigned cp){
    if(is_S(cp))return U_W;
    if(is_L(cp))return U_L;
    if(is_X(cp))return U_M; /* uni_X minus uni_L is exactly Unicode Mark. */
    if(is_N(cp))return U_N;
    return U_P;             /* every remaining category is regex punctuation. */
}
static int utf8_decode(const char *s,int i,int n,int *adv){
    if(!s||i<0||i>=n){if(adv)*adv=0;return 0xfffd;}
    unsigned char c=(unsigned char)s[i]; int cp,a;
    if(c<0x80){cp=c;a=1;}
    else if((c>>5)==6){cp=c&0x1F;a=2;}
    else if((c>>4)==14){cp=c&0x0F;a=3;}
    else if((c>>3)==30){cp=c&0x07;a=4;}
    else {cp=c;a=1;}
    for(int k=1;k<a;k++){
        if(i+k>=n||((unsigned char)s[i+k]&0xC0)!=0x80){if(adv)*adv=1;return c;}
        cp=(cp<<6)|((unsigned char)s[i+k]&0x3F);
    }
    if(adv)*adv=a; return cp;
}
static int utf8_adv(const char *s,int i,int n){ int a; utf8_decode(s,i,n,&a); return a?a:1; }

static void build_byte_sym(void){
    for(int i=0;i<512;i++) g_unmap[i]=-1;
    int bs[256]; for(int b=0;b<256;b++) bs[b]=0;
    for(int b=33;b<=126;b++) bs[b]=1;
    for(int b=161;b<=172;b++) bs[b]=1;
    for(int b=174;b<=255;b++) bs[b]=1;
    int cn=0;
    for(int b=0;b<256;b++){
        int cp = bs[b]?b:(256+cn); if(!bs[b]) cn++;
        int k=0; unsigned c=(unsigned)cp;
        if(c<0x80) byte_sym_utf8[b][k++]=(char)c;
        else if(c<0x800){ byte_sym_utf8[b][k++]=0xC0|(c>>6); byte_sym_utf8[b][k++]=0x80|(c&0x3F); }
        else { byte_sym_utf8[b][k++]=0xE0|(c>>12); byte_sym_utf8[b][k++]=0x80|((c>>6)&0x3F); byte_sym_utf8[b][k++]=0x80|(c&0x3F); }
        byte_sym_utf8[b][k]=0;
        g_unmap[cp]=(short)b;   /* reverse: mapped codepoint -> original byte */
    }
}
static void q38_encode_oom(void){fprintf(stderr,"[enc] out of memory\n");exit(1);}
static void *q38_encode_malloc(size_t bytes){
    void *result=malloc(bytes);if(!result)q38_encode_oom();return result;
}
static void *q38_encode_realloc(void *allocation,size_t bytes){
    void *result=realloc(allocation,bytes);if(!result)q38_encode_oom();return result;
}
static void push_id(int **ids,int *n,int *cap,int v){
    if(!ids||!n||!cap||*n<0||*cap<1||*n>*cap){
        fprintf(stderr,"[enc] invalid token buffer state\n");exit(1);
    }
    if(*n==*cap){
        if(*cap>INT_MAX/2||(size_t)(*cap*2)>SIZE_MAX/sizeof(int))q38_encode_oom();
        *cap*=2;*ids=(int*)q38_encode_realloc(*ids,(size_t)*cap*sizeof(int));
    }
    (*ids)[(*n)++]=v;
}

static int try_special(const char *s,int i,int n,int *id_out){
    int best_len=0,best_id=-1;
    for(int k=0;k<g_nspecial;k++){
        int L=g_sp_len[k]; if(L<=0||i+L>n) continue;
        if(memcmp(s+i,g_sp_str[k],L)==0){ if(L>best_len){best_len=L;best_id=g_sp_id[k];} }
    }
    *id_out=best_id; return best_len;
}
/* Pre-tokenize splitter, mirrors the HF/Qwen regex alternation:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
 *   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * Returns the byte index just past the piece starting at i. */
static int pretok_end(const char *s,int i,int n){
    if (s[i]=='\''){
        const char *cands[]={"ll","ve","re","s","t","m","d"}; int clen[]={2,2,2,1,1,1,1};
        int best=0;
        for(int c=0;c<7;c++){ int L=clen[c]; if(i+1+L>n) continue; int ok=1; for(int k=0;k<L;k++){ char a=(char)tolower((unsigned char)s[i+1+k]); if(a!=cands[c][k]){ok=0;break;} } if(ok&&L>best)best=L; }
        if(best>0) return i+1+best;
    }
    int adv; unsigned c0=utf8_decode(s,i,n,&adv);
    { /* rule2: optional non-(cr/lf/letter/number) prefix then letter/mark run */
        int k=i; unsigned c=c0; int prefix=0;
        if(k<n && c!='\r'&&c!='\n'&&uclass(c)!=U_L&&uclass(c)!=U_N&&k+adv<n){
            int a2; unsigned c1=utf8_decode(s,k+adv,n,&a2);
            if(uclass(c1)==U_L||uclass(c1)==U_M){ prefix=1; k+=adv; }
        }
        if(prefix || uclass(c)==U_L || uclass(c)==U_M){
            while(k<n){ int a; unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)==U_L||uclass(cc)==U_M) k+=a; else break; }
            return k;
        }
    }
    if(uclass(c0)==U_N) return i+adv;
    { /* rule4: optional space + punctuation run (+ trailing newlines) */
        int k=i;
        if(s[i]==' '&&i+1<n){ int a1; unsigned c1=utf8_decode(s,i+1,n,&a1); if(uclass(c1)!=U_W&&uclass(c1)!=U_L&&uclass(c1)!=U_N&&c1!='\r'&&c1!='\n'){ k=i+1; while(k<n){int a;unsigned cc=utf8_decode(s,k,n,&a); if(uclass(cc)!=U_W&&uclass(cc)!=U_L&&uclass(cc)!=U_N&&cc!='\r'&&cc!='\n')k+=a; else break;} while(k<n&&(s[k]=='\r'||s[k]=='\n'))k++; return k; } }
        if(uclass(c0)!=U_W&&uclass(c0)!=U_L&&uclass(c0)!=U_N&&c0!='\r'&&c0!='\n'){ int k2=i; while(k2<n){int a;unsigned cc=utf8_decode(s,k2,n,&a); if(uclass(cc)!=U_W&&uclass(cc)!=U_L&&uclass(cc)!=U_N&&cc!='\r'&&cc!='\n')k2+=a; else break;} while(k2<n&&(s[k2]=='\r'||s[k2]=='\n'))k2++; return k2; }
    }
    if(uclass(c0)==U_W){
        int k=i,last=i,last_newline_end=-1,count=0;
        while(k<n){
            int a;unsigned cc=utf8_decode(s,k,n,&a);if(uclass(cc)!=U_W)break;
            last=k;if(cc=='\r'||cc=='\n')last_newline_end=k+a;k+=a;count++;
        }
        /* `\s*[\r\n]+` ends at the final newline, leaving any following
         * indentation for the next regex match.  Without a newline,
         * `\s+(?!\S)` leaves the final whitespace character available as the
         * optional prefix of the following word/punctuation match. */
        if(last_newline_end>=0)return last_newline_end;
        if(k<n&&count>1)return last;
        return k;
    }
    return i+adv;
}
#ifdef QWEN38_TEST_TOKENIZER
static uint64_t g_bpe_pair_checks;
#define Q38_BPE_PAIR_CHECK() (g_bpe_pair_checks++)
#else
#define Q38_BPE_PAIR_CHECK() ((void)0)
#endif

static int bpe_pair_rank(const char *left,const char *right){
    size_t left_length=strlen(left),right_length=strlen(right);
    if(right_length>SIZE_MAX-2u||left_length>SIZE_MAX-right_length-2u)
        q38_encode_oom();
    size_t key_length=left_length+right_length+2u;
    char *key=(char*)q38_encode_malloc(key_length);
    memcpy(key,left,left_length);key[left_length]=0x1f;
    memcpy(key+left_length+1u,right,right_length+1u);
    Q38_BPE_PAIR_CHECK();int rank=smap_get(&g_merge,key);free(key);return rank;
}

static char *bpe_join(const char *left,const char *right){
    size_t left_length=strlen(left),right_length=strlen(right);
    if(right_length>SIZE_MAX-1u||left_length>SIZE_MAX-right_length-1u)
        q38_encode_oom();
    char *joined=(char*)q38_encode_malloc(left_length+right_length+1u);
    memcpy(joined,left,left_length);memcpy(joined+left_length,right,right_length+1u);
    return joined;
}

static void bpe_piece(const char *piece,int len,int **ids,int *n,int *cap){
    if(len<=0)return;
    if(g_tok_ignore_merges){
        size_t total=0;
        for(int b=0;b<len;b++) total+=strlen(byte_sym_utf8[(unsigned char)piece[b]]);
        char *whole=(char*)q38_encode_malloc(total+1u);
        size_t pos=0;
        for(int b=0;b<len;b++){
            const char *sym=byte_sym_utf8[(unsigned char)piece[b]];
            size_t sl=strlen(sym); memcpy(whole+pos,sym,sl); pos+=sl;
        }
        whole[pos]='\0';
        int id=smap_get(&g_rev,whole);
        free(whole);
        if(id>=0){ push_id(ids,n,cap,id); return; }
    }
    int sc=0,scap=16;
    char **syms=(char**)q38_encode_malloc((size_t)scap*sizeof(char*));
    for(int b=0;b<len;b++){
        const char *sym=byte_sym_utf8[(unsigned char)piece[b]];
        size_t sl=strlen(sym);char *d=(char*)q38_encode_malloc(sl+1u);
        memcpy(d,sym,sl+1u);
        if(sc==scap){
            if(scap>INT_MAX/2||(size_t)(scap*2)>SIZE_MAX/sizeof(char*))q38_encode_oom();
            scap*=2;syms=(char**)q38_encode_realloc(
                syms,(size_t)scap*sizeof(char*));
        }
        syms[sc++]=d;
    }
    while(sc>1){
        int best=-1;
        for(int k=0;k<sc-1;k++){
            int rank=bpe_pair_rank(syms[k],syms[k+1]);
            if(rank>=0&&(best<0||rank<best))best=rank;
        }
        if(best<0)break;
        /* GPT-2/Qwen BPE merges every non-overlapping occurrence of the
         * selected pair before ranks are recomputed. Besides matching the
         * reference algorithm, this keeps a long run of rank-zero pairs from
         * rescanning almost the entire request once per merge. */
        int read=0,write=0;
        while(read<sc){
            if(read+1<sc&&bpe_pair_rank(syms[read],syms[read+1])==best){
                char *joined=bpe_join(syms[read],syms[read+1]);
                free(syms[read]);free(syms[read+1]);syms[write++]=joined;read+=2;
            }else syms[write++]=syms[read++];
        }
        sc=write;
    }
    for(int k=0;k<sc;k++){ int id=smap_get(&g_rev,syms[k]); if(id<0) id=0; push_id(ids,n,cap,id); free(syms[k]); }
    free(syms);
}
static int next_special(const char *text,int from,int length){
    for(int at=from;at<length;at++){
        int unused; if(try_special(text,at,length,&unused)>0)return at;
    }
    return length;
}

static void encode_ordinary(const char *text,int length,
                            int **ids,int *count,int *capacity){
    for(int at=0;at<length;){
        int end=pretok_end(text,at,length);
        if(end<=at)end=at+utf8_adv(text,at,length);
        if(end>length)end=length;
        bpe_piece(text+at,end-at,ids,count,capacity);
        at=end;
    }
}

static void encode_text_n(const char *text,size_t text_length,
                          int **out_ids,int *out_n){
    if(!out_ids||!out_n||(text_length&&!text)||text_length>(size_t)INT_MAX){
        fprintf(stderr,"[enc] invalid or oversized input\n");exit(1);
    }
    int cap=1024,n=0;int *ids=(int*)malloc((size_t)cap*sizeof(int));
    if(!ids){fprintf(stderr,"[enc] out of memory\n");exit(1);}
    int length=(int)text_length;
    for(int at=0;at<length;){
        int sid,L=try_special(text,at,length,&sid);
        if(L>0){push_id(&ids,&n,&cap,sid);at+=L;continue;}
        /* Added tokens have normalized=false in the official tokenizer. Match
         * them against the original bytes, then normalize only the ordinary
         * span before regex pre-tokenization. */
        int limit=next_special(text,at+1,length);
        char *normalized=NULL;size_t normalized_length=0;
        if(g_tok_nfc){
            if(q38_nfc_normalize(text+at,(size_t)(limit-at),
                                 &normalized,&normalized_length)||
               normalized_length>(size_t)INT_MAX){
                free(normalized);free(ids);fprintf(stderr,"[enc] NFC normalization failed\n");exit(1);
            }
        }else{
            normalized=(char*)malloc((size_t)(limit-at)+1u);
            if(!normalized){free(ids);fprintf(stderr,"[enc] out of memory\n");exit(1);}
            memcpy(normalized,text+at,(size_t)(limit-at));
            normalized_length=(size_t)(limit-at);normalized[normalized_length]='\0';
        }
        encode_ordinary(normalized,(int)normalized_length,&ids,&n,&cap);
        free(normalized);at=limit;
    }
    *out_ids=ids;*out_n=n;
}

static void encode_text(const char *text,int **out_ids,int *out_n){
    encode_text_n(text,strlen(text),out_ids,out_n);
}

/* Load Qwen tokenizer.json and build the id/piece and BPE merge tables. Every
 * post-publication error clears the complete global state, and callers receive
 * an explicit status instead of guessing success from a partially filled
 * pointer table. */
static int load_tokenizer(const char *path){
    FILE *file=NULL;char *buffer=NULL,*arena=NULL;jval *root=NULL;
    int result=-1;
    free_tokenizer();
    file=fopen(path,"rb");
    if(!file){fprintf(stderr,"[tok] cannot open %s\n",path);goto cleanup;}
    if(fseek(file,0,SEEK_END)){fprintf(stderr,"[tok] cannot seek %s\n",path);goto cleanup;}
    long file_size=ftell(file);
    if(file_size<0||file_size>(256L<<20)||fseek(file,0,SEEK_SET)){
        fprintf(stderr,"[tok] invalid or oversized tokenizer %s\n",path);goto cleanup;
    }
    buffer=(char*)malloc((size_t)file_size+1u);
    if(!buffer||fread(buffer,1,(size_t)file_size,file)!=(size_t)file_size){
        fprintf(stderr,"[tok] cannot read %s\n",path);goto cleanup;
    }
    buffer[file_size]='\0';root=json_parse(buffer,&arena);
    if(!root||root->t!=J_OBJ){
        fprintf(stderr,"[tok] invalid tokenizer JSON in %s\n",path);goto cleanup;
    }
    jval *model=json_get(root,"model");if(!model)model=root;
    if(model->t!=J_OBJ){
        fprintf(stderr,"[tok] invalid model object in %s\n",path);goto cleanup;
    }
    jval *vocab=json_get(model,"vocab");if(!vocab)vocab=json_get(model,"tokens");
    if(!vocab||(vocab->t!=J_OBJ&&vocab->t!=J_ARR)||vocab->len<1){
        fprintf(stderr,"[tok] no valid model.vocab/tokens in %s\n",path);goto cleanup;
    }
    int max_id=0;
    if(vocab->t==J_OBJ){
        for(int index=0;index<vocab->len;index++){
            jval *value=vocab->kids[index];
            if(!value||value->t!=J_NUM||!isfinite(value->num)||value->num<0||
               value->num>10000000||floor(value->num)!=value->num){
                fprintf(stderr,"[tok] invalid vocabulary id in %s\n",path);goto cleanup;
            }
            int id=(int)value->num;if(id>max_id)max_id=id;
        }
    }else{
        if(vocab->len>10000001){
            fprintf(stderr,"[tok] vocabulary is too large in %s\n",path);goto cleanup;
        }
        max_id=vocab->len-1;
    }
    g_tok=(char**)calloc((size_t)max_id+1u,sizeof(char*));g_tok_n=max_id+1;
    if(!g_tok){fprintf(stderr,"[tok] OOM loading %s\n",path);goto cleanup;}
    if(vocab->t==J_OBJ){
        for(int index=0;index<vocab->len;index++){
            int id=(int)vocab->kids[index]->num;
            if(g_tok[id]){
                fprintf(stderr,"[tok] duplicate vocabulary id in %s\n",path);goto cleanup;
            }
            g_tok[id]=strdup(vocab->keys[index]);
            if(!g_tok[id]){fprintf(stderr,"[tok] OOM loading %s\n",path);goto cleanup;}
        }
    }else{
        for(int index=0;index<vocab->len;index++){
            jval *value=vocab->kids[index];
            if(!value||value->t!=J_STR){
                fprintf(stderr,"[tok] invalid vocabulary token in %s\n",path);goto cleanup;
            }
            g_tok[index]=strdup(value->str);
            if(!g_tok[index]){fprintf(stderr,"[tok] OOM loading %s\n",path);goto cleanup;}
        }
    }

    jval *normalizer=json_get(root,"normalizer");
    if(normalizer&&normalizer->t!=J_NULL){
        const char *kind=normalizer->t==J_OBJ?jstr(normalizer,"type"):NULL;
        if(!kind||strcmp(kind,"NFC")){
            fprintf(stderr,"[tok] unsupported tokenizer normalizer in %s\n",path);goto cleanup;
        }
        g_tok_nfc=1;
    }
    jval *ignore_merges=json_get(model,"ignore_merges");
    if(ignore_merges&&ignore_merges->t==J_BOOL) g_tok_ignore_merges=ignore_merges->boolean?1:0;
    if(smap_init_entries(&g_rev,(size_t)vocab->len)){
        fprintf(stderr,"[tok] OOM sizing vocabulary map for %s\n",path);goto cleanup;
    }
    for(int id=0;id<g_tok_n;id++)if(g_tok[id]&&smap_put(&g_rev,g_tok[id],id)){
        fprintf(stderr,"[tok] vocabulary map is full in %s\n",path);goto cleanup;
    }

    jval *merges=json_get(model,"merges");
    if(merges&&merges->t!=J_ARR){
        fprintf(stderr,"[tok] invalid merge list in %s\n",path);goto cleanup;
    }
    size_t merge_entries=merges?(size_t)merges->len:0u;
    if(smap_init_entries(&g_merge,merge_entries)){
        fprintf(stderr,"[tok] OOM sizing merge map for %s\n",path);goto cleanup;
    }
    if(merges)for(int rank=0;rank<merges->len;rank++){
        jval *entry=merges->kids[rank];
        const char *encoded=entry&&entry->t==J_STR?entry->str:NULL;
        const char *space=encoded?strchr(encoded,' '):NULL;
        if(!space||space==encoded||!space[1]){
            fprintf(stderr,"[tok] invalid merge entry in %s\n",path);goto cleanup;
        }
        size_t left_length=(size_t)(space-encoded),right_length=strlen(space+1);
        if(right_length>SIZE_MAX-2u||left_length>SIZE_MAX-right_length-2u){
            fprintf(stderr,"[tok] oversized merge entry in %s\n",path);goto cleanup;
        }
        size_t key_length=left_length+right_length+2u;
        char *key=(char*)malloc(key_length);
        if(!key){fprintf(stderr,"[tok] OOM loading merges from %s\n",path);goto cleanup;}
        memcpy(key,encoded,left_length);key[left_length]=0x1f;
        memcpy(key+left_length+1u,space+1,right_length+1u);
        if(smap_get(&g_merge,key)>=0){free(key);continue;} /* first rank wins */
        if(smap_put(&g_merge,key,rank)){
            free(key);fprintf(stderr,"[tok] merge map is full in %s\n",path);goto cleanup;
        }
    }

    jval *added=json_get(root,"added_tokens");
    if(added&&added->t!=J_ARR){
        fprintf(stderr,"[tok] invalid added-token list in %s\n",path);goto cleanup;
    }
    if(added){
        int added_max=g_tok_n-1;
        for(int index=0;index<added->len;index++){
            jval *token=added->kids[index];
            jval *id_value=token&&token->t==J_OBJ?json_get(token,"id"):NULL;
            const char *content=token&&token->t==J_OBJ?jstr(token,"content"):NULL;
            if(!id_value||id_value->t!=J_NUM||!isfinite(id_value->num)||
               id_value->num<0||id_value->num>10000000||
               floor(id_value->num)!=id_value->num||!content||
               strlen(content)>(size_t)INT_MAX){
                fprintf(stderr,"[tok] invalid added token in %s\n",path);goto cleanup;
            }
            if((int)id_value->num>added_max)added_max=(int)id_value->num;
        }
        if(added_max>=g_tok_n){
            char **grown=(char**)realloc(
                g_tok,((size_t)added_max+1u)*sizeof(char*));
            if(!grown){
                fprintf(stderr,"[tok] OOM loading added tokens from %s\n",path);goto cleanup;
            }
            memset(grown+g_tok_n,0,(size_t)(added_max+1-g_tok_n)*sizeof(char*));
            g_tok=grown;g_tok_n=added_max+1;
        }
        g_nspecial=added->len;
        if(g_nspecial&&((size_t)g_nspecial>SIZE_MAX/sizeof(char*)||
                         (size_t)g_nspecial>SIZE_MAX/sizeof(int))){
            fprintf(stderr,"[tok] too many added tokens in %s\n",path);goto cleanup;
        }
        g_sp_str=(char**)calloc((size_t)g_nspecial,sizeof(char*));
        g_sp_id=(int*)malloc((size_t)g_nspecial*sizeof(int));
        g_sp_len=(int*)malloc((size_t)g_nspecial*sizeof(int));
        if(g_nspecial&&(!g_sp_str||!g_sp_id||!g_sp_len)){
            fprintf(stderr,"[tok] OOM loading added tokens from %s\n",path);goto cleanup;
        }
        for(int index=0;index<added->len;index++){
            jval *token=added->kids[index];const char *content=jstr(token,"content");
            g_sp_str[index]=strdup(content);g_sp_id[index]=(int)jnum(token,"id");
            if(!g_sp_str[index]){
                fprintf(stderr,"[tok] OOM loading added tokens from %s\n",path);goto cleanup;
            }
            g_sp_len[index]=(int)strlen(g_sp_str[index]);
            if(g_tok[g_sp_id[index]]&&strcmp(g_tok[g_sp_id[index]],content)){
                fprintf(stderr,"[tok] added token id conflicts with vocabulary in %s\n",
                        path);goto cleanup;
            }else if(!g_tok[g_sp_id[index]]){
                g_tok[g_sp_id[index]]=strdup(content);
                if(!g_tok[g_sp_id[index]]){
                    fprintf(stderr,"[tok] OOM loading added tokens from %s\n",path);goto cleanup;
                }
            }
        }
    }
    build_byte_sym();result=0;
    fprintf(stderr,"[tok] loaded %d base pieces + %d added tokens (max id %d) from %s\n",
            vocab->len,g_nspecial,g_tok_n-1,path);
cleanup:
    if(file)fclose(file);json_free(root);free(buffer);free(arena);
    if(result)free_tokenizer();
    return result;
}

/* Load tokenizer.json from a checkpoint directory, falling back to
 * tokenizer-compat/tokenizer.json (used by Qwen4-35B-A3B). */
static int load_tokenizer_from_dir(const char *dir){
    static const char *const rels[]={"tokenizer.json","tokenizer-compat/tokenizer.json"};
    char path[4096];
    for(size_t i=0;i<sizeof(rels)/sizeof(rels[0]);i++){
        int n=snprintf(path,sizeof path,"%s/%s",dir,rels[i]);
        if(n<0||(size_t)n>=sizeof path) continue;
        FILE *probe=fopen(path,"rb");
        if(!probe) continue;
        fclose(probe);
        return load_tokenizer(path);
    }
    int n=snprintf(path,sizeof path,"%s/tokenizer.json",dir);
    if(n<0||(size_t)n>=sizeof path) return -1;
    return load_tokenizer(path);
}

/* Decode token ids to text using g_tok, writing to stdout. Handles Qwen's
 * byte-representation markers (Ġ=space, Ċ=newline, ▁=space) and <0xXX> byte
 * fallback. Only active when a tokenizer was loaded. */
/* ---- streaming / incremental decode support ---- */
static int    g_stream = 0;            /* 1 = emit tokens as they are generated */
static unsigned char g_sbuf[16];       /* carries a partial UTF-8 char across tokens */
static int    g_sbn = 0;

/* ---- OpenAI-compatible output + timing ---- */
static int    g_openai = 0;            /* 1 = emit OpenAI Chat Completions format (SSE/JSON) */
static double g_gen_t0 = 0;            /* generate() start (monotonic seconds) */
static double g_ttft   = -1;           /* time to first token (s); -1 = unset */
static long   g_oa_created = 0;        /* unix timestamp for OpenAI "created" */
static char   g_oa_id[64];             /* OpenAI-style id, e.g. chatcmpl-... */
static char   g_model[128] = "qwen3.8-flash-next-colibri";
static double now_s(void);   /* forward decl; defined later near model code */
static int q38_completion_nonce(double monotonic_seconds){
    if(!isfinite(monotonic_seconds)||monotonic_seconds<0.0)return 0;
    double within_ten=fmod(monotonic_seconds,10.0);
    return (int)(within_ten*1000.0)%10000;
}
/* Decode throughput is reciprocal TPOT: prefill produces token one, so N
 * completion tokens contain exactly N-1 measured decode intervals. */
static double q38_decode_rate(int generated,double decode_seconds){
    return generated>1&&isfinite(decode_seconds)&&decode_seconds>1e-6?
           (double)(generated-1)/decode_seconds:0.0;
}

/* Output sink for server mode: when g_sock_out >= 0, SSE/JSON bytes are routed
 * to the live socket via g_sock_send instead of stdout. Lets qwen38_serve.c
 * reuse all emit logic without any change to the CLI path. */
static long long g_sock_out = -1;
static void (*g_sock_send)(long long fd, const char *buf, int n) = NULL;
static char g_q38_usage[2100];        /* <snap>/.coli_usage, or COLI_USAGE */

/* JSON-escape a byte string into out (no surrounding quotes). Returns length,
 * or -1 without emitting a partial string when the destination is too small. */
static int json_escape(const unsigned char *s, int n, char *out, int outsz){
    if(n<0||outsz<1||!out||(n&& !s))return -1;
    int o = 0;
    for (int i=0;i<n;i++){
        unsigned char c = s[i];
        int need=c<0x20?((c=='\n'||c=='\r'||c=='\t'||c=='\b'||c=='\f')?2:6):
                 ((c=='"'||c=='\\')?2:1);
        if(o>outsz-1-need)return -1;
        if(c=='"'||c=='\\'){out[o++]='\\';out[o++]=(char)c;}
        else if(c=='\n'){out[o++]='\\';out[o++]='n';}
        else if(c=='\r'){out[o++]='\\';out[o++]='r';}
        else if(c=='\t'){out[o++]='\\';out[o++]='t';}
        else if(c=='\b'){out[o++]='\\';out[o++]='b';}
        else if(c=='\f'){out[o++]='\\';out[o++]='f';}
        else if(c<0x20){snprintf(out+o,(size_t)(outsz-o),"\\u%04x",c);o+=6;}
        else out[o++]=(char)c;
    }
    out[o] = 0;
    return o;
}

static char *json_escape_alloc(const unsigned char *s,size_t n){
    if(n>(SIZE_MAX-1u)/6u||n>((size_t)INT_MAX-1u)/6u)return NULL;
    size_t cap=n*6u+1u;char *out=(char*)malloc(cap);
    if(!out||json_escape(s,(int)n,out,(int)cap)<0){free(out);return NULL;}
    return out;
}

static char *q38_format_alloc(const char *format,...){
    va_list args,copy;va_start(args,format);va_copy(copy,args);
    int needed=vsnprintf(NULL,0,format,args);va_end(args);
    if(needed<0||(size_t)needed==SIZE_MAX){va_end(copy);return NULL;}
    char *out=(char*)malloc((size_t)needed+1u);
    if(!out||vsnprintf(out,(size_t)needed+1u,format,copy)!=needed){free(out);out=NULL;}
    va_end(copy);return out;
}

static int utf8_emit(const unsigned char *bytes,int count,
                     unsigned char *out,int outcap,int *outn){
    if(count<0||*outn<0||*outn>outcap||count>outcap-*outn)return -1;
    if(count)memcpy(out+*outn,bytes,(size_t)count);*outn+=count;return 0;
}

/* Incrementally validate decoded token bytes as UTF-8. Hugging Face's
 * ByteLevel decoder uses replacement semantics for arbitrary byte tokens, so
 * malformed maximal subparts become U+FFFD instead of leaking invalid bytes
 * into JSON/SSE. A valid scalar may remain split across token boundaries. */
static int utf8_drain(unsigned char *buf,int *bn,const unsigned char *b,int n,
                      unsigned char *out,int outcap,int *outn){
    if(!buf||!bn||*bn<0||*bn>3||n<0||(n&&!b)||outcap<0||(outcap&&!out)||!outn)return -1;
    static const unsigned char replacement[3]={0xef,0xbf,0xbd};*outn=0;
    for(int k=0;k<n;k++){
        unsigned char current=b[k];int pending=1;
        while(pending){
            if(!*bn){
                if(current<0x80){if(utf8_emit(&current,1,out,outcap,outn))return -1;}
                else if((current>=0xc2&&current<=0xdf)||
                        (current>=0xe0&&current<=0xef)||
                        (current>=0xf0&&current<=0xf4))buf[(*bn)++]=current;
                else if(utf8_emit(replacement,3,out,outcap,outn))return -1;
                pending=0;continue;
            }
            unsigned char lead=buf[0];int position=*bn;
            int continuation=current>=0x80&&current<=0xbf;
            if(position==1){
                if(lead==0xe0)continuation=current>=0xa0&&current<=0xbf;
                else if(lead==0xed)continuation=current>=0x80&&current<=0x9f;
                else if(lead==0xf0)continuation=current>=0x90&&current<=0xbf;
                else if(lead==0xf4)continuation=current>=0x80&&current<=0x8f;
            }
            if(!continuation){
                if(utf8_emit(replacement,3,out,outcap,outn))return -1;
                *bn=0;continue; /* reprocess current as a new leading byte */
            }
            buf[(*bn)++]=current;pending=0;
            int need=lead<=0xdf?2:lead<=0xef?3:4;
            if(*bn==need){
                if(utf8_emit(buf,need,out,outcap,outn))return -1;*bn=0;
            }
        }
    }
    return *outn;
}

static int utf8_finish(unsigned char *buf,int *bn,
                       unsigned char *out,int outcap,int *outn){
    static const unsigned char replacement[3]={0xef,0xbf,0xbd};
    if(!buf||!bn||*bn<0||*bn>3||!outn)return -1;*outn=0;
    if(*bn&&utf8_emit(replacement,3,out,outcap,outn))return -1;
    *bn=0;return *outn;
}

/* Emit one Server-Sent-Event chunk (OpenAI streaming uses `data: <json>` lines). */
static void sse_chunk(const char *json){
    char hdr[8]; int hl = snprintf(hdr, sizeof hdr, "data: ");
    if (g_sock_out >= 0 && g_sock_send){
        g_sock_send(g_sock_out, hdr, hl);
        g_sock_send(g_sock_out, json, (int)strlen(json));
        g_sock_send(g_sock_out, "\n\n", 2);
    } else {
        fwrite(hdr, 1, (size_t)hl, stdout);
        fwrite(json, 1, (size_t)strlen(json), stdout);
        fwrite("\n\n", 1, 2, stdout);
        fflush(stdout);
    }
}

/* Decode a single token id into its raw (unmapped) bytes.
 * The vocab stores byte-level BPE pieces: each piece is UTF-8 of the
 * GPT-2 byte_to_unicode-mapped codepoints. We reverse that mapping so the
 * output is the original text bytes (correct for CJK / non-ASCII too).
 * <0xXX> byte-fallback tokens emit the raw byte directly. */
static int decode_id_to_bytes(int id,unsigned char *out,size_t outcap){
    size_t outn=0;
    if(!g_tok||id<0||id>=g_tok_n||!g_tok[id])return 0;
    const unsigned char *pc = (const unsigned char*)g_tok[id];
    /* byte-fallback token: <0xXX> -> raw byte */
    if (strlen((const char *)pc)==6 && pc[0]=='<' && pc[1]=='0' &&
        pc[2]=='x' && pc[5]=='>'){
        if(!outcap)return -1;out[outn++]=(unsigned char)(hexnib((char)pc[3])*16+hexnib((char)pc[4]));
        return (int)outn;
    }
    int i = 0;
    while (pc[i]){
        int cp, extra;
        if (pc[i] < 0x80){ cp = pc[i]; extra = 0; }
        else if ((pc[i] & 0xE0) == 0xC0){ cp = pc[i] & 0x1F; extra = 1; }
        else if ((pc[i] & 0xF0) == 0xE0){ cp = pc[i] & 0x0F; extra = 2; }
        else if ((pc[i] & 0xF8) == 0xF0){ cp = pc[i] & 0x07; extra = 3; }
        else { i++; continue; }                 /* stray lead byte, skip */
        int ok = 1;
        for (int e=0; e<extra; e++){ if (!pc[i+1+e]){ ok=0; break; } cp = (cp<<6) | (pc[i+1+e] & 0x3F); }
        i += 1 + extra;
        if (!ok) continue;
        if(outn>=outcap)return -1;
        if(cp==0x2581)out[outn++]=' '; /* SentencePiece space marker (kept safe) */
        else if(cp<512&&g_unmap[cp]>=0)out[outn++]=(unsigned char)g_unmap[cp];
        else out[outn++]=(unsigned char)cp;
    }
    return outn>(size_t)INT_MAX?-1:(int)outn;
}

static int decode_id_alloc(int id,unsigned char **out,int *outn){
    if(!out||!outn)return -1;*out=NULL;*outn=0;
    if(!g_tok||id<0||id>=g_tok_n||!g_tok[id])return 0;
    size_t cap=strlen(g_tok[id])+1u;if(cap>(size_t)INT_MAX)return -1;
    unsigned char *bytes=(unsigned char*)malloc(cap);if(!bytes)return -1;
    int n=decode_id_to_bytes(id,bytes,cap);if(n<0){free(bytes);return -1;}
    *out=bytes;*outn=n;return 0;
}

static int q38_bytes_append(unsigned char **out,size_t *length,size_t *capacity,
                            const unsigned char *bytes,size_t count){
    if(count>SIZE_MAX-*length)return -1;size_t need=*length+count;
    if(need>*capacity){
        size_t grown=*capacity?*capacity:256u;
        while(grown<need){if(grown>SIZE_MAX/2u){grown=need;break;}grown*=2u;}
        unsigned char *next=(unsigned char*)realloc(*out,grown);if(!next)return -1;
        *out=next;*capacity=grown;
    }
    if(count)memcpy(*out+*length,bytes,count);*length=need;return 0;
}

/* Decode a range without imposing a response-size ceiling. The returned byte
 * length remains authoritative even when the text contains an embedded NUL. */
static int decode_range_alloc(const int *arr,int from,int to,
                              unsigned char **out,size_t *outn){
    if(!arr||from<0||to<from||!out||!outn)return -1;
    unsigned char carry[4];int carry_n=0;unsigned char *all=NULL;size_t length=0,capacity=0;
    for(int index=from;index<to;index++){
        unsigned char *token=NULL;int token_n=0;
        if(decode_id_alloc(arr[index],&token,&token_n)){free(all);return -1;}
        if(token_n>(INT_MAX-3)/3){free(token);free(all);return -1;}
        int chunk_cap=token_n*3+3;
        unsigned char *chunk=(unsigned char*)malloc((size_t)chunk_cap);int chunk_n=0;
        if(!chunk||utf8_drain(carry,&carry_n,token,token_n,chunk,chunk_cap,&chunk_n)<0||
           q38_bytes_append(&all,&length,&capacity,chunk,(size_t)chunk_n)){
            free(chunk);free(token);free(all);return -1;
        }
        free(chunk);free(token);
    }
    unsigned char tail[3];int tail_n=0;
    if(utf8_finish(carry,&carry_n,tail,sizeof tail,&tail_n)<0||
       q38_bytes_append(&all,&length,&capacity,tail,(size_t)tail_n)||
       q38_bytes_append(&all,&length,&capacity,(const unsigned char*)"",1u)){
        free(all);return -1;
    }
    length--;*out=all;*outn=length;return 0;
}

/* Append bytes to a buffer and flush any complete UTF-8 codepoints; any
 * trailing partial sequence is left in the buffer for the next call. */
static void out_bytes(FILE *stream,unsigned char *buf,int *bn,
                      const unsigned char *b,int n){
    if(n>(INT_MAX-3)/3){fprintf(stderr,"[decode] token is too large\n");exit(1);}
    int cap=n*3+3,outn=0;unsigned char *decoded=(unsigned char*)malloc((size_t)cap);
    if(!decoded||utf8_drain(buf,bn,b,n,decoded,cap,&outn)<0){
        free(decoded);fprintf(stderr,"[decode] invalid output capacity\n");exit(1);
    }
    if(outn)fwrite(decoded,1,(size_t)outn,stream);free(decoded);
}

static void print_decoded(FILE *stream,const int *arr,int from,int to){
    unsigned char *text=NULL;size_t length=0;
    if(decode_range_alloc(arr,from,to,&text,&length)){
        fprintf(stderr,"[decode] out of memory\n");exit(1);
    }
    if(length)fwrite(text,1,length,stream);free(text);
}

static void openai_content_chunk(const unsigned char *bytes,size_t length){
    char *content=json_escape_alloc(bytes,length);
    char *model=json_escape_alloc((const unsigned char*)g_model,strlen(g_model));
    if(!content||!model){free(content);free(model);fprintf(stderr,"[openai] out of memory formatting response\n");exit(1);}
    char *json=q38_format_alloc(
        "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}",
        g_oa_id,g_oa_created,model,content);
    free(content);free(model);
    if(!json){fprintf(stderr,"[openai] out of memory formatting response\n");exit(1);}
    sse_chunk(json);free(json);
}

/* Streaming variants: emit one token at a time. In OpenAI mode each token is
 * one SSE `chat.completion.chunk` (delta.content = decoded text for this token,
 * carrying partial UTF-8 across tokens so CJK never splits mid-codepoint).
 * Otherwise emit raw readable text, flushing complete UTF-8 codepoints. */
static void stream_token(int id){
    if (g_openai){
        if (g_ttft < 0) g_ttft = now_s() - g_gen_t0;   /* TTFT on first token */
        if (!g_tok){
            char token[32];int length=snprintf(token,sizeof token,"%d",id);
            openai_content_chunk((const unsigned char*)token,(size_t)length);return;
        }
        unsigned char *token=NULL;int token_n=0;
        if(decode_id_alloc(id,&token,&token_n)){fprintf(stderr,"[decode] out of memory\n");exit(1);}
        if(token_n>(INT_MAX-3)/3){free(token);fprintf(stderr,"[decode] token is too large\n");exit(1);}
        int chunk_cap=token_n*3+3;
        unsigned char *chunk=(unsigned char*)malloc((size_t)chunk_cap);int chunk_n=0;
        if(!chunk||utf8_drain(g_sbuf,&g_sbn,token,token_n,chunk,chunk_cap,&chunk_n)<0){
            free(chunk);free(token);fprintf(stderr,"[decode] invalid output capacity\n");exit(1);
        }
        if(chunk_n>0)openai_content_chunk(chunk,(size_t)chunk_n);
        free(chunk);free(token);
        return;
    }
    /* default raw-text streaming */
    if (!g_tok){ printf("%d ", id); fflush(stdout); return; }
    unsigned char *token=NULL;int token_n=0;
    if(decode_id_alloc(id,&token,&token_n)){fprintf(stderr,"[decode] out of memory\n");exit(1);}
    out_bytes(stdout,g_sbuf,&g_sbn,token,token_n);free(token);
    fflush(stdout);   /* make streaming visible immediately even when piped */
}
static void stream_flush(void){
    unsigned char tail[3];int tail_n=0;
    if(utf8_finish(g_sbuf,&g_sbn,tail,sizeof tail,&tail_n)<0){
        fprintf(stderr,"[decode] invalid UTF-8 finalization\n");exit(1);
    }
    if(tail_n)fwrite(tail,1,(size_t)tail_n,stdout);
}

/* Emit the final OpenAI Chat Completions response for a finished generation.
 * Streaming: flushes any trailing partial UTF-8 as a last content chunk, then
 * sends the termination chunk (finish_reason + usage + timings) and "data: [DONE]".
 * Non-streaming: sends a single chat.completion JSON object.
 * When g_sock_out >= 0 the bytes go to the live socket; otherwise to stdout. */
static void emit_openai_result(const int *out, int np, int n_new, int stream){
    double total = now_s() - g_gen_t0;
    if (g_ttft < 0) g_ttft = total;   /* non-streaming: all tokens arrive at once */
    double gen_t = total - g_ttft;
    double tps = q38_decode_rate(n_new,gen_t);
    if (stream){
        unsigned char tail[3];int tail_n=0;
        if(utf8_finish(g_sbuf,&g_sbn,tail,sizeof tail,&tail_n)<0){
            fprintf(stderr,"[decode] invalid UTF-8 finalization\n");exit(1);
        }
        if(tail_n)openai_content_chunk(tail,(size_t)tail_n);
        char *model=json_escape_alloc((const unsigned char*)g_model,strlen(g_model));
        char *jb=model?q38_format_alloc(
          "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
          "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
          "\"timings\":{\"ttft_s\":%.3f,\"tokens_per_sec\":%.3f,\"total_s\":%.3f}}",
          g_oa_id,g_oa_created,model,np,n_new,np+n_new,g_ttft,tps,total):NULL;
        free(model);if(!jb){fprintf(stderr,"[openai] out of memory formatting response\n");exit(1);}
        sse_chunk(jb);free(jb);
        char done[16]; int dl = snprintf(done, sizeof done, "data: [DONE]\n\n");
        if (g_sock_out >= 0 && g_sock_send) g_sock_send(g_sock_out, done, dl);
        else { fwrite(done, 1, (size_t)dl, stdout); fflush(stdout); }
    } else {
        unsigned char *text=NULL;size_t text_length=0;
        if(decode_range_alloc(out,np,np+n_new,&text,&text_length)){
            fprintf(stderr,"[decode] out of memory\n");exit(1);
        }
        char *content=json_escape_alloc(text,text_length);
        char *model=json_escape_alloc((const unsigned char*)g_model,strlen(g_model));
        free(text);
        char *buf=content&&model?q38_format_alloc(
          "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
          "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
          "\"timings\":{\"ttft_s\":%.3f,\"tokens_per_sec\":%.3f,\"total_s\":%.3f}}\n",
          g_oa_id,g_oa_created,model,content,np,n_new,np+n_new,g_ttft,tps,total):NULL;
        free(content);free(model);
        if(!buf){fprintf(stderr,"[openai] out of memory formatting response\n");exit(1);}
        size_t length=strlen(buf);
        if(g_sock_out>=0&&g_sock_send)g_sock_send(g_sock_out,buf,(int)length);
        else{fwrite(buf,1,length,stdout);fflush(stdout);}free(buf);
    }
}

/* ---------- native text inference core ---------- */
#include "qwen38_core.h"
#ifdef COLI_SEGMENT_ADAPTER
#include "segment_runtime.h"
#include "segment_adapters.h"
#include "segment_adapter_internal.h"
#endif
#ifdef COLI_EDGE_ADAPTER
#include "edge_runtime.h"
#include "edge_adapters.h"
#include "edge_adapter_internal.h"
#endif

/* The state file named by the setting `env`, or <snap>/<name>. */
static char *q38_state_path(const char *snap, const char *env, const char *name) {
    const char *given = getenv(env);
    char *path = given && *given ? q38_format_alloc("%s", given) : q38_format_alloc("%s/%s", snap, name);
    if (!path) { fprintf(stderr, "OOM path of %s\n", name); exit(1); }
    return path;
}

/* Qwen3.8 routes every transformer layer; the MTP row (index c.layers) is
 * kept only when the head is attached and routes too. Keep the
 * process-global route_trace owner in the CLI/serve model only; segment
 * adapters can coexist in one process and intentionally leave telemetry
 * detached, just like the other range-native engines. */
static int64_t q38_telemetry_init(const char *snap, const Model *m) {
    rt_init("qwen38", m->c.layers, m->c.experts);
    if (!m->mtp) rt_drop_row(m->c.layers);
    char *usage = q38_state_path(snap, "COLI_USAGE", ".coli_usage");
    snprintf(g_q38_usage, sizeof g_q38_usage, "%s", usage);
    free(usage);
    int64_t h = rt_load(g_q38_usage);
    if (h > 0)
        fprintf(stderr, "[USAGE] expert history: %lld selections (%s)\n",
                (long long)h, g_q38_usage);
    return h;   /* 0: no history (no file, or no record for this model) */
}

/* Creates the draft list (draft_vocab.h) when the head can use one: Q38_MTP_VOCAB is above 0,
 * Q38_MTP_DUMP is unset (the dump contains the logits of the whole vocabulary), Q38_DRAFT_HEAD
 * has built no int4 copy of the lm_head, the lm_head has int8 rows on the host (or the CUDA
 * chain, which scores the list from the lm_head on the card, may run the head) and the counts
 * file is not the file of the expert history, which the counts would replace. It runs after the
 * trunk is int8 and before COLI_VK_DENSE_HOST releases host copies, so the lm_head rows can stay
 * on the host. */
static void q38_vocab_decide(Model *m, const char *snap) {
    if (!m->mtp) return;
    int top0 = DRAFT_VOCAB_DEFAULT_TOP;
#ifdef COLI_CUDA
    if (q38cc_head_on_card(m))   /* the list scored on the card: a longer one costs little there */
        top0 = m->c.vocab > DRAFT_VOCAB_BIG_VOCAB ? DRAFT_VOCAB_CARD_TOP_BIG : DRAFT_VOCAB_CARD_TOP;
#endif
    int top = q38_env_int_in_range("Q38_MTP_VOCAB", top0 < m->c.vocab ? top0 : m->c.vocab, 0, m->c.vocab);
    if (!top || g_q38_mtp_dump) return;
    if (m->draft_codes) {
        fprintf(stderr, "[qwen38 MTP] draft vocabulary off: Q38_DRAFT_HEAD=int4 scores the whole "
                        "vocabulary from its own copy of the lm_head\n");
        return;
    }
    int card = 0;   /* the CUDA chain scores the list from the lm_head on the card (q38cc_mtp_rows) */
#ifdef COLI_CUDA
    card = q38cc_env_on();
#endif
    if (!m->lm_head.q8 && !card) {
        fprintf(stderr, "[qwen38 MTP] draft vocabulary: the lm_head has no int8 rows on the host, "
                        "so the head scores the whole vocabulary (Q38_MTP_VOCAB=0 silences this)\n");
        return;
    }
    char *counts = q38_state_path(snap, "COLI_VOCAB_USAGE", ".coli_vocab");
    char *usage = q38_state_path(snap, "COLI_USAGE", ".coli_usage");
    int same = coli_own_same_path(counts, usage);
    if (same)
        fprintf(stderr, "[qwen38 MTP] draft vocabulary off, the head scores the whole vocabulary: "
                        "COLI_VOCAB_USAGE and COLI_USAGE are the same file, %s. Set COLI_VOCAB_USAGE "
                        "to another file.\n", counts);
    free(counts);
    free(usage);
    if (same) return;
    if (!(m->draft_vocab = draft_vocab_new(m->c.vocab, top))) { fprintf(stderr, "OOM draft vocabulary\n"); exit(1); }
}

/* Reads the token counts of the draft list from <snap>/.coli_vocab or COLI_VOCAB_USAGE. */
static void q38_vocab_init(const char *snap, Model *m) {
    DraftVocab *v = m->draft_vocab;
    if (!v) return;
    char *path = q38_state_path(snap, "COLI_VOCAB_USAGE", ".coli_vocab");
    fprintf(stderr, "[qwen38 MTP] draft vocabulary: top %d + %d/%d rule + conversation, ",
            v->top, DRAFT_VOCAB_NEAR_NUM, DRAFT_VOCAB_NEAR_DEN);
    double tokens; int distinct;
    switch (draft_vocab_load(v, path)) {
    case DRAFT_VOCAB_LOADED:
        draft_vocab_totals(v, &tokens, &distinct);
        fprintf(stderr, "counts from %s (%.0f tokens, %d distinct)\n", v->path, tokens, distinct);
        break;
    case DRAFT_VOCAB_NO_FILE: {   /* the model's start profile's counts, if it ships one; the counts go to v->path */
        char *start = q38_state_path(snap, "COLI_VOCAB_START", ".coli_vocab.start"), *own = v->path;
        v->path = start;
        DraftVocabLoad r = draft_vocab_read(v);
        v->path = own; v->records = 0;
        if (r == DRAFT_VOCAB_LOADED || r == DRAFT_VOCAB_DAMAGED) {
            draft_vocab_totals(v, &tokens, &distinct);
            fprintf(stderr, "no counts file at %s yet: the start profile's (%s, %.0f tokens, %d distinct)\n", own, start, tokens, distinct);
        } else fprintf(stderr, "no counts file at %s yet\n", own);
        free(start);
        break;
    }
    case DRAFT_VOCAB_NOT_COUNTS:
        fprintf(stderr, "%s cannot be read as a counts file\n", v->path);
        break;
    case DRAFT_VOCAB_OTHER_SIZE:
        fprintf(stderr, "%s has counts for another vocabulary size\n", v->path);
        break;
    case DRAFT_VOCAB_DAMAGED:
        draft_vocab_totals(v, &tokens, &distinct);
        fprintf(stderr, "counts from %s up to a damaged record, after %d records (%.0f tokens, %d distinct)\n",
                v->path, v->records, tokens, distinct);
        break;
    }
}

static void q38_vocab_save(const Model *m) {
    DraftVocab *v = m->draft_vocab;
    if (!v || !rt_save_enabled()) return;
    double tokens; int distinct;
    draft_vocab_totals(v, &tokens, &distinct);
    switch (draft_vocab_save(v)) {
    case DRAFT_VOCAB_SAVED:
        fprintf(stderr, "[STATS] %.0f tokens across %d distinct -> %s\n", tokens, distinct, v->path);
        break;
    case DRAFT_VOCAB_LEFT_ALONE:
        fprintf(stderr, "[STATS] no counts are written to %s. Set COLI_VOCAB_USAGE to use another file.\n", v->path);
        break;
    case DRAFT_VOCAB_NOT_SAVED:
        fprintf(stderr, "[STATS] the draft vocabulary counts were not written to %s. Make the directory "
                        "writable, or point COLI_VOCAB_USAGE at a file that is.\n", v->path);
        break;
    }
}

static void q38_vocab_report(const Model *m, const char *scope) {
    if (!m->draft_vocab) return;
    DraftVocabSummary s = draft_vocab_summary(m->draft_vocab);
    fprintf(stderr, "[qwen38 MTP] %s: draft list %.0f tokens on average, %.1f%% of picks inside, "
                    "%llu ids appended, %llu rebuilds\n", scope, s.average_list_tokens, s.inside_percent,
            (unsigned long long)s.appended, (unsigned long long)s.rebuilds);
}

static int q38_context_total(const Cfg *c, int prompt_tokens, int new_tokens,
                             const char *operation) {
    int limit = c->max_positions < QWEN38_ATTN_MAX_CTX
              ? c->max_positions : QWEN38_ATTN_MAX_CTX;
    if (prompt_tokens < 1 || new_tokens < 1 || prompt_tokens > limit ||
        new_tokens > limit - prompt_tokens) {
        fprintf(stderr, "[ctx] %s requires prompt=%d + new=%d tokens, capacity=%d\n",
                operation, prompt_tokens, new_tokens, limit);
        exit(1);
    }
    return prompt_tokens + new_tokens;
}

static void q38_validate_ids(const Cfg *c, const int *ids, int count,
                             const char *label) {
    if (!ids || count < 1) {
        fprintf(stderr, "%s must contain at least one token\n", label);
        exit(1);
    }
    for (int i = 0; i < count; i++) {
        if (ids[i] < 0 || ids[i] >= c->vocab) {
            fprintf(stderr, "%s[%d]=%d outside vocabulary [0,%d)\n",
                    label, i, ids[i], c->vocab);
            exit(1);
        }
    }
}

/* A decode run's speculation (qwen38_core.h, "speculative decoding"): the MTP
 * head's drafts when it is attached, Q38_MTP_DRAFTS of them per verify (1..3,
 * default 2, the depth measured fastest on a Ryzen 8700GE, CPU and Vulkan chain
 * alike, docs/speculative.md, and 1 where q38_mtp_igpu_defaults sets it; 0 or
 * auto lets the gate pick); prompt-lookup drafts under
 * COLI_LOOKUP=1, up to COLI_LOOKUP_DRAFTS (1..5, default 5); the forced modes
 * the tests use (Q38_MTP_FORCE, COLI_LOOKUP_FORCE), and COLI_SPEC_GATE=0,
 * which drafts every proposal in full. */
static int q38_spec_force_mode(const char *name, const char *value, int max_row, int lookup, int *row) {
    *row = 0;
    if (!value || !*value) return 0;
    if (!lookup && !strcmp(value, "reject")) return 'r';
    if (!strcmp(value, "accept")) return 'a';
    if (!strcmp(value, "mixed")) return 'm';
    if (!strcmp(value, "cycle")) return 'c';
    if (!strncmp(value, "row", 3) && value[3] >= '1' && value[3] <= '0' + max_row && !value[4]) {
        *row = value[3] - '0'; return 'w';
    }
    fprintf(stderr, "%s must be %saccept, mixed, cycle or row1..row%d\n", name, lookup ? "" : "reject, ", max_row);
    exit(1);
}
#ifdef COLI_CUDA
static int q38_df_on(void) { return g_q38_df.on; }
static void q38_df_embed(void *ctx, int id, float *out) { q38_embed_row((Model *)ctx, id, 0, out); }
/* COLI_DFLASH=<dir>: DFlash2's drafter (dflash_cuda.h) on the CUDA chain's device, its context the
 * target features selected below; it drafts in the MTP head's place */
static void q38_df_attach(Model *m) {
    const char *dir = getenv("COLI_DFLASH");
    if (!dir || !*dir) return;
    Q38CChain *ch = q38cc_of(m);
    ColiCudaTensor *lm = g_cuda_chain && ch && ch->ok && !ch->failed ? q38cc_t(ch, &m->lm_head) : NULL;
    if (!lm) { fprintf(stderr, "[dflash] COLI_DFLASH: the drafter runs on the CUDA chain's device, which is not up here: off\n"); return; }
    if (m->mtp) fprintf(stderr, "[dflash] the drafter drafts, the MTP head stays off\n");
    df_load(&g_q38_df, dir, m->c.hidden, m->c.vocab, ch->dev, lm, q38_df_embed, m, m->c.layers,
            m->c.qwen4_moe ? m->c.layers : 0);
}
#else
static int q38_df_on(void) { return 0; }
#endif
static Q38Spec q38_spec_begin(Model *m, const int *prompt, int np) {
    Q38Spec sp; memset(&sp, 0, sizeof sp);
    sp.on = m->mtp || q38_df_on();
    /* a request with a picture (3D rope positions, m->mpos): the chains turn its rows by them
     * (q38_rope_at), but the MTP head and DFlash2's drafter turn 1D positions: no head drafts
     * for it. Prompt lookup's drafts are the CPU's and stay. */
    if (m->mpos) sp.on = 0;
    const int dmax = q38_df_on() ? Q38_SPEC_ROWS - 1 : 3;   /* DFlash2's drafter: its block, as the verify takes it */
    sp.force = q38_spec_force_mode("Q38_MTP_FORCE", getenv("Q38_MTP_FORCE"), dmax, 0, &sp.force_row);
    const char *depth = getenv("Q38_MTP_DRAFTS");
    sp.depth = q38_df_on() ? dmax : m->mtp_drafts;
    if (depth && *depth) {
        if (!strcmp(depth, "auto") || !strcmp(depth, "0")) sp.depth = 0;
        else if (depth[0] >= '1' && depth[0] <= '0' + dmax && !depth[1]) sp.depth = depth[0] - '0';
        else { fprintf(stderr, "Q38_MTP_DRAFTS must be 1 to %d, or 0 (auto: the gate picks)\n", dmax); exit(1); }
    }
    sp.lookup = q38_env_bool("COLI_LOOKUP", 1);   /* on by default, always gated (docs/speculative.md) */
    sp.lookup_max = q38_env_positive_int("COLI_LOOKUP_DRAFTS", 5, Q38_SPEC_ROWS - 1);
    sp.lk_force = q38_spec_force_mode("COLI_LOOKUP_FORCE", getenv("COLI_LOOKUP_FORCE"), Q38_SPEC_ROWS - 1, 1,
                                      &sp.lk_force_row);
    spec_gate_init(&sp.gate, !q38_env_bool("COLI_SPEC_GATE", 1));
    if (q38_df_on() && !sp.gate.off) sp.gate.since_plain = SPEC_REFRESH;   /* DFlash2: a request's first step plain, T(1) measured */
    sp.pstep = q38_env_bool("Q38_MTP_PSTEP", q38_df_on() ? 1 : m->mtp_pstep);   /* off by default: measured 1-5% slower on the Vulkan chain at depth 2; on beside the CUDA chain's card head (q38_mtp_card_defaults) */
    if (sp.lookup && prompt && np > 0) {
        sp.hist_cap = np + 256;
        sp.hist = (int *)malloc((size_t)sp.hist_cap * sizeof(int));
        if (sp.hist) { memcpy(sp.hist, prompt, (size_t)np * sizeof(int)); sp.hist_n = np; }
        else { sp.lookup = 0; sp.hist_cap = 0; }
    }
    return sp;
}

/* Acceptance and tokens per forward, colibri.c's speculation line: a run's
 * at the end, a serve turn's after its DONE (stderr, never the wire). Tokens
 * are the decode tokens fed after the prompt, forwards the ones that fed them;
 * the MTP head's acceptance follows by draft position when it drafts deeper
 * than one, and prompt lookup has a line of its own. */
static void q38_spec_report(const Model *m, const Q38Spec *sp, const char *scope) {
    if (m->mtp || q38_df_on()) {
        char depth[160] = "";
        if (sp->depth != 1) {
            int at = snprintf(depth, sizeof depth, " | %s, by position:", sp->depth ? "fixed depth" : "depth by the gate");
            for (int j = 0; j < 3 && at < (int)sizeof depth; j++)
                at += snprintf(depth + at, sizeof depth - (size_t)at, " %d %.1f%% (%llu/%llu)", j + 1,
                               sp->depth_prop[j] ? 100.0 * sp->depth_hit[j] / sp->depth_prop[j] : 0.0,
                               (unsigned long long)sp->depth_hit[j], (unsigned long long)sp->depth_prop[j]);
        }
        fprintf(stderr, "[qwen38 MTP] %s: %.2f tokens/forward (%llu forwards per %llu tokens) | "
                        "acceptance %.1f%% (%llu/%llu drafts) | wiring %c%s%s%s%s\n", scope,
                sp->forwards ? (double)sp->tokens / sp->forwards : 0.0,
                (unsigned long long)sp->forwards, (unsigned long long)sp->tokens,
                sp->drafts ? 100.0 * sp->accepted / sp->drafts : 0.0,
                (unsigned long long)sp->accepted, (unsigned long long)sp->drafts, m->mtp_wiring,
                sp->force ? ", Q38_MTP_FORCE=" : "",
                sp->force == 'r' ? "reject" : sp->force == 'a' ? "accept" : sp->force == 'm' ? "mixed" :
                sp->force == 'c' ? "cycle" : sp->force == 'w' ? "row" : "", depth,
                sp->ended_ahead ? " | ended mid-verify" : "");
#ifdef COLI_CUDA
        if (q38_df_on()) {
            char g[384]; spec_gate_describe(&sp->gate, SPEC_SRC_MTP, g, sizeof g);
            fprintf(stderr, "[qwen38 dflash] %s: the drafter's drafts in the head's place | gate %s\n", scope, g);
            df_report(&g_q38_df);
        }
#endif
    }
    if ((m->mtp || q38_df_on()) && g_q38_soft.rows)
        fprintf(stderr, "[qwen38 MTP sampled] %s: expected keep %.1f%% drawn vs %.1f%% argmax over %llu rows | "
                        "drawn drafts kept %llu/%llu (COLI_SPEC_SOFT=%s)\n", scope,
                100.0 * g_q38_soft.keep_drawn, 100.0 * g_q38_soft.keep_point,
                (unsigned long long)g_q38_soft.rows, (unsigned long long)g_q38_soft.drawn_kept,
                (unsigned long long)g_q38_soft.drawn_drafts,
                g_q38_soft.mode == 2 ? "auto" : g_q38_soft.mode ? "1" : "0");
    if (!sp->gate.off && ((m->mtp && sp->depth == 0) || sp->lookup)) {
        char g[384];
        spec_gate_describe(&sp->gate, m->mtp && sp->depth == 0 ? SPEC_SRC_MTP : SPEC_SRC_LOOKUP, g, sizeof g);
        fprintf(stderr, "[qwen38 spec gate] %s: %s\n", scope, g);
    }
    if (sp->lookup || sp->lk_verifies)
        fprintf(stderr, "[qwen38 lookup] %s: %.2f tokens/forward (%llu forwards per %llu tokens) | "
                        "acceptance %.1f%% (%llu/%llu drafts in %llu verifies) | gate %s, %llu declined, %llu probes%s\n",
                scope, sp->forwards ? (double)sp->tokens / sp->forwards : 0.0,
                (unsigned long long)sp->forwards, (unsigned long long)sp->tokens,
                sp->lk_drafts ? 100.0 * sp->lk_accepted / sp->lk_drafts : 0.0,
                (unsigned long long)sp->lk_accepted, (unsigned long long)sp->lk_drafts,
                (unsigned long long)sp->lk_verifies, sp->gate.off ? "off" : "on",
                (unsigned long long)sp->gate.declined[SPEC_SRC_LOOKUP],
                (unsigned long long)sp->gate.probes[SPEC_SRC_LOOKUP],
                sp->ended_ahead && !m->mtp ? " | ended mid-verify" : "");
}

static Q38Spec g_q38_run_spec;   /* generate()'s, reported by main() */

/* DUMP=<path>: every logits row a token is sampled from, appended as raw float32 (vocab a
 * row), as qwen36 and colibri.c write it; it used to be the last row only. */
static FILE *g_dump = NULL; static int g_dump_init = 0; static long g_dump_rows = 0;
static void dump_logits(const float *lo, int n) {
    if (!g_dump_init) { g_dump_init = 1; g_dump_rows = 0; const char *p = getenv("DUMP"); if (p && *p) g_dump = fopen(p, "wb"); }
    if (g_dump) { fwrite(lo, sizeof(float), (size_t)n, g_dump); fflush(g_dump); g_dump_rows++; }
}
static int dump_on(void) {
    const char *p = getenv("DUMP"), *l = getenv("COLI_LOGIT_DUMP");
    return (p && *p) || (l && *l);
}

static void generate(Model *m, const int *prompt, int np, int n_new, int *out) {
    Cfg *c = &m->c;
    /* Same ceiling serve_one() enforces. Past max_position_embeddings the RoPE
     * positions leave the range the model was trained on, so this is a
     * correctness limit, not just a memory one. */
    m->max_t = q38_context_total(c, np, n_new, "generation");
    q38_validate_ids(c, prompt, np, "prompt_ids");
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    q38_qsa_pk_drop_from(m->qsa_pk, c->layers, 0, c->idx_ratio);
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    float *logit = step(m, prompt, np, 0);
    q38_tm_snapshot_prefill(m);        /* COLI_TIMERS: decode bank starts here */
    Q38Spec *sp = &g_q38_run_spec;
    if (m->draft_vocab) draft_vocab_begin(m->draft_vocab, prompt, np, 0);
    *sp = q38_spec_begin(m, prompt, np);   /* Q38_MTP=1, COLI_LOOKUP=1: drafts, every token still the argmax below */
    int len = np, picked = -1;
    for (int s = 0; s < n_new; s++) {
        dump_logits(logit, c->vocab);
        int best = picked;   /* the step's own pick (greedy), else the scan */
        if (best < 0) {
            best = 0; float bv = logit[0];
            for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        }
        if (s == 0 && g_ttft < 0) g_ttft = now_s() - g_gen_t0;   /* record TTFT */
        if (g_stream) { stream_token(best); fflush(stdout); }
        if (s == n_new - 1) {
            if (g_capture_last_logit) {
                g_last_logit = malloc((size_t)c->vocab * sizeof(float));
                if (!g_last_logit) {
                    fprintf(stderr, "OOM capturing Qwen3.8 oracle logits\n"); exit(1);
                }
                memcpy(g_last_logit, logit, (size_t)c->vocab * sizeof(float));
            }
            free(logit); out[len++] = best; break;
        }
        free(logit); out[len++] = best;
        if (m->draft_vocab) draft_vocab_count_token(m->draft_vocab, best);
        /* the steps' own picks (greedy), the last token's logits kept: a verify that reaches it has them */
        /* DUMP: every row's logits, none of them picked on the card without them */
        int max_v = 1;
        if (sp->on) { int m0 = (q38_df_on() ? Q38_SPEC_ROWS - 1 : (sp->depth > 0 ? sp->depth : 3)) + 1; if (m0 > max_v) max_v = m0; }
        if (sp->lookup) { int m1 = sp->lookup_max + 1; if (m1 > max_v) max_v = m1; }
        sp->greedy = !(getenv("DUMP") && *getenv("DUMP")) && (!g_capture_last_logit || n_new - 1 - s > max_v);
        logit = q38_spec_step(m, sp, best, len - 1, n_new - 1 - s);
        picked = logit ? sp->next_tok : -1;
    }
    q38_spec_end(m, sp);
}

/* Q38_TF_TOPK=<file> (default off): per row tf_nll() scores, the top-K (id, log-prob), the target's log-prob
 * (the very term the TF-NLL sums) and log Z, for a paired KL / top-1 check of two arms with
 * tools/q38_tf_kl.py, which documents the little-endian layout. The printed TF-NLL does not change. */
enum { Q38_TF_K = 32 };
static void q38_tf_topk_row(FILE *f, const float *logit, int vocab, int pos, int target, float mx, double Z) {
    int k = vocab < Q38_TF_K ? vocab : Q38_TF_K, n = 0;
    int32_t id[Q38_TF_K];
    for (int v = 0; v < vocab; v++) {   /* descending; a tie keeps the lower id first, like generate()'s argmax */
        if (n == k && !(logit[v] > logit[id[k - 1]])) continue;
        int j = n < k ? n++ : k - 1;
        while (j > 0 && logit[v] > logit[id[j - 1]]) { id[j] = id[j - 1]; j--; }
        id[j] = v;
    }
    double lz = log(Z), lp[Q38_TF_K];
    for (int j = 0; j < k; j++) lp[j] = (double)logit[id[j]] - mx - lz;
    int32_t head[2] = {pos, target};
    double tl[2] = {(double)logit[target] - mx - lz, mx + lz};   /* target log-prob as tf_nll() sums it; log Z */
    fwrite(head, sizeof head, 1, f); fwrite(tl, sizeof tl, 1, f);
    fwrite(id, sizeof id[0], (size_t)k, f); fwrite(lp, sizeof lp[0], (size_t)k, f);
}

static int tf_nll(Model *m, const int *full, int nfull, int np, double *nll_out) {
    Cfg *c = &m->c;
    if (nfull <= np) {
        fprintf(stderr, "PPL requires full_ids to extend prompt_ids\n");
        exit(1);
    }
    m->max_t = q38_context_total(c, np, nfull - np, "PPL");
    q38_validate_ids(c, full, nfull, "full_ids");
    const char *tk = getenv("Q38_TF_TOPK");
    FILE *tf = tk && *tk ? fopen(tk, "wb") : NULL;
    if (tk && *tk && !tf) { perror(tk); exit(1); }
    if (tf) {
        int32_t h[4] = {c->vocab < Q38_TF_K ? c->vocab : Q38_TF_K, c->vocab, np, nfull};
        fwrite("Q38TFTK1", 8, 1, tf); fwrite(h, sizeof h, 1, tf);
    }
    /* Q38_LOGITS_DUMP=<file>: a line per scored position, teacher forced: position, the
     * forced token's NLL, log Z, then the top 32 as id:logit (tools/q38_logit_cmp.py) */
    const char *dp = getenv("Q38_LOGITS_DUMP");
    FILE *df = dp && *dp ? fopen(dp, "w") : NULL;
    if (dp && *dp && !df) { perror(dp); exit(1); }
    reset_recurrent(m);
    ensure_kv(m);
    m->kv_len = 0;
    q38_qsa_pk_drop_from(m->qsa_pk, c->layers, 0, c->idx_ratio);
    double nll = 0; int scored = 0;
    float *logit = step(m, full, np, 0);
    for (int i = np; i < nfull; i++) {
        float mx = logit[0]; for (int v = 1; v < c->vocab; v++) if (logit[v] > mx) mx = logit[v];
        double Z = 0; for (int v = 0; v < c->vocab; v++) Z += exp((double)logit[v] - mx);
        nll += -((double)logit[full[i]] - mx - log(Z));
        if (tf) q38_tf_topk_row(tf, logit, c->vocab, i, full[i], mx, Z);
        if (df) {
            int top[32]; int nt = 0;   /* insertion into a sorted top 32: fine for a test */
            for (int v = 0; v < c->vocab; v++) {
                if (nt == 32 && logit[v] <= logit[top[31]]) continue;
                int j = nt < 32 ? nt++ : 31;
                while (j > 0 && logit[top[j - 1]] < logit[v]) { top[j] = top[j - 1]; j--; }
                top[j] = v;
            }
            fprintf(df, "%d %.6f %.6f", i, -((double)logit[full[i]] - mx - log(Z)), mx + log(Z));
            for (int j = 0; j < nt; j++) fprintf(df, " %d:%.6f", top[j], logit[top[j]]);
            fputc('\n', df);
        }
        scored++;
        free(logit); logit = NULL;
        if (i == nfull - 1) break;
        logit = step(m, &full[i], 1, i);
    }
    if (logit) free(logit);
    if (df) fclose(df);
    if (tf) {
        int bad = ferror(tf);
        if (fclose(tf) != 0 || bad) { fprintf(stderr, "Q38_TF_TOPK: writing %s failed\n", tk); exit(1); }
        fprintf(stderr, "[tf-topk] %d rows x top-%d -> %s\n", scored, c->vocab < Q38_TF_K ? c->vocab : Q38_TF_K, tk);
    }
    *nll_out = nll / scored;
    return scored;
}

static int *read_int_array(jval *o, const char *key, int *n_out) {
    return json_read_int_array(o, key, n_out, 1, 1, 0);
}

static jval *read_reference_logits(jval *root,int vocab){
    jval *schema=json_get(root,"schema_version");
    if(!schema||schema->t!=J_NUM||!isfinite(schema->num)||
       floor(schema->num)!=schema->num||
       (schema->num!=1.0&&schema->num!=2.0)){
        fprintf(stderr,"ref.json: schema_version must be the supported integer 1 or 2\n");exit(1);
    }
    int requires_logits=schema->num==2.0;
    jval *values=json_get(root,"final_logits");
    if(!values){
        if(requires_logits){
            fprintf(stderr,"ref.json: schema version 2 requires final_logits\n");exit(1);
        }
        return NULL;
    }
    if(values->t!=J_ARR||values->len!=vocab){
        fprintf(stderr,"ref.json: final_logits must contain exactly %d numbers\n",vocab);exit(1);
    }
    for(int i=0;i<values->len;i++){
        jval *value=values->kids[i];
        if(!value||value->t!=J_NUM||!isfinite(value->num)||
           value->num>FLT_MAX||value->num<-FLT_MAX){
            fprintf(stderr,"ref.json: final_logits[%d] must be a finite float\n",i);exit(1);
        }
    }
    return values;
}

static int compare_reference_logits(const float *actual,const jval *expected){
    if(!actual||!expected||expected->t!=J_ARR)return 0;
    double dot=0.0,actual_ss=0.0,expected_ss=0.0,max_abs=0.0,max_ref=0.0;
    for(int i=0;i<expected->len;i++){
        double a=actual[i],b=expected->kids[i]->num;
        if(!isfinite(a)){
            fprintf(stderr,"Numeric oracle: non-finite C logit at %d\n",i);return 0;
        }
        dot+=a*b;actual_ss+=a*a;expected_ss+=b*b;
        double delta=fabs(a-b);if(delta>max_abs)max_abs=delta;
        double magnitude=fabs(b);if(magnitude>max_ref)max_ref=magnitude;
    }
    double cosine=actual_ss>0.0&&expected_ss>0.0?
                  dot/sqrt(actual_ss*expected_ss):(actual_ss==expected_ss?1.0:0.0);
    /* The C path accumulates in FP32 while the released PyTorch oracle carries
     * BF16 activations. Bound both pointwise drift and vector direction. */
    double max_allowed=fmax(0.01,0.02*max_ref);
    int match=cosine>=0.9999&&max_abs<=max_allowed;
    printf("Numeric oracle: cosine=%.8f max_abs=%.6g (limit %.6g) %s\n",
           cosine,max_abs,max_allowed,match?"PASS":"FAIL");
    return match;
}

#if !defined(QWEN38_NO_MAIN) || defined(QWEN38_TEST_SERVE)

static char g_q38_mmproj_path[4096];   /* gguf.json's "mmproj", opened in main (g_q38mm) */

/* ===================== coli serve mode (SERVE=1) ===================== *
 * Implements the colibri gateway wire protocol so `coli chat` / `coli web` /
 * `coli serve` can drive this engine. Without it the engine is unreachable:
 * users run `coli chat`, not the binary directly.
 * Protocol (matches kimi_k3.c / inkling.c, the other non-GLM engines):
 *   engine:  \x01\x01READY\x01\x01\n
 *            STAT 0 0.00 0.0 <rss>\n
 *   gateway: SUBMIT <id> <slot> <plen> <max_tok> <temp> <top_p>\n <payload bytes>\n
 *   Qwen3.8 accepts slot 0 only; its single hybrid context is reused when
 *   the next prompt begins with the exact token sequence it already covers.
 *   engine:  ACCEPT <id> <np>\n
 *            DATA <id> <n>\n <bytes>\n     (repeated per decoded chunk)
 *            DONE <id> STAT <gen> <tps> <hit%> <rss> <np> <limited>\n
 *   gateway: CANCEL <id>  (abort current turn)
 * Windows: stdout/stdin must go binary BEFORE the READY sentinel or the CRT
 * rewrites the trailing \n as \r\n and the gateway never matches it -> the
 * session hangs forever (#748). compat.h's coli_serve_binary_mode (#749)
 * carries that fix for every engine; see its comment for the full story. */

typedef struct {
    char id[64];
    int slot;
    int max_tok;
    float temp, top_p;
    char *payload;
    int plen;
    int logprobs, pin;   /* SUBMIT logprobs=k / pin=1 */
} ServeReq;
static const ColiServeWireProfile q38_wire = {
    .max_header_bytes = 511,
    /* an IMAGE frame's patches: the checkpoint's window goes to 16777216 pixels (65536 patches of
     * 2 x 3 x 16 x 16 f32, 402 MB). At 16 MiB a picture past ~836 x 836 was refused by the codec,
     * its bytes skipped line by line, and the SUBMIT answered without it. qwen36's ceiling. */
    .max_payload_bytes = 1ull << 30,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
};

/* Returns 2=SUBMIT, 1=STOP(active), 3=CANCEL(active), 0=ignored, -1=EOF/fatal.
 * A SUBMIT encountered during a synchronous turn is consumed and rejected so
 * its payload cannot desynchronize the following control frame. */
/* Un'immagine in attesa del SUBMIT che la usa. Se ne arriva una seconda prima
 * del SUBMIT, la prima viene buttata e lo si dice: rispondere sulla foto
 * precedente senza avvisare sarebbe peggio di rifiutare. */
static struct { unsigned char *patches; uint64_t bytes; int grid_h, grid_w; int present; } g_pending_image;
/* Il modello del turno in corso, per poter rifiutare un'immagine gia' alla
 * lettura del frame invece che dopo averla accettata. */
static Model *g_serve_model;

static void q38_pending_image_clear(void){
    free(g_pending_image.patches);
    memset(&g_pending_image,0,sizeof g_pending_image);
}

/* IMAGE: the patches wait for the SUBMIT they belong to. */
static int q38_serve_take_image(FILE *out,ColiServeCommand *command){
    if(!g_serve_model||!g_serve_model->vis_ready){
        coli_serve_write_error(out,command->id,
            "this engine has no vision tower; images are not supported");
        coli_serve_command_dispose(command);return 0;
    }
    if(g_pending_image.present)
        fprintf(stderr,"[qwen38] a second image arrived before its SUBMIT; dropping the first\n");
    q38_pending_image_clear();
    g_pending_image.patches=coli_serve_command_take_payload(command);
    g_pending_image.bytes=command->payload_bytes;
    g_pending_image.grid_h=command->grid_h;
    g_pending_image.grid_w=command->grid_w;
    g_pending_image.present=1;
    coli_serve_command_dispose(command);return 0;
}

static int serve_read_req(FILE *in,FILE *out,ServeReq *q,const char *active_id){
    ColiServeCommand command;
    ColiServeReadResult result=coli_serve_read_command(in,&q38_wire,&command);
    if(result==COLI_SERVE_READ_EOF||result==COLI_SERVE_READ_BAD_FRAME)return -1;
    if(result==COLI_SERVE_READ_NOMEM){coli_serve_write_error(out,command.id,"out of memory");return -1;}
    if(result==COLI_SERVE_READ_BAD_REQUEST){
        if(command.kind==COLI_SERVE_COMMAND_SUBMIT)
            coli_serve_write_error(out,command.id,"bad submit header");
        coli_serve_command_dispose(&command);return 0;
    }
    if(result!=COLI_SERVE_READ_OK)return 0;
    if(command.kind==COLI_SERVE_COMMAND_STOP||command.kind==COLI_SERVE_COMMAND_CANCEL){
        int active=active_id&&!strcmp(command.id,active_id);
        int control=active?(command.kind==COLI_SERVE_COMMAND_STOP?1:3):0;
        coli_serve_command_dispose(&command);return control;
    }
    if(command.kind==COLI_SERVE_COMMAND_IMAGE)return q38_serve_take_image(out,&command);
    if(command.kind!=COLI_SERVE_COMMAND_SUBMIT){coli_serve_command_dispose(&command);return 0;}
    if(active_id){
        coli_serve_write_error(out,command.id,"engine busy");
        coli_serve_command_dispose(&command);return 0;
    }
    /* Qwen3.8 owns one recurrent/KV state.  The gateway still sends the
     * common cache-slot field, so reject every slot except that sole slot
     * after the codec has consumed the complete frame. */
    if(command.slot!=0){
        coli_serve_write_error(out,command.id,"invalid cache slot");
        coli_serve_command_dispose(&command);return 0;
    }
    if(!q){coli_serve_command_dispose(&command);return 0;}
    snprintf(q->id,sizeof(q->id),"%s",command.id);
    q->slot=command.slot;
    q->max_tok=command.max_tokens;q->temp=command.temperature;q->top_p=command.top_p;
    q->payload=(char*)coli_serve_command_take_payload(&command);q->plen=(int)command.payload_bytes;
    q->logprobs=command.logprobs;q->pin=command.pin;
    coli_serve_command_dispose(&command);return 2;
}

static void serve_data(const char *id, const char *p, int n){
    if(n<=0) return;
    printf("DATA %s %d\n",id,n);
    fwrite(p,1,(size_t)n,stdout); fputc('\n',stdout); fflush(stdout);
}

/* Come serve_data ma con la coda numerica del canale logprobs. Emette anche a
 * n==0: un token che non chiude un carattere UTF-8 ha comunque il suo logprob,
 * e perderlo bucherebbe la sequenza proprio dove il conto deve tornare. */
static void serve_data_lp(const char *id, const char *p, int n, const char *tail){
    if(n<0) n=0;
    printf("DATA %s %d%s\n",id,n,tail?tail:"");
    if(n>0) fwrite(p,1,(size_t)n,stdout);
    fputc('\n',stdout); fflush(stdout);
}

#include "qwen36_sample.h"   /* serve_sample writes COLI_LOGIT_DUMP's [LOGITS] line itself */

/* The caller's pick when a verify's MTP / DFlash2 draft waits for it (spec_exact.h).
 * The drafts are settled by the caller's picks (q38_spec_step): a pick equal to the next
 * draft stands it. With the draft drawn from the drafter's q, the pick is the settle of that
 * row -- the draft with probability min(1, p/q), else a token of the residual, which is
 * never the draft -- so the emitted tokens follow p as a plain serve_sample would. With
 * an argmax draft the pick stays the plain serve_sample (the same rand() draws as
 * without drafts); the row only tells the gate what each rule would have kept. */
static int q38_spec_pick(Q38Spec *sp,const float *lo,int V,float temp,float top_p) {
    sp->temp=temp; sp->top_p=top_p;   /* the next verify drafts at the request's sampling */
    if(temp>0.f&&sp->q_ok&&sp->ahead_n&&sp->ahead_i<sp->ahead_n&&sp->ahead_src==SPEC_SRC_MTP){
        int i=sp->ahead_i;
        float *p=(float*)malloc((size_t)V*sizeof(float));
        if(p&&!spec_exact_target(p,lo,V,temp,top_p)){
            spec_soft_gate_observe(&g_q38_soft,p,V,&sp->q[i-1]);
            if(sp->drawn){
                coli_logit_dump(lo,V);
                double keep=q38_rand01(),res=q38_rand01();
                int kept,tok=spec_exact_settle(p,V,&sp->q[i-1],sp->ids[i],keep,res,&kept);
                g_q38_soft.drawn_drafts++; if(kept) g_q38_soft.drawn_kept++;
                free(p);
                return tok;
            }
        }
        free(p);
    }
    return serve_sample(lo,V,temp,top_p);
}

/* Chat turns end on <|im_end|>, base completions on <|endoftext|>. Resolve
 * both ids from the tokenizer's added_tokens: Qwen3.8's 248320-token vocab
 * puts them at 248044+, so the old hardcoded 151645 (the 151k-vocab Qwen id)
 * silently never matched and every serve turn ran into max_tok. Q38_EOS
 * still overrides for experiments. */
static int serve_eos_ids(int *ids,int cap,int config_eos,int vocab){
    int n=0;
    const char *override=getenv("Q38_EOS");
    if(override){
        char *end=NULL;errno=0;long value=strtol(override,&end,10);
        if(errno||end==override||*end||value<0||value>=vocab){
            fprintf(stderr,"Q38_EOS must be an integer in [0,%d)\n",vocab);exit(1);
        }
        ids[n++]=(int)value;return n;
    }
    for(int k=0;k<g_nspecial && n<cap;k++)
        if(!strcmp(g_sp_str[k],"<|im_end|>")||!strcmp(g_sp_str[k],"<|endoftext|>"))
            ids[n++]=g_sp_id[k];
    if(!n && config_eos>=0) ids[n++]=config_eos;
    return n;
}

/* ---------- one-slot hybrid prompt prefix -----------------------------
 *
 * Qwen3.8 has two different kinds of state.  DeltaNet and PLE carry a
 * recurrent state which generation mutates in place; QSA carries position-
 * indexed K/V/index rows which are append-only.  A prompt cache therefore
 * keeps a bounded snapshot of only the recurrent state and leaves the QSA
 * rows in the model's existing buffers.  Generation writes rows strictly
 * after the cached prompt, so those rows remain valid for the next turn.
 *
 * There is deliberately one process-local cache: the Qwen serve ABI exposes
 * one slot and the serve loop owns one Model.  This is not a second KV cache
 * and cannot grow with the number of requests.  The snapshot is published
 * only after the complete prompt has been evaluated; a cancelled/stopped
 * decode consequently cannot damage the prompt state that follows it. */
typedef struct {
    Model *owner;
    int valid;
    int layers;
    int vocab;
    size_t rec_cells;
    size_t conv_cells;
    size_t ple_cells;
    int *ids;
    int id_cap;
    int len;
    int pinned;     /* fotografia chiesta con SUBMIT pin=1: la tengono le
                     * richieste che la estendono, invece di sovrascriverla.
                     * Senza questo la seconda opzione di un menu cancella la
                     * fotografia costruita dalla prima e ogni opzione rifa il
                     * prompt intero: il riuso ci sarebbe ma non scatterebbe
                     * mai. */
    float *logits;
    float **dn_rec;
    float **dn_conv;
    float *ple_conv;
    int64_t ple_history[2];
    int ple_history_len;
    /* the MTP head where the prompt left it: its settled rows and the
     * streams still waiting for their next token (Model.mtp_*) */
    float *mtp_pend;
    int mtp_len, mtp_pend_n, mtp_pend_tok[Q38_SPEC_ROWS];
    int dev;   /* dn_rec, dn_conv and ple_conv still in the CUDA chain's copy (q38cc_snap_down): q38_prefix_settle */
} Q38PrefixCache;

static Q38PrefixCache g_q38_prefix;

/* La cache automatica sopra resta quella della chat: una sola, riscritta a
 * ogni prompt. Accanto sta un pool di scatti CHIESTI (SUBMIT pin=1), che non
 * si sovrascrivono a vicenda: i prefissi utili a un insieme chiuso sono
 * annidati (istruzioni, istruzioni+domanda) e con uno solo se ne perde sempre
 * uno. Due meccanismi separati perche' hanno due politiche diverse: uno
 * insegue l'ultimo prompt, l'altro tiene i punti di ritorno che il client ha
 * dichiarato. Vedi pin_pool.h. */
static int q38_prefix_geometry(const Model *m,size_t *rec_cells,
                               size_t *conv_cells,size_t *ple_cells);
static ColiPinPool g_q38_pins;
typedef struct { float **rec, **conv, *ple; int64_t ple_hist[2]; int ple_len; int n_layers;
                 float *mtp_pend; int mtp_len, mtp_pend_n, mtp_pend_tok[Q38_SPEC_ROWS]; } Q38PinState;

/* The MTP head's place in the sequence travels with every snapshot of the
 * recurrent state: its KV rows below mtp_len stay valid wherever the
 * model's rows do (the head only writes a row together with the row
 * after it), and the pending streams are what lets the next prompt's
 * first token reach it. */
static void q38_mtp_state_copy(Model *m, float *pend, int *len, int *pend_n,
                               int *pend_tok, int to_state){
    if(!m->mtp||!pend) return;
    size_t bytes=(size_t)Q38_SPEC_ROWS*m->c.hc_width*sizeof(float);
    size_t toks=(size_t)Q38_SPEC_ROWS*sizeof(int);
    if(to_state){
        memcpy(pend,m->mtp_pend,bytes);
        *len=m->mtp_len; *pend_n=m->mtp_pend_n; memcpy(pend_tok,m->mtp_pend_tok,toks);
    } else {
        memcpy(m->mtp_pend,pend,bytes);
        m->mtp_len=*len; m->mtp_pend_n=*pend_n; memcpy(m->mtp_pend_tok,pend_tok,toks);
    }
}

static void q38_pin_state_free(void *v){
    Q38PinState *st = (Q38PinState *)v;
    if (!st) return;
    for (int i = 0; i < st->n_layers; i++){
        if (st->rec)  free(st->rec[i]);
        if (st->conv) free(st->conv[i]);
    }
    free(st->rec); free(st->conv); free(st->ple); free(st->mtp_pend); free(st);
}

/* Copia la ricorrenza DeltaNet (piu le righe PLE) fra motore e scatto. */
static int q38_pin_state_copy(Model *m, Q38PinState **slot, int to_state){
    const Cfg *c = &m->c;
    size_t rec = 0, conv = 0, ple = 0;
    if (to_state) q38_dn_gpu_pull_all(m);   /* the card may be ahead of the host copy */
#ifdef COLI_VULKAN
    if (to_state) q38c_sync_host(m);   /* the dense chain keeps the newest state on the device */
#endif
#ifdef COLI_CUDA
    if (to_state) q38cc_sync_host(m);
#endif
    if (!q38_prefix_geometry(m, &rec, &conv, &ple)) return 0;
    Q38PinState *st = *slot;
    if (st && st->n_layers != c->layers){ q38_pin_state_free(st); st = NULL; }
    if (!st){
        if (!to_state) return 0;
        st = (Q38PinState *)calloc(1, sizeof(*st));
        if (!st) return 0;
        st->n_layers = c->layers;
        st->rec  = (float**)calloc((size_t)c->layers, sizeof(float*));
        st->conv = (float**)calloc((size_t)c->layers, sizeof(float*));
        if (!st->rec || !st->conv){ q38_pin_state_free(st); return 0; }
        for (int i = 0; i < c->layers; i++){
            if (c->is_attn[i]) continue;
            st->rec[i]  = (float*)malloc(rec * sizeof(float));
            st->conv[i] = (float*)malloc(conv * sizeof(float));
            if (!st->rec[i] || !st->conv[i]){ q38_pin_state_free(st); return 0; }
        }
        if (ple){
            st->ple = (float*)malloc(ple * sizeof(float));
            if (!st->ple){ q38_pin_state_free(st); return 0; }
        }
        if (m->mtp){
            st->mtp_pend = (float*)malloc((size_t)Q38_SPEC_ROWS * c->hc_width * sizeof(float));
            if (!st->mtp_pend){ q38_pin_state_free(st); return 0; }
        }
        *slot = st;
    }
    /* the layers on the team: a copy's 30 states into fresh pages took 20-25 ms on one core (Qwen4-35B-A3B) */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < c->layers; i++){
        if (c->is_attn[i] || !st->rec[i]) continue;
        if (to_state){
            memcpy(st->rec[i],  m->DN_rec[i],  rec * sizeof(float));
            memcpy(st->conv[i], m->DN_conv[i], conv * sizeof(float));
        } else {
            memcpy(m->DN_rec[i],  st->rec[i],  rec * sizeof(float));
            memcpy(m->DN_conv[i], st->conv[i], conv * sizeof(float));
        }
    }
    if (ple && st->ple){
        if (to_state){
            memcpy(st->ple, m->PLE_conv_state, ple * sizeof(float));
            st->ple_len = m->ple_history_len;
            memcpy(st->ple_hist, m->ple_history, sizeof(st->ple_hist));
        } else {
            memcpy(m->PLE_conv_state, st->ple, ple * sizeof(float));
            m->ple_history_len = st->ple_len;
            memcpy(m->ple_history, st->ple_hist, sizeof(st->ple_hist));
        }
    }
    q38_mtp_state_copy(m, st->mtp_pend, &st->mtp_len, &st->mtp_pend_n, st->mtp_pend_tok, to_state);
    if (!to_state) q38_dn_gpu_invalidate(m);   /* restored on the host: the card's copy is from another prompt */
#ifdef COLI_VULKAN
    if (!to_state) q38c_host_wrote(m, 0);   /* up to the device before the next chain step */
#endif
#ifdef COLI_CUDA
    if (!to_state) q38cc_host_wrote(m, 0);
#endif
    return 1;
}

static int q38_size_mul(size_t left,size_t right,size_t *out){
    if(!out||(right&&left>SIZE_MAX/right))return 0;
    *out=left*right;return 1;
}

static int q38_prefix_geometry(const Model *m,size_t *rec_cells,
                               size_t *conv_cells,size_t *ple_cells){
    if(!m||!rec_cells||!conv_cells||!ple_cells||m->c.layers<1||
       m->c.layers>Q38_MAX_LAYERS||m->c.vocab<1||!m->c.is_attn)return 0;
    const Cfg *c=&m->c;size_t rec=0,conv=0,ple=0,cells=0;
    if(c->dn_vheads<=0||c->dn_kdim<=0||c->dn_vdim<=0||
       c->dn_conv_dim<=0||c->dn_convk<2)return 0;
    if(!q38_size_mul((size_t)c->dn_vheads,(size_t)c->dn_kdim,&cells)||
       !q38_size_mul(cells,(size_t)c->dn_vdim,&cells))return 0;
    rec=cells;
    if(!q38_size_mul((size_t)c->dn_conv_dim,(size_t)(c->dn_convk-1),&cells))return 0;
    conv=cells;
    if(c->ple_layer>=0&&c->ple_layer<c->layers){
        if(c->hc_width<=0||c->ple_convk<2||c->ngram_size<=0||
           !q38_size_mul((size_t)c->hc_width,(size_t)(c->ple_convk-1),&cells)||
           !q38_size_mul(cells,(size_t)c->ngram_size,&ple))return 0;
        if(!m->PLE_conv_state||!m->ple_history)return 0;
    }
    *rec_cells=rec;*conv_cells=conv;*ple_cells=ple;return 1;
}

static void q38_prefix_cache_dispose(Q38PrefixCache *cache){
    if(!cache)return;
    if(cache->dn_rec)for(int i=0;i<cache->layers;i++)free(cache->dn_rec[i]);
    if(cache->dn_conv)for(int i=0;i<cache->layers;i++)free(cache->dn_conv[i]);
    free(cache->dn_rec);free(cache->dn_conv);free(cache->ple_conv);free(cache->mtp_pend);
    free(cache->ids);free(cache->logits);memset(cache,0,sizeof(*cache));
}

static void q38_prefix_cache_invalidate(void){
    g_q38_prefix.valid=0;g_q38_prefix.len=0;g_q38_prefix.pinned=0;
}

static int q38_prefix_cache_layout(Model *m){
    if(!m)return 0;
    size_t rec=0,conv=0,ple=0;
    if(!q38_prefix_geometry(m,&rec,&conv,&ple))return 0;
    if(g_q38_prefix.owner!=m||g_q38_prefix.layers!=m->c.layers||
       g_q38_prefix.vocab!=m->c.vocab||g_q38_prefix.rec_cells!=rec||
       g_q38_prefix.conv_cells!=conv||g_q38_prefix.ple_cells!=ple){
        q38_prefix_cache_dispose(&g_q38_prefix);g_q38_prefix.owner=m;
        g_q38_prefix.layers=m->c.layers;g_q38_prefix.vocab=m->c.vocab;
        g_q38_prefix.rec_cells=rec;g_q38_prefix.conv_cells=conv;
        g_q38_prefix.ple_cells=ple;
    }
    if(m->mtp&&!g_q38_prefix.mtp_pend){
        g_q38_prefix.mtp_pend=(float*)malloc((size_t)Q38_SPEC_ROWS*m->c.hc_width*sizeof(float));
        if(!g_q38_prefix.mtp_pend){q38_prefix_cache_dispose(&g_q38_prefix);return 0;}
    }
    if(g_q38_prefix.dn_rec&&g_q38_prefix.dn_conv&&g_q38_prefix.logits&&
       (!ple||g_q38_prefix.ple_conv))return 1;
    size_t logits_bytes=0;
    if(!q38_size_mul((size_t)m->c.vocab,sizeof(float),&logits_bytes))return 0;
    g_q38_prefix.dn_rec=(float**)calloc((size_t)m->c.layers,sizeof(float*));
    g_q38_prefix.dn_conv=(float**)calloc((size_t)m->c.layers,sizeof(float*));
    g_q38_prefix.logits=(float*)malloc(logits_bytes);
    if(!g_q38_prefix.dn_rec||!g_q38_prefix.dn_conv||!g_q38_prefix.logits){
        q38_prefix_cache_dispose(&g_q38_prefix);return 0;
    }
    for(int i=0;i<m->c.layers;i++)if(!m->c.is_attn[i]){
        if(!m->DN_rec[i]||!m->DN_conv[i]||
           (g_q38_prefix.rec_cells>SIZE_MAX/sizeof(float))||
           (g_q38_prefix.conv_cells>SIZE_MAX/sizeof(float)))
            {q38_prefix_cache_dispose(&g_q38_prefix);return 0;}
        g_q38_prefix.dn_rec[i]=(float*)malloc(g_q38_prefix.rec_cells*sizeof(float));
        g_q38_prefix.dn_conv[i]=(float*)malloc(g_q38_prefix.conv_cells*sizeof(float));
        if(!g_q38_prefix.dn_rec[i]||!g_q38_prefix.dn_conv[i]){
            q38_prefix_cache_dispose(&g_q38_prefix);return 0;
        }
    }
    if(ple){
        if(g_q38_prefix.ple_cells>SIZE_MAX/sizeof(float)){
            q38_prefix_cache_dispose(&g_q38_prefix);return 0;
        }
        g_q38_prefix.ple_conv=(float*)malloc(g_q38_prefix.ple_cells*sizeof(float));
        if(!g_q38_prefix.ple_conv){q38_prefix_cache_dispose(&g_q38_prefix);return 0;}
    }
    return 1;
}

static int q38_prefix_ids_reserve(int len){
    if(len<1||(size_t)len>SIZE_MAX/sizeof(int))return 0;
    if(g_q38_prefix.ids&&len<=g_q38_prefix.id_cap)return 1;
    size_t bytes=(size_t)len*sizeof(int);int *ids=(int*)malloc(bytes);
    if(!ids)return 0;
    if(g_q38_prefix.ids&&g_q38_prefix.len>0)
        memcpy(ids,g_q38_prefix.ids,(size_t)g_q38_prefix.len*sizeof(int));
    free(g_q38_prefix.ids);g_q38_prefix.ids=ids;g_q38_prefix.id_cap=len;return 1;
}

/* the snapshot's arrays filled where the CUDA chain still holds them (Q38PrefixCache.dev); a
 * snapshot the device lost is no snapshot */
static void q38_prefix_settle(Model *m){
#ifdef COLI_CUDA
    if(g_q38_prefix.dev&&g_q38_prefix.owner==m&&
       !q38cc_snap_take(m,g_q38_prefix.dn_rec,g_q38_prefix.dn_conv,g_q38_prefix.ple_conv))g_q38_prefix.valid=0;
#else
    (void)m;
#endif
    g_q38_prefix.dev=0;
}

static void q38_prefix_copy_state(Model *m,int to_cache){
    int dev=0;   /* the CUDA chain's frame copies the device's state down (q38cc_snap_down) */
    if(!to_cache)q38_prefix_settle(m);
#ifdef COLI_CUDA
    if(to_cache)dev=q38cc_snap_down(m);
#endif
    g_q38_prefix.dev=dev;
    if(!dev){
    if(to_cache)q38_dn_gpu_pull_all(m); else q38_dn_gpu_invalidate(m);
#ifdef COLI_VULKAN
    if(to_cache)q38c_sync_host(m);
    else q38c_host_wrote(m,0);
#endif
#ifdef COLI_CUDA
    if(to_cache)q38cc_sync_host(m);
    else q38cc_host_wrote(m,0);
#endif
    }
    #pragma omp parallel for schedule(static) if(!dev)
    for(int i=0;i<m->c.layers;i++)if(!dev&&!m->c.is_attn[i]){
        float *rec=to_cache?g_q38_prefix.dn_rec[i]:m->DN_rec[i];
        float *conv=to_cache?g_q38_prefix.dn_conv[i]:m->DN_conv[i];
        const float *src_rec=to_cache?m->DN_rec[i]:g_q38_prefix.dn_rec[i];
        const float *src_conv=to_cache?m->DN_conv[i]:g_q38_prefix.dn_conv[i];
        memcpy(rec,src_rec,g_q38_prefix.rec_cells*sizeof(float));
        memcpy(conv,src_conv,g_q38_prefix.conv_cells*sizeof(float));
    }
    if(g_q38_prefix.ple_cells){
        if(to_cache){
            if(!dev)memcpy(g_q38_prefix.ple_conv,m->PLE_conv_state,
                           g_q38_prefix.ple_cells*sizeof(float));
            g_q38_prefix.ple_history_len=m->ple_history_len;
            memcpy(g_q38_prefix.ple_history,m->ple_history,sizeof(g_q38_prefix.ple_history));
        }else{
            memcpy(m->PLE_conv_state,g_q38_prefix.ple_conv,
                   g_q38_prefix.ple_cells*sizeof(float));
            m->ple_history_len=g_q38_prefix.ple_history_len;
            memcpy(m->ple_history,g_q38_prefix.ple_history,sizeof(g_q38_prefix.ple_history));
        }
    }
    q38_mtp_state_copy(m,g_q38_prefix.mtp_pend,&g_q38_prefix.mtp_len,&g_q38_prefix.mtp_pend_n,
                       g_q38_prefix.mtp_pend_tok,to_cache);
}

static int q38_prefix_cache_save(Model *m,const int *ids,int len,const float *logits,
                                 int pinned){
    if(!m||!ids||len<1||!logits||!q38_prefix_cache_layout(m)||
       !q38_prefix_ids_reserve(len))return 0;
    memcpy(g_q38_prefix.ids,ids,(size_t)len*sizeof(int));
    memcpy(g_q38_prefix.logits,logits,(size_t)m->c.vocab*sizeof(float));
    q38_prefix_copy_state(m,1);g_q38_prefix.len=len;g_q38_prefix.valid=1;
    g_q38_prefix.pinned=pinned;return 1;
}

/* Restore only when the complete cached prompt is an exact prefix.  A shorter
 * request would require rewinding append-only QSA rows and is therefore a
 * safe miss; equality is useful because the saved prompt logits let the
 * caller enter decode without feeding the final prompt token twice. */
static int q38_prefix_restore(Model *m,const int *ids,int len){
    if(!m||!ids||len<1||!g_q38_prefix.valid||g_q38_prefix.owner!=m||
       g_q38_prefix.len<1||g_q38_prefix.len>len||
       memcmp(g_q38_prefix.ids,ids,(size_t)g_q38_prefix.len*sizeof(int))||
       !kv_prefix_holds(&m->kvp,g_q38_prefix.ids,g_q38_prefix.len))return 0;
    q38_prefix_copy_state(m,0);m->kv_len=g_q38_prefix.len;
    m->kvp.len=g_q38_prefix.len;
    q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,m->kv_len,m->c.idx_ratio);
    return g_q38_prefix.len;
}

static const float *q38_prefix_cached_logits(Model *m){
    return m&&g_q38_prefix.valid&&g_q38_prefix.owner==m?g_q38_prefix.logits:NULL;
}

static void q38_prefix_cache_release(Model *m){
    if(!m||g_q38_prefix.owner!=m)return;
    q38_prefix_cache_dispose(&g_q38_prefix);
}

/* Allocate the complete served QSA bank once, before READY.  Prefix reuse
 * relies on append-only position rows; one planned allocation both preserves
 * those rows and avoids a growth peak containing the old and new banks at the
 * same time.  An initialized serve model is therefore never grown in place. */
static int q38_serve_ensure_kv(Model *m,int capacity){
    if(!m||capacity<1)return 0;
    if(m->kv_cap>0)return m->K&&m->kv_cap>=capacity;
    m->max_t=capacity;ensure_kv(m);
    return m->K&&m->kv_cap>=capacity;
}

static double q38_cache_hit_percent(uint64_t hits,uint64_t misses){
    double total=(double)hits+(double)misses;
    return total?100.0*(double)hits/total:0.0;
}

static int q38_format_prof(char *out,size_t capacity,double wall_s,int prompt_tokens,
                            int completion_tokens,const Q38Timers *timers){
    double expert_read=timers->seconds[Q38_TM_EXPERT_READ];
    double fp8_expand=timers->seconds[Q38_TM_FP8_EXPAND];
    double expert_compute=timers->seconds[Q38_TM_ROUTED_EXPERT]+
                          timers->seconds[Q38_TM_SHARED_EXPERT];
    double attention=timers->seconds[Q38_TM_DELTANET]+
                     timers->seconds[Q38_TM_QSA_INDEX]+
                     timers->seconds[Q38_TM_QSA_ATTENTION];
    int count=snprintf(out,capacity,
        "PROF %.3f %d %d %.3f %.3f %.3f %.3f %.3f %llu\n",
        wall_s,prompt_tokens,completion_tokens,expert_read,
        expert_read+fp8_expand,expert_compute,attention,
        timers->seconds[Q38_TM_LM_HEAD],
        (unsigned long long)timers->forwards);
    return count>=0&&(size_t)count<capacity?count:-1;
}

/* ---------- dashboard protocol: EMAP / HITS ----------
 * Same stdout lines colibri.c emits for the web dashboard's Brain tab. Every
 * layer here is a MoE layer, so rows are all layers, columns the experts.
 * EMAP: one byte per expert as two hex digits, tier<<6 | heat (tier 1 =
 * resident in the layer cache; heat 0, no usage counter here). Printed after
 * READY and STAT, and again after every turn. HITS: one bit per expert routed
 * in the turn, packed 8 per hex pair, printed after DONE next to PROF. */
/* EMAP's tier 2, an expert on the GPU: the Vulkan tier's, or the CUDA tier's, or the CUDA chain's own
 * slots where it holds the arena (q38cc_promote_init). It read the Vulkan tier only, so the maps of the
 * chat page and coli tui showed a CUDA card's experts as in RAM or on the disk ("VRAM 0%"). */
static int q38_emap_on_card(Model *m,int i,int e){
    if(vkt_resident(i,e))return 1;
#ifdef COLI_CUDA
    Q38CChain *ch=q38cc_of(m);
    if(ch&&ch->ok&&ch->own&&ch->vslot)return ch->vslot[(size_t)i*m->c.experts+e]>=0;
    return qt_is_resident(i,e);
#else
    (void)m;return 0;
#endif
}
/* EMAP's tier 1 also for the CUDA chain's host pool: page-locked RAM the card reads over the bus
 * (q38cc_pool_init), where the experts the card leaves live when the RAM cache holds none of them */
static int q38_emap_in_pool(Model *m,int i,int e){
#ifdef COLI_CUDA
    Q38CChain *ch=q38cc_of(m);
    return ch&&ch->ok&&ch->pool_of&&ch->pool_of[(size_t)i*m->c.experts+e]>=0;
#else
    (void)m;(void)i;(void)e;return 0;
#endif
}
static void serve_emap(Model *m){
    const Cfg *c=&m->c; int E=c->experts, rows=c->layers;
    char *hex=(char*)malloc((size_t)rows*E*2+1); int w=0;
    for(int i=0;i<rows;i++){
        LCache *lc=&m->cache[i];
        for(int e=0;e<E;e++){
            int si=lc->by_expert?lc->by_expert[e]:-1;
            int b=(q38_emap_on_card(m,i,e)?2:(si>=0&&si<lc->n&&lc->slots[si].eid==e)||q38_emap_in_pool(m,i,e)?1:0)<<6;   /* 2 on the GPU, 1 in RAM */
            hex[w++]="0123456789abcdef"[b>>4]; hex[w++]="0123456789abcdef"[b&15];
        }
    }
    hex[w]=0;
    printf("EMAP %d %d %s\n",rows,E,hex); fflush(stdout); free(hex);
}
static void serve_hits(Model *m){
    const Cfg *c=&m->c; int E=c->experts, rows=c->layers;
    if(!m->ehit)q38_ehit_mark(m,-1,-1);   /* a turn that routed nothing still reports a bitmap: all zero */
    int nb=(rows*E+7)/8; uint8_t *bm=(uint8_t*)calloc((size_t)nb,1); int bit=0;
    for(int i=0;i<rows;i++)
        for(int e=0;e<E;e++,bit++)
            if(m->ehit[i][e]){ bm[bit>>3]|=(uint8_t)(1<<(bit&7)); m->ehit[i][e]=0; }
    char *hex=(char*)malloc((size_t)nb*2+1); int w=0;
    for(int b=0;b<nb;b++){ hex[w++]="0123456789abcdef"[bm[b]>>4]; hex[w++]="0123456789abcdef"[bm[b]&15]; }
    hex[w]=0;
    printf("HITS %d %d %s\n",rows,E,hex); fflush(stdout); free(hex); free(bm);
}

/* HITL: the experts routed since the previous frame, written after every token the decode
 * loop emits, so the chat page and the dashboard light them up while the answer is being
 * written (openai_server.py's /experts?since=N). Each index is layer*experts+expert as four
 * hex digits; nothing is written when nothing was routed (the later tokens of an MTP step
 * share its forward). The per-turn HITS frame is unaffected. COLI_HITS_LIVE=0 turns it off. */
static void serve_hits_live(Model *m){
    static int enabled=-1;
    if(enabled<0){const char *e=getenv("COLI_HITS_LIVE");enabled=!(e&&*e&&atoi(e)==0);}
    uint8_t *es=m->estep;
    if(!enabled||!es)return;
    const Cfg *c=&m->c; size_t n=(size_t)c->layers*c->experts, k=0;
    for(size_t i=0;i<n;i++)k+=es[i]!=0;
    if(!k||n>65536)return;
    char *line=(char*)malloc(k*4+8); size_t w=0;
    if(!line)return;
    memcpy(line,"HITL ",5); w=5;
    for(size_t i=0;i<n;i++)if(es[i]){
        es[i]=0;
        for(int s=12;s>=0;s-=4)line[w++]="0123456789abcdef"[(i>>s)&15];
    }
    line[w++]=10;
    fwrite(line,1,w,stdout); fflush(stdout); free(line);
}

/* The generation budget a request gets. max_tokens is a CEILING, not a
 * target (#260/#382, the rule GLM and DeepSeek V4 already apply): the prompt
 * must fit with room for one token (none for a read-only logprobs request,
 * docs/systemone.md), and the budget is then clamped to what the context can hold.
 * Returns the budget, or -1 when the PROMPT does not fit. Refusing when
 * prompt + budget exceeded the context (#1641) turned the gateway's default
 * output budget -- 8192 here, the whole default context -- into a 400 on
 * every message of `coli chat` and on every request without max_tokens. */
static int q38_serve_budget(int np, int max_tok, int max_ctx, int read_only){
    if (np < 1) return -1;
    int room = max_ctx - np;
    if (read_only) return room < 0 ? -1 : (max_tok < room ? max_tok : room);
    if (room < 1) return -1;
    return max_tok > room ? room : max_tok;
}

/* When a request was accepted, and the counters then: the DONE and PROF frames
 * report the request's share from them. The prefill_* fields are the same counters
 * when the prompt had been read, where COLI_TIMERS=1 splits the request. */
typedef struct {
    double started; uint64_t hits, misses; Q38Timers timers; QtCounters qt;
    uint64_t prefill_hits, prefill_misses; Q38Timers prefill_timers; QtCounters prefill_qt;
    unsigned long long mask[3], prefill_mask[3];   /* Q38_EXPERT_MASK's counters (q38_mask_snap) */
} Q38ReqClock;

/* Q38_EXPERT_MASK: a request's routed picks of masked layers, those outside the mask (they miss
 * when every allowed expert is resident) and TAU's replacements, prefill and decode;
 * Q38_ROUTE_TAU: the picks VRAM did not hold and it kept, and those it replaced */
static void q38_mask_request(const Q38ReqClock *clk,const char *id){
    if(!g_q38_mask&&!(g_q38_route_tau>0))return;
    unsigned long long now[3];q38_mask_snap(now);
    const unsigned long long *b=clk->mask,*p=clk->prefill_mask;
    fprintf(stderr,"%s request %s: routed prefill %llu, decode %llu | %s prefill %llu, decode %llu | "
            "replaced prefill %llu, decode %llu\n",g_q38_mask?"[mask]":"[route-tau]",id,p[0]-b[0],now[0]-p[0],
            g_q38_mask?"outside the mask":"not in VRAM, kept",p[1]-b[1],now[1]-p[1],p[2]-b[2],now[2]-p[2]);
}

static QtCounters q38_qt_delta(const QtCounters *after,const QtCounters *before){
    QtCounters d={after->hits-before->hits,after->miss-before->miss,after->uploads-before->uploads,
                  after->swaps-before->swaps,after->q_full_skips-before->q_full_skips};
    return d;
}

/* Where a request's routed experts came from, the prompt ([0]) and the decode ([1]) apart:
 * the RAM cache's hits and disk reads, and with the VRAM tier on its hit rate (a tier miss is
 * an expert the CPU computed). One line with its newline; -1 when it does not fit. */
static int q38_format_expert_split(char *out,size_t capacity,const char *id,const uint64_t ram_hits[2],
                                   const uint64_t ram_misses[2],int tier_on,const QtCounters tier[2]){
    int n=snprintf(out,capacity,"[qwen38] request %s experts: prefill RAM %llu hits, %llu disk | "
                   "decode RAM %llu hits, %llu disk",id,(unsigned long long)ram_hits[0],
                   (unsigned long long)ram_misses[0],(unsigned long long)ram_hits[1],
                   (unsigned long long)ram_misses[1]);
    if(n>=0&&(size_t)n<capacity&&tier_on)
        n+=snprintf(out+n,capacity-(size_t)n," | VRAM hit rate: prefill %.1f %% (%llu hits, %llu CPU), "
                    "decode %.1f %% (%llu hits, %llu CPU) | uploads %llu, swaps %llu, q_skips %llu",
                    q38_cache_hit_percent(tier[0].hits,tier[0].miss),(unsigned long long)tier[0].hits,
                    (unsigned long long)tier[0].miss,q38_cache_hit_percent(tier[1].hits,tier[1].miss),
                    (unsigned long long)tier[1].hits,(unsigned long long)tier[1].miss,
                    (unsigned long long)(tier[0].uploads+tier[1].uploads),
                    (unsigned long long)(tier[0].swaps+tier[1].swaps),
                    (unsigned long long)(tier[0].q_full_skips+tier[1].q_full_skips));
    if(n>=0&&(size_t)n+1<capacity){out[n++]='\n';out[n]=0;return n;}
    return -1;
}

/* COLI_TIMERS=1, after a request's "request" bank: its prefill and decode banks and where its
 * experts came from. The process-wide prefill/decode banks (tm_report) print only at exit,
 * which a serve process stopped by its gateway never reaches. */
static void q38_report_request_split(const Model *m,const Q38ReqClock *clk,const char *id){
    if(!q38_tm_enabled())return;
    Q38Timers prefill=q38_tm_delta(&clk->prefill_timers,&clk->timers);
    Q38Timers decode=q38_tm_delta(&m->timers,&clk->prefill_timers);
    q38_tm_report_bank(&prefill,"request prefill");
#ifdef Q38_METAL
    q38m_report();
#endif
    q38_tm_report_bank(&decode,"request decode");   /* ms/forward here = per decode step */
    QtCounters now,tier[2];int tier_on=qt_counters(&now);
    tier[0]=q38_qt_delta(&clk->prefill_qt,&clk->qt);tier[1]=q38_qt_delta(&now,&clk->prefill_qt);
    uint64_t ram_hits[2]={clk->prefill_hits-clk->hits,m->hits-clk->prefill_hits};
    uint64_t ram_misses[2]={clk->prefill_misses-clk->misses,m->miss-clk->prefill_misses};
    char line[512];
    if(q38_format_expert_split(line,sizeof line,id,ram_hits,ram_misses,tier_on,tier)>0)fputs(line,stderr);
}

/* A request's prompt into the conversation the Model holds: its tokens and image,
 * the budget, ACCEPT, the pins and the prefix cache, the prefill and its read-out.
 * 1 with the prompt's ids and the logits after it; 0 when the request ended here,
 * its ERROR frame written. serve_one and serve_mux start every request here. */
/* A served prompt in segments, so that a STOP or CANCEL arriving while it is read stops the
 * reading instead of waiting for its end (a 40,000-token prompt took about 17 minutes on an
 * 8-core CPU, and a client that gave up kept the engine busy all that time).
 *
 * Between two segments the state is the prompt read so far, recorded in the kv_prefix as any
 * step leaves it, so a request that sends the same conversation again reuses all of it. On
 * the CPU's layers the control is also polled before every layer (g_q38_breaker): a stop
 * there puts back the recurrent state copied at the segment's start, and the rows the segment
 * wrote are a stale tail. Segment boundaries change no result: the attention rows, the
 * DeltaNet recurrence and the MoE routing are per row and in row order (qwen38_core.h).
 *
 * A chain takes segments of 8192 rows, the size of its own layer-by-layer segments, and checks
 * between two layers (layer by layer) or two chunks inside them; it then declines the step,
 * the CPU's loop sees the stop before its first layer, and the copy goes back here too. An
 * echo (logprobs) and a prompt with an image are read in one call, as before.
 * COLI_PROMPT_SEGMENT sets the rows (2048 on the CPU, 8192 for a chain). */
static int q38_prompt_poll(ColiPromptBreak *b){   /* control: 1 STOP, 3 CANCEL (serve_read_req) */
    while(!b->control&&!b->eof&&coli_stdin_readable()){
        int r=serve_read_req(stdin,stdout,NULL,b->id);
        if(r<0)b->eof=1;
        else if(r==1||r==3)b->control=r;
    }
    return b->control!=0;
}
/* ids[from..np) at position from. NULL when a control stopped it (ctl->control says which).
 * ctl NULL (the multiplexed loop, which owns its command stream): the same segments, no poll.
 * One forward holds a segment's rows, never the context's: the planner prices that
 * (family_registry.py, _qwen38_prompt_rows). */
static float *q38_serve_prefill(Model *m,const int *ids,int from,int np,ColiPromptBreak *ctl){
    int chain=0;
#ifdef COLI_VULKAN
    chain|=g_vk_chain!=0;
#endif
#ifdef COLI_CUDA
    chain|=g_cuda_chain!=0;
#endif
    if(g_echo_k>0||(m->vis_map&&m->vis_rows_n>0))return step(m,ids+from,np-from,from);
    /* a chain's segment is the one its own layer-by-layer prompt takes (q38cc_lm_rows), so it
     * does the same work as when it took the prompt in one call */
    const int seg=coli_prompt_segment_rows(chain?8192:2048);
    /* Q38_PLE_AHEAD: the PLE rows read on a thread while the forwards run (q38_pla_start), a quarter
     * segment at a time and one segment ahead. The forwards are the ones below either way (their row
     * counts pick the chain's path, and so its arithmetic); each waits for its rows chunk by chunk where
     * it reads them (q38_pla_need), so the first one waits for its first piece, not its segment */
    const int piece=(seg+3)/4;
    if(np-from>piece)q38_pla_start(m,ids+from,np-from,piece,seg+piece,chain);
    if(!ctl){
        float *lo=NULL;
        for(int at=from;at<np;){
            int n=np-at<seg?np-at:seg;
            float *next=step(m,ids+at,n,at);
            free(lo);lo=next;
            if(!next)break;
            at+=n;
        }
        q38_pla_end();
        return lo;
    }
    Q38PinState *st=NULL;
    float *lo=NULL;
    for(int at=from;at<np;){
        if(coli_prompt_poll(ctl)){free(lo);lo=NULL;break;}
        int n=np-at<seg?np-at:seg;
        /* the state at the segment's start (from the device too, for a chain), so a stop inside
         * the segment can put it back; none where the CUDA chain takes it in one chunk, which a
         * stop finds before it starts or not at all (a 470-token prompt's copy of the DeltaNet
         * state from the card took 10 ms before its first layer). At the prompt's start it is the
         * empty state both callers reset to, which a stop puts back by resetting again: no copy
         * (Qwen3.8-Flash-Next's 118 MB into fresh pages, 30 ms of a 4180-token prompt) */
        int one=0;
#ifdef COLI_CUDA
        one=q38cc_one_chunk(m,n);
#endif
        const int empty=!one&&at==0;
        if(!one&&(empty||q38_pin_state_copy(m,&st,1)))g_coli_prompt_break=ctl;
        float *next=step(m,ids+at,n,at);
        g_coli_prompt_break=NULL;
        if(!next){
            if(empty)reset_recurrent(m);
            else q38_pin_state_copy(m,&st,0);
            free(lo);lo=NULL;break;
        }
        free(lo);lo=next;at+=n;
    }
    q38_pla_end();
    q38_pin_state_free(st);
    return lo;
}

/* ---- a long conversation parked for a short request -------------------------------- */
/* A client's short request between two turns of a conversation (Hermes asks for its title
 * after the first) leaves the conversation after a few tokens and would take the only state
 * there is: the conversation's next turn then reads every token again (Qwen3.8 IQ2_XS on the
 * CUDA chain: 14,785 tokens, 86 s). The conversation is parked instead: its tokens, its
 * recurrent state (a pin's copy) and the K/V and index rows the request may write over; the
 * request runs from the start; when its turn ends the conversation is back as it was, and its
 * next turn reads only what is new. One conversation at a time (serve_one), a held one of at
 * least Q38_PARK_MIN tokens (COLI_PARK_MIN sets another), a request shorter than it with what
 * it may write; COLI_PARK=0 never parks. */
#define Q38_PARK_MIN 1024
#define Q38_PARK_GEN 4096    /* the request's tokens whose rows are kept apart: past them it is not a short one */
static struct { int on, len, kv_len, rows, nl; int *fed; Q38PinState *st; Q38Kv **K, **V; float **IK;
                Q38PrefixCache snap; } g_q38_park;   /* snap: the conversation's prompt-end snapshot, kept too */

static void q38_park_free_rows(void){
    for(int i=0;i<g_q38_park.nl;i++){
        if(g_q38_park.K)free(g_q38_park.K[i]);
        if(g_q38_park.V)free(g_q38_park.V[i]);
        if(g_q38_park.IK)free(g_q38_park.IK[i]);
    }
    free(g_q38_park.K);free(g_q38_park.V);free(g_q38_park.IK);free(g_q38_park.fed);
    g_q38_park.K=g_q38_park.V=NULL;g_q38_park.IK=NULL;g_q38_park.fed=NULL;g_q38_park.nl=0;g_q38_park.on=0;
}
/* rows [0, n) of an attention layer's K, V (head by head) and index keys, between the cache and a copy */
static void q38_park_rows(Model *m,int i,int n,int out){
    const Cfg *c=&m->c;const size_t D=(size_t)c->head_dim,ID=(size_t)c->idx_dim*sizeof(float);   /* ID in bytes */
    const size_t es=q38_kv_es();   /* the caches' elements: halves or floats, a park's as the Model's */
    for(int h=0;h<c->kv_heads;h++){
        void *k=q38_kv_at(m->K[i],(size_t)h*m->kv_cap*D),*v=q38_kv_at(m->V[i],(size_t)h*m->kv_cap*D);
        void *pk=q38_kv_at(g_q38_park.K[i],(size_t)h*n*D),*pv=q38_kv_at(g_q38_park.V[i],(size_t)h*n*D);
        if(out){memcpy(pk,k,(size_t)n*D*es);memcpy(pv,v,(size_t)n*D*es);}
        else{memcpy(k,pk,(size_t)n*D*es);memcpy(v,pv,(size_t)n*D*es);}
    }
    if(out)memcpy(g_q38_park.IK[i],m->IK[i],(size_t)n*ID);
    else memcpy(m->IK[i],g_q38_park.IK[i],(size_t)n*ID);
}
static int q38_park_spec_pad(const Model *m){
    const int lk=q38_env_positive_int("COLI_LOOKUP_DRAFTS",5,Q38_SPEC_ROWS-1);
    return (m->mtp||q38_df_on())?Q38_SPEC_ROWS:(1+lk);
}
static void q38_park(Model *m,int np,int max_tok){
    const char *e=getenv("COLI_PARK"),*mn=getenv("COLI_PARK_MIN");
    const int spec_pad=q38_park_spec_pad(m);
    const int H=m->kvp.len,gen=max_tok<Q38_PARK_GEN?max_tok:Q38_PARK_GEN,least=mn&&atoi(mn)>0?atoi(mn):Q38_PARK_MIN;
    if((e&&*e=='0')||g_q38_park.on||!m->kvp.fed||m->kvp.tainted||H<least||m->kv_len!=H||
       g_pending_image.present||np+gen+spec_pad>=H)return;
#ifdef COLI_CUDA
    if(g_q38_kv_defer)q38cc_bank_back(m);   /* Q38_KV_HOSTBANK=0: parking copies host rows, so bring the bank back first */
#endif
    const Cfg *c=&m->c;const int L=q38_layer_rows(m),n=np+gen+spec_pad;
    const size_t D=(size_t)c->head_dim,ID=(size_t)c->idx_dim;
    g_q38_park.nl=L;
    g_q38_park.K=(Q38Kv**)calloc((size_t)L,sizeof(Q38Kv*));g_q38_park.V=(Q38Kv**)calloc((size_t)L,sizeof(Q38Kv*));
    g_q38_park.IK=(float**)calloc((size_t)L,sizeof(float*));g_q38_park.fed=(int*)malloc((size_t)H*sizeof(int));
    int ok=g_q38_park.K&&g_q38_park.V&&g_q38_park.IK&&g_q38_park.fed;
    for(int i=0;ok&&i<L;i++){
        if(!m->K[i])continue;
        g_q38_park.K[i]=q38_kv_alloc((size_t)c->kv_heads*n*D);
        g_q38_park.V[i]=q38_kv_alloc((size_t)c->kv_heads*n*D);
        g_q38_park.IK[i]=(float*)malloc((size_t)n*ID*sizeof(float));
        ok=g_q38_park.K[i]&&g_q38_park.V[i]&&g_q38_park.IK[i];
        if(ok)q38_park_rows(m,i,n,1);
    }
    /* the recurrent state from the device too, before anything of the request runs */
    ok=ok&&q38_pin_state_copy(m,&g_q38_park.st,1);
    if(!ok){q38_park_free_rows();return;}
    memcpy(g_q38_park.fed,m->kvp.fed,(size_t)H*sizeof(int));
    g_q38_park.len=H;g_q38_park.kv_len=m->kv_len;g_q38_park.rows=n;g_q38_park.on=1;
    q38_prefix_settle(m);   /* the request's snapshot will take the chain's copy */
    g_q38_park.snap=g_q38_prefix;memset(&g_q38_prefix,0,sizeof g_q38_prefix);   /* the request takes a snapshot of its own */
    if(getenv("COLI_PREFIX_LOG"))
        fprintf(stderr,"[PREFIX] the %d-token conversation parked for a %d-token request (%d rows kept apart)\n",H,np,n);
}
/* the end of the request's turn: the conversation back, its tokens, state and rows; the chains
 * read its rows and state from the host again */
static void q38_unpark(Model *m){
    if(!g_q38_park.on)return;
    q38_prefix_cache_dispose(&g_q38_prefix);   /* the request's snapshot; the conversation's comes back below */
    g_q38_prefix=g_q38_park.snap;memset(&g_q38_park.snap,0,sizeof g_q38_park.snap);
    if(m->kv_len+q38_park_spec_pad(m)>g_q38_park.rows||m->kv_cap<g_q38_park.len){
        if(getenv("COLI_PREFIX_LOG"))
            fprintf(stderr,"[PREFIX] the request wrote past the rows kept apart: the conversation will be read again\n");
        q38_prefix_cache_invalidate();q38_park_free_rows();return;
    }
    for(int i=0;i<g_q38_park.nl;i++)if(m->K[i]&&g_q38_park.K[i])q38_park_rows(m,i,g_q38_park.rows,0);
    q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,0,m->c.idx_ratio);
    q38_pin_state_copy(m,&g_q38_park.st,0);
    memcpy(m->kvp.fed,g_q38_park.fed,(size_t)g_q38_park.len*sizeof(int));
    m->kvp.len=g_q38_park.len;m->kvp.tainted=0;m->kv_len=g_q38_park.kv_len;
#ifdef COLI_VULKAN
    q38c_rollback(m,-1,0);
    q38c_mtp_host(m,0);   /* the MTP head's mirror held the request's rows */
#endif
#ifdef COLI_CUDA
    q38cc_rollback(m,-1,0);
    q38cc_mtp_host(m,0);
#endif
    if(getenv("COLI_PREFIX_LOG"))fprintf(stderr,"[PREFIX] the %d-token conversation is back\n",g_q38_park.len);
    q38_park_free_rows();
}
/* the next request decides a parked conversation's fate (#2703, qwen36.c's q36_park_decide): a
 * prompt that follows it further than the state held now brings it back; one whose rows stay
 * within the rows kept apart keeps it parked; any other drops it, with its prompt-end snapshot */
static void q38_park_decide(Model *m,const int *ids,int np,int max_tok){
    if(!g_q38_park.on)return;
    int a=0;const int top=g_q38_park.len<np-1?g_q38_park.len:np-1;
    while(a<top&&g_q38_park.fed[a]==ids[a])a++;
    const int b=kv_prefix_common(&m->kvp,ids,np);
    if(a>b){q38_unpark(m);return;}
    const int gen=max_tok<Q38_PARK_GEN?max_tok:Q38_PARK_GEN,n=np+gen+q38_park_spec_pad(m);
    if(n<=g_q38_park.rows){
        if(getenv("COLI_PREFIX_LOG"))
            fprintf(stderr,"[PREFIX] the %d-token conversation stays parked: this request's %d rows fit the %d kept apart\n",
                    g_q38_park.len,n,g_q38_park.rows);
        return;
    }
    if(getenv("COLI_PREFIX_LOG"))
        fprintf(stderr,"[PREFIX] the parked %d-token conversation is dropped: this request follows the state held now "
                       "(%d of its tokens against the parked one's %d)\n",g_q38_park.len,b,a);
    q38_prefix_cache_dispose(&g_q38_park.snap);memset(&g_q38_park.snap,0,sizeof g_q38_park.snap);
    q38_park_free_rows();
}

/* ---- every prompt read, kept by content for later requests (prefix_store.h) -----------------
 * The live state, the prompt-end snapshot, the system prompt's pin (q38_head_pin) and a parked
 * conversation each hold one place, and the pins only the recurrent state: their rows must still be
 * where they were. An agent that alternates two system prompts, a conversation that comes back
 * after another took the slot, one the gateway sends to the other slot: each read its prompt
 * again. The store keeps the attention layers' K/V and index rows (the MTP head's too) in blocks
 * named by their tokens, shared by every prompt that starts with them, and checkpoints of the
 * rest (the DeltaNet recurrences and conv windows, the PLE ring and history, the MTP head's
 * place: a pin's state) where a prompt's messages start and where a turn ends. A request takes the
 * deepest checkpoint its prompt starts with when it reaches further than what the slot holds, in
 * any slot. The MTP head's rows stand below its own length: a checkpoint is kept only when its
 * whole blocks hold every head row (a block other prompts share must be whole). COLI_PREFIX_STORE=0
 * or COLI_KV_PREFIX=0 off; COLI_PREFIX_STORE_MB, COLI_PREFIX_STORE_BLOCK as on qwen36. Off for a
 * picture's prompt and a read-out (logprobs). */
#include "prefix_store.h"
static ColiPrefixStore g_q38_ps;
static int g_q38_ps_init;
/* Q38_KV_HOSTBANK=0: no host bank holds the attention rows, the CUDA chain's mirrors do. The
 * store then reads them off the card for a save and writes them back on a take (q38_ps_parts_at),
 * so a sub-agent's call between two turns of a conversation no longer costs that conversation its
 * prefix. Only with the chain up, its mirrors as long as the slot and the device not lost. */
static int q38_ps_dev_on(Model *m){
#ifdef COLI_CUDA
    Q38CChain *ch=q38cc_of(m);
    return g_q38_kv_defer&&ch&&ch->ok&&ch->cap>0&&!cc_lost();
#else
    (void)m;return 0;
#endif
}
static int q38_ps_on(const Model *m){
    if(!g_q38_ps_init){
        const char *e=getenv("COLI_KV_PREFIX");
        g_q38_ps_init=1;
        coli_ps_init_env(&g_q38_ps,e&&*e=='0',compat_mem_available_gb()*1024.0);
    }
    return g_q38_ps.on&&(!g_q38_kv_defer||q38_ps_dev_on((Model *)m))&&!(m->vis_map&&m->vis_rows_n>0);
}
/* the store's budget, decided when the engine plans its RAM: a tier's host pool leaves it (ram_later) */
static size_t q38_ps_plan(const Model *m){ q38_ps_on(m); return g_q38_ps.on?g_q38_ps.budget:0; }
/* every attention layer's K and V rows (head by head) and index keys, the MTP head's with them */
static int q38_ps_parts(const Model *m,ColiPsPart *parts){
    /* K's and V's rows in the caches' elements (halves or floats: the store's layout says which, q38_kv16) */
    const Cfg *c=&m->c;const size_t D=(size_t)c->head_dim*q38_kv_es(),ID=(size_t)c->idx_dim*sizeof(float);
    int n=0;
    for(int i=0;i<q38_layer_rows(m);i++){
        if(!m->K[i]||!m->V[i]||!m->IK[i])continue;
        parts[n++]=(ColiPsPart){m->K[i],D,m->kv_cap,c->kv_heads,(size_t)m->kv_cap*D,1};
        parts[n++]=(ColiPsPart){m->V[i],D,m->kv_cap,c->kv_heads,(size_t)m->kv_cap*D,1};
        parts[n++]=(ColiPsPart){m->IK[i],ID,m->kv_cap,1,0,1};
    }
    return n;
}
/* The card-only attention layers' rows (Q38_KV_HOSTBANK=0) as host buffers of P positions, head after
 * head: K, V, then the index keys, layer after layer as in mem. */
typedef struct { char *mem; int *layer; int n, P; } Q38PsDev;   /* K and V at q38_kv_es() bytes an element, index keys float */
static void q38_ps_dev_free(Q38PsDev *d){ free(d->mem); free(d->layer); memset(d,0,sizeof *d); }
/* q38_ps_parts with the card-only layers in their places (the same row sizes and heads, so the same
 * layout as a host bank's), their buffers P positions long; P 0: no buffers, the layout only. The
 * part count; 0 when the buffers cannot be had. Without g_q38_kv_defer: q38_ps_parts. */
static int q38_ps_parts_at(Model *m,ColiPsPart *parts,int P,Q38PsDev *d){
    memset(d,0,sizeof *d);
    if(!g_q38_kv_defer)return q38_ps_parts(m,parts);
    const Cfg *c=&m->c;const size_t D=(size_t)c->head_dim*q38_kv_es(),ID=(size_t)c->idx_dim*sizeof(float),KVH=(size_t)c->kv_heads;
    const size_t per=2*KVH*(size_t)P*D+(size_t)P*ID;   /* bytes a card-only layer takes (a host bank's row sizes) */
    int nd=0,n=0;
    for(int i=0;i<c->layers;i++)nd+=c->is_attn[i]&&!m->K[i];
    if(nd&&!(d->layer=(int*)malloc((size_t)nd*sizeof(int))))return 0;
    if(nd&&P>0&&!(d->mem=(char*)malloc((size_t)nd*per))){q38_ps_dev_free(d);return 0;}
    d->P=P;
    for(int i=0;i<q38_layer_rows(m);i++){
        if(m->K[i]&&m->V[i]&&m->IK[i]){
            parts[n++]=(ColiPsPart){m->K[i],D,m->kv_cap,c->kv_heads,(size_t)m->kv_cap*D,1};
            parts[n++]=(ColiPsPart){m->V[i],D,m->kv_cap,c->kv_heads,(size_t)m->kv_cap*D,1};
            parts[n++]=(ColiPsPart){m->IK[i],ID,m->kv_cap,1,0,1};
        }else if(i<c->layers&&c->is_attn[i]){
            char *k=d->mem?d->mem+(size_t)d->n*per:NULL,*v=k?k+KVH*P*D:NULL,*ik=v?v+KVH*P*D:NULL;
            d->layer[d->n++]=i;
            parts[n++]=(ColiPsPart){k,D,P,c->kv_heads,(size_t)P*D,1};
            parts[n++]=(ColiPsPart){v,D,P,c->kv_heads,(size_t)P*D,1};
            parts[n++]=(ColiPsPart){ik,ID,P,1,0,1};
        }
    }
    return n;
}
#ifdef COLI_CUDA
/* positions [0, P) of the card's mirrors into d's buffers: 0 when the mirrors hold fewer, or a read fails */
static int q38_ps_dev_read(Model *m,Q38PsDev *d){
    Q38CChain *ch=q38cc_of(m);const Cfg *c=&m->c;
    const size_t D=(size_t)c->head_dim,ID=(size_t)c->idx_dim,KVH=(size_t)c->kv_heads,P=(size_t)d->P,cnt=P*D;
    const int h16=q38_kv16();   /* the buffers hold what a host bank would: halves under Q38_KV=f16 */
    void *t=NULL;   /* a head's values in the mirror's form when it is not the buffers' */
    float *ftmp=NULL,*sctmp=NULL;
    int8_t *q8tmp=NULL;
    int ok=d->n==0||(d->mem&&q38_ps_dev_on(m));
    if(ok&&d->n&&ch->kvh==2){
        ok=(q8tmp=(int8_t*)malloc(cnt))!=NULL&&(sctmp=(float*)malloc(P*sizeof(float)))!=NULL&&
           (ftmp=(float*)malloc(cnt*sizeof(float)))!=NULL;
    }else if(ok&&d->n&&ch->kvh!=h16)ok=(t=malloc(cnt*(ch->kvh?sizeof(uint16_t):sizeof(float))))!=NULL;
    for(int j=0;j<d->n&&ok;j++){
        const int i=d->layer[j];
        char *K=d->mem+(size_t)j*(2*KVH*cnt*q38_kv_es()+P*ID*sizeof(float)),*V=K+KVH*cnt*q38_kv_es(),*IK=V+KVH*cnt*q38_kv_es();
        ok=ch->kc[i]&&ch->kv_valid[i]>=(int)P;
        for(size_t k=0;k<KVH&&ok;k++){
            const size_t at=k*(size_t)ch->cap*D;   /* in floats (cc_read's); a head of halves starts at at / 2 */
            for(int w=0;w<2&&ok;w++){
                CcBuf *src=w?ch->vc[i]:ch->kc[i];void *dst=(w?V:K)+k*cnt*q38_kv_es();
                if(ch->kvh==2){
                    const size_t sc_off=(size_t)KVH*(size_t)ch->cap*D/4u+k*(size_t)ch->cap;
                    ok=cc_read(src,at/4u,q8tmp,cnt)&&cc_read(src,sc_off,sctmp,P*sizeof(float));
                    if(ok){
                        for(size_t pos=0;pos<P;pos++){
                            float s=sctmp[pos];
                            for(size_t dd=0;dd<D;dd++)ftmp[pos*D+dd]=(float)q8tmp[pos*D+dd]*s;
                        }
                        if(h16)kv16_pack((uint16_t*)dst,ftmp,(int64_t)cnt);
                        else memcpy(dst,ftmp,cnt*sizeof(float));
                    }
                }else if(ch->kvh==h16)ok=cc_read(src,h16?at/2:at,dst,cnt*q38_kv_es());
                else if(ch->kvh)ok=cc_read(src,at/2,t,cnt*2)&&(kv16_unpack((float*)dst,(const uint16_t*)t,(int64_t)cnt),1);
                else ok=cc_read(src,at,t,cnt*4)&&(kv16_pack((uint16_t*)dst,(const float*)t,(int64_t)cnt),1);
            }
        }
        ok=ok&&cc_read(ch->ik[i],0,IK,P*ID*4);
    }
    free(t);free(ftmp);free(q8tmp);free(sctmp);
    return ok;
}
/* d's positions [from[layer], P) up to the card's mirrors, their watermarks to P (the pooled keys made
 * again from the first block written); 0 when a write fails */
static int q38_ps_dev_write(Model *m,Q38PsDev *d){
    Q38CChain *ch=q38cc_of(m);const Cfg *c=&m->c;
    const size_t D=(size_t)c->head_dim,ID=(size_t)c->idx_dim,KVH=(size_t)c->kv_heads,P=(size_t)d->P,cnt=P*D;
    const int R=c->idx_ratio>0?c->idx_ratio:1;
    int ok=d->n==0||(d->mem&&q38_ps_dev_on(m));
    if(ok&&d->n>0&&P>0&&!q38cc_mirror(ch,m,(int)P))ok=0;
    for(int j=0;j<d->n&&ok;j++){
        const int i=d->layer[j];
        const size_t t0=ch->kv_valid[i]<0?0:(size_t)ch->kv_valid[i];
        if(!ch->kc[i]){ok=0;break;}
        if(t0>=P)continue;
        const char *K=d->mem+(size_t)j*(2*KVH*cnt*q38_kv_es()+P*ID*sizeof(float)),*V=K+KVH*cnt*q38_kv_es();
        const float *IK=(const float*)(V+KVH*cnt*q38_kv_es());
        for(size_t k=0;k<KVH&&ok;k++){
            const size_t dst=(k*(size_t)ch->cap+t0)*D,src=k*cnt+t0*D;
            ok=q38cc_kv_up(ch,ch->kc[i],dst,(const Q38Kv*)K,src,(P-t0)*D)&&q38cc_kv_up(ch,ch->vc[i],dst,(const Q38Kv*)V,src,(P-t0)*D);
        }
        ok=ok&&cc_write(ch->ik[i],t0*ID,IK+t0*ID,(P-t0)*ID*4);
        if(!ok)break;
        ch->kv_valid[i]=(int)P;
        if(ch->pk_valid[i]>(int)t0/R)ch->pk_valid[i]=(int)t0/R;
    }
    return ok;
}
#endif
/* ids[0, P) as the Model holds them now, with its state at P (a pin's: the devices' newest first); or, with `given`
 * (the store owns it from here on), the rows [0, P) the Model holds and that state at P, a checkpoint of any length */
static int q38_ps_save_st(Model *m,const int *ids,int P,Q38PinState *given){
    if(!q38_ps_on(m)||P<(given?2:g_q38_ps.B)){q38_pin_state_free(given);return 0;}
    /* nothing else shows a save: without these lines a store that never keeps looks like one never asked */
    const int log=getenv("COLI_PREFIX_LOG")!=NULL;
    const int mlen=given?given->mtp_len:m->mtp_len;
    const int head_short=m->mtp&&mlen<P/g_q38_ps.B*g_q38_ps.B;   /* a whole block without its head rows */
    if(m->kvp.tainted||(given?!kv_prefix_holds(&m->kvp,ids,P):m->kv_len!=P)||head_short){
        if(log){
            fprintf(stderr,"[PREFIX] store: checkpoint at %d not kept: the state holds %d positions%s%s\n",
                    P,m->kv_len,m->kvp.tainted?", tainted":"",head_short?", MTP head rows short":"");
            fflush(stderr);
        }
        q38_pin_state_free(given);
        return 0;
    }
    ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
    if(!parts){q38_pin_state_free(given);return 0;}
    Q38PsDev dev;
    int np=q38_ps_parts_at(m,parts,0,&dev);   /* the layout only: the cost before any copy off the card */
    q38_ps_dev_free(&dev);
    Q38PinState *st=given;
    size_t rec=0,conv=0,ple=0;
    int kept=0;
    double avail=-1;
    if(!np||!q38_prefix_geometry(m,&rec,&conv,&ple)){q38_pin_state_free(given);st=NULL;}
    else{
        size_t sb=sizeof *st+ple*sizeof(float);
        for(int i=0;i<m->c.layers;i++)if(!m->c.is_attn[i])sb+=(rec+conv)*sizeof(float);
        const size_t cost=coli_ps_cost(parts,np,P,sb);
        avail=compat_mem_available_gb()*1024.0;
        if(cost<=g_q38_ps.budget&&g_q38_kv_defer){
            const double need_mb=(double)cost/1048576.0;
            if(avail>=0&&avail-need_mb<COLI_PS_RAM_FLOOR_MB)np=0;
            else if(!(np=q38_ps_parts_at(m,parts,P,&dev)))np=0;
#ifdef COLI_CUDA
            else if(!q38_ps_dev_read(m,&dev))np=0;
#endif
            if(!np&&log)fprintf(stderr,"[PREFIX] store: checkpoint at %d not kept: the card's rows could not be read "
                                       "(%.0f MiB needed, %.0f MiB of RAM free)\n",P,need_mb,avail);
        }
        if(np&&cost<=g_q38_ps.budget&&(given||q38_pin_state_copy(m,&st,1))){
            q38_pf_mark("store: state copied",P,0);
            kept=coli_ps_save(&g_q38_ps,ids,P,parts,np,st,sb,q38_pin_state_free,avail);
        }else q38_pin_state_free(st);
    }
    if(log){
        char held[32];   /* bytes below a MiB: a small store does not read as an empty one */
        if(g_q38_ps.bytes<1048576)snprintf(held,sizeof held,"%zu bytes",g_q38_ps.bytes);
        else snprintf(held,sizeof held,"%.1f MiB",g_q38_ps.bytes/1048576.0);
        fprintf(stderr,"[PREFIX] store: checkpoint at %d %s (%s held in %d checkpoints; %.0f MiB of RAM free, %d kept free)\n",
                P,kept?"kept":"not kept",held,coli_ps_live_ckpts(&g_q38_ps),avail,COLI_PS_RAM_FLOOR_MB);
        fflush(stderr);
    }
    q38_ps_dev_free(&dev);
    free(parts);
    return kept;
}
static int q38_ps_save(Model *m,const int *ids,int P){ return q38_ps_save_st(m,ids,P,NULL); }
/* the prompt-end snapshot (g_q38_prefix: where the answer starts) as a pin's state, for the store; NULL where none */
static Q38PinState *q38_pin_from_prefix(Model *m){
    const Cfg *c=&m->c;size_t rec=0,conv=0,ple=0;
    q38_prefix_settle(m);   /* the chain's copy of it to the host first */
    if(!g_q38_prefix.valid||g_q38_prefix.owner!=m||!g_q38_prefix.dn_rec||!q38_prefix_geometry(m,&rec,&conv,&ple))return NULL;
    Q38PinState *st=(Q38PinState*)calloc(1,sizeof *st);
    if(!st)return NULL;
    st->n_layers=c->layers;
    st->rec=(float**)calloc((size_t)c->layers,sizeof(float*));st->conv=(float**)calloc((size_t)c->layers,sizeof(float*));
    int ok=st->rec&&st->conv;
    for(int i=0;ok&&i<c->layers;i++){
        if(c->is_attn[i])continue;
        st->rec[i]=(float*)malloc(rec*sizeof(float));st->conv[i]=(float*)malloc(conv*sizeof(float));
        ok=st->rec[i]&&st->conv[i];
    }
    if(ok&&ple){st->ple=(float*)malloc(ple*sizeof(float));ok=st->ple!=NULL;}
    if(ok&&m->mtp){st->mtp_pend=(float*)malloc((size_t)Q38_SPEC_ROWS*c->hc_width*sizeof(float));ok=st->mtp_pend!=NULL&&g_q38_prefix.mtp_pend;}
    if(!ok){q38_pin_state_free(st);return NULL;}
    #pragma omp parallel for schedule(static)
    for(int i=0;i<c->layers;i++)if(!c->is_attn[i]){
        memcpy(st->rec[i],g_q38_prefix.dn_rec[i],rec*sizeof(float));
        memcpy(st->conv[i],g_q38_prefix.dn_conv[i],conv*sizeof(float));
    }
    if(ple&&g_q38_prefix.ple_conv)memcpy(st->ple,g_q38_prefix.ple_conv,ple*sizeof(float));
    st->ple_len=g_q38_prefix.ple_history_len;memcpy(st->ple_hist,g_q38_prefix.ple_history,sizeof st->ple_hist);
    if(m->mtp){
        memcpy(st->mtp_pend,g_q38_prefix.mtp_pend,(size_t)Q38_SPEC_ROWS*c->hc_width*sizeof(float));
        st->mtp_len=g_q38_prefix.mtp_len;st->mtp_pend_n=g_q38_prefix.mtp_pend_n;
        memcpy(st->mtp_pend_tok,g_q38_prefix.mtp_pend_tok,sizeof st->mtp_pend_tok);
    }
    return st;
}
/* At a turn's end, the prompt's snapshot where its answer starts into the store too (once): the same prompt asked again
 * after other conversations had the slot takes its rows and state from there and reads only the answer's opening. The
 * live snapshot is one, the next prompt's; a store checkpoint was only ever a turn's end of 1024 tokens or more and the
 * messages' starts of whole blocks, so a short prompt asked again read every token again (Qwen4-35B-A3B on an RTX PRO
 * 4000: a 40-token prompt after a 10.6K one, 0.11 s to its first token; Strata's cache 0.07). COLI_PS_ANSWER=0: not kept */
static void q38_ps_save_answer(Model *m){
    static int on=-1;
    if(on<0){const char *e=getenv("COLI_PS_ANSWER");on=!(e&&*e=='0');}
    if(!on||!q38_ps_on(m)||!g_q38_prefix.valid||g_q38_prefix.owner!=m||g_q38_prefix.len<2||!g_q38_prefix.ids||
       g_q38_prefix.len>=m->kv_len||!kv_prefix_holds(&m->kvp,g_q38_prefix.ids,g_q38_prefix.len))return;
    const int P=g_q38_prefix.len;
    ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
    if(!parts)return;
    Q38PsDev dev;
    const int nparts=q38_ps_parts_at(m,parts,0,&dev);   /* the layout only (the card-only layers' places too) */
    q38_ps_dev_free(&dev);
    int have=0;
    if(nparts&&coli_ps_layout(&g_q38_ps,parts,nparts)){
        ColiPsHit h;
        have=coli_ps_lookup(&g_q38_ps,g_q38_prefix.ids,P,P,1,&h)==P;
        coli_ps_hit_free(&h);
    }
    free(parts);
    if(have)return;
    Q38PinState *st=q38_pin_from_prefix(m);
    if(st)q38_ps_save_st(m,g_q38_prefix.ids,P,st);
}
/* The deepest prefix the store holds of ids[0, np), when it reaches past `floor` positions (the slot
 * holds `held`): its rows and state put back, the record and the chains told. The positions now
 * held; 0 when nothing; -1 when the card write failed and the slot was cleared. */
static int q38_ps_take_ram(Model *m,const int *ids,int np,int held,int floor){
    if(!q38_ps_on(m)||np<2)return 0;
    ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
    if(!parts)return 0;
    Q38PsDev dev;
    int nparts=q38_ps_parts_at(m,parts,0,&dev);   /* the layout only */
    q38_ps_dev_free(&dev);
    if(!nparts||!coli_ps_layout(&g_q38_ps,parts,nparts)){free(parts);return 0;}
    ColiPsHit h;
    const int P=coli_ps_lookup(&g_q38_ps,ids,np,np-1,1,&h);
    Q38PinState *st=P>0&&h.ck>=0?(Q38PinState*)g_q38_ps.ck[h.ck].state:NULL;
    if(P>floor&&st&&g_q38_kv_defer)nparts=q38_ps_parts_at(m,parts,P,&dev);   /* the card-only layers' buffers, P long */
    if(P<=floor||!st||st->n_layers!=m->c.layers||(m->mtp&&!st->mtp_pend)||P>m->kv_cap||!nparts||
       !coli_ps_parts_hold(parts,nparts,P)){q38_ps_dev_free(&dev);coli_ps_hit_free(&h);free(parts);return 0;}
    q38_prefix_settle(m);   /* the chain's prompt-end snapshot is the host's before the state moves */
    /* the whole blocks the slot holds already (its record shares them with the prompt; the MTP
     * head's rows stand below its own length) stay in place, on the host and in the mirrors. The
     * head's row at common - 1 was made with the record's next token, not the prompt's: it goes too. */
    const int common=kv_prefix_common(&m->kvp,ids,np);
    int keep=common;
    if(keep>m->kv_len)keep=m->kv_len;
    if(m->mtp&&keep>m->mtp_len)keep=m->mtp_len;
    if(m->mtp&&keep>common-1)keep=common-1;
    coli_ps_load_from(&g_q38_ps,&h,parts,nparts,keep);
    keep=coli_ps_kept(&g_q38_ps,&h,keep);
    q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,keep,m->c.idx_ratio);
    free(parts);
    q38_pin_state_copy(m,&st,0);
    m->kv_len=P;
    kv_prefix_clear(&m->kvp);
    kv_prefix_record(&m->kvp,ids,0,P);
#ifdef COLI_VULKAN
    q38c_rollback(m,-1,keep);   /* the mirrors' watermarks to what stayed: the rows past it go up again */
    q38c_mtp_host(m,keep);      /* the MTP head's layer too, which the rollback leaves */
#endif
#ifdef COLI_CUDA
    q38cc_rollback(m,-1,keep);
    q38cc_mtp_host(m,keep);
    /* card-only rows: nothing on the host goes up again, so they go up from here. A mirror short of
     * `keep` would take rows the buffers do not hold (below keep they were not loaded) */
    if(g_q38_kv_defer){
        int ok=1;
        for(int j=0;j<dev.n&&ok;j++)ok=q38cc_of(m)->kv_valid[dev.layer[j]]>=keep;
        if(!ok||!q38_ps_dev_write(m,&dev)){
            fprintf(stderr,"[PREFIX] store: the card's rows could not be written back: the prompt is read whole\n");
            m->kv_len=0;
            kv_prefix_clear(&m->kvp);
            q38cc_rollback(m,-1,0);
            q38_ps_dev_free(&dev);coli_ps_hit_free(&h);
            return -1;
        }
    }
#endif
    q38_ps_dev_free(&dev);
    if(getenv("COLI_PREFIX_LOG")){
        fprintf(stderr,"[PREFIX] %d of %d prompt tokens from the store (%d blocks of %d and a checkpoint, %d rows in place; the slot held %d)\n",
                P,np,h.depth,g_q38_ps.B,keep,held);
        fflush(stderr);
    }
    coli_ps_hit_free(&h);
    return P;
}
/* ---- the store's checkpoints on disk (Q38_PREFIX_DISK=1, default 0) -----------------------------
 * The store dies with the process: after a restart the first request reads its whole system prompt
 * again. With Q38_PREFIX_DISK=1 the checkpoints a prompt keeps where conversations part from it
 * (where the system prompt ends, where its messages start: q38_serve_prefill_at; not a turn's end)
 * also go to Q38_PREFIX_DIR (default <SNAP>/.coli_ckpt, as deepseek_v4.c's) as
 * q38_<identity>_<ids hash>.bin: the head, the ids, the state (Q38PinState), every position's rows
 * (the store's blocks and the checkpoint's tail), then a SHA-256 of all that. Written after DONE,
 * from a copy of the store's (none under COLI_PS_RAM_FLOOR_MB free), on a thread of its own as
 * temp + rename, so decode never waits on the disk. A request the RAM store does not take as far
 * takes the deepest file its prompt starts with: size and hash checked before a row is written (a
 * file that fails them is deleted), then its rows and state put back as a store hit's. The
 * identity, in the name and the head: this format, the rows' layout and block, the state's
 * geometry, the weights (SNAP's safetensors and config, a GGUF's files, the int4 or low-bit expert
 * sidecar's files, by name, size and time), the knobs that pick the prefill's kernels, this build
 * and the kernels it loads at run time (the binary, the backend DLL, the Vulkan shaders by size and
 * time): another model or build never opens a file. Q38_PREFIX_DISK_MB caps the directory (default
 * 4096): the least recently used go first (mtime: the last request whose prompt starts with the
 * file; at one age the deeper first, so a conversation's system-prompt file goes last); a file over
 * the cap is not written.
 * shortcut: only the knobs hashed in q38_psd_on are in the identity; another one that changes the
 * prefill's bits needs its own Q38_PREFIX_DIR per A/B arm. */
#include <sys/stat.h>
#include <utime.h>
#include <dirent.h>
#include "own_file.h"         /* the files sit in a downloaded model's directory */
#include "evidence_digest.h"  /* the files' SHA-256 trailer */
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#define q38_psd_mkdir(p) _mkdir(p)
#define q38_psd_pid() _getpid()
#define q38_psd_seek(f,o,w) _fseeki64((f),(o),(w))
#define q38_psd_tell(f) ((int64_t)_ftelli64(f))
#else
#define q38_psd_mkdir(p) mkdir((p),0755)
#define q38_psd_pid() getpid()
#define q38_psd_seek(f,o,w) fseeko((f),(off_t)(o),(w))
#define q38_psd_tell(f) ((int64_t)ftello(f))
#endif
#define Q38_PSD_MAGIC "Q38PSD1"   /* with its NUL, 8 bytes */
#define Q38_PSD_FNV0 0xcbf29ce484222325ull
enum { Q38_PSD_HEAD=8+8+4*4, Q38_PSD_JOBS=4 };   /* magic, identity, P, depth, tail, B; the ids follow */
static char g_q38_psd_dir[1024];   /* "" not worked out yet, "-" none */
static uint64_t g_q38_psd_id;
static uint64_t q38_psd_fnv(uint64_t h,const void *p,size_t n){
    const unsigned char *b=(const unsigned char*)p;
    while(n--)h=(h^*b++)*0x100000001b3ull;
    return h;
}
/* a file by size and time; its path when it cannot be stat'd */
static uint64_t q38_psd_stamp(uint64_t h,const char *path){
    struct stat st;
    if(stat(path,&st))return q38_psd_fnv(h,path,strlen(path));
    const int64_t stamp[2]={(int64_t)st.st_size,(int64_t)st.st_mtime};
    return q38_psd_fnv(h,stamp,sizeof stamp);
}
/* dir's files that end in sfx ("": all), and its config.json, gguf.json and index.json, by name,
 * size and time, in any order */
static uint64_t q38_psd_dir_stamp(uint64_t h,const char *dir,const char *sfx){
    DIR *d=dir?opendir(dir):NULL; struct dirent *de; char path[1200]; struct stat st;
    uint64_t files=0; const size_t k=strlen(sfx);
    while(d&&(de=readdir(d))){
        const size_t n=strlen(de->d_name);
        if(!(n>k&&!strcmp(de->d_name+n-k,sfx))&&strcmp(de->d_name,"config.json")&&
           strcmp(de->d_name,"gguf.json")&&strcmp(de->d_name,"index.json"))continue;
        snprintf(path,sizeof path,"%s/%s",dir,de->d_name);
        if(stat(path,&st)||!S_ISREG(st.st_mode))continue;
        const int64_t stamp[2]={(int64_t)st.st_size,(int64_t)st.st_mtime};
        files+=q38_psd_fnv(q38_psd_fnv(Q38_PSD_FNV0,de->d_name,n),stamp,sizeof stamp);
    }
    if(d)closedir(d);
    return q38_psd_fnv(h,&files,sizeof files);
}
/* Q38_PREFIX_DISK=1 with the store on: the directory and the identity, worked out once a serve. */
static int q38_psd_on(Model *m){
    const char *e=getenv("Q38_PREFIX_DISK");
    if(!e||atoi(e)<1||!q38_ps_on(m)||g_q38_kv_defer)return 0;   /* Q38_KV_HOSTBANK=0 keeps checkpoints in RAM only (file restore writes host rows) */
    if(!g_q38_psd_dir[0]){
        const char *dir=getenv("Q38_PREFIX_DIR"),*snap=getenv("SNAP");
        if(dir&&*dir)snprintf(g_q38_psd_dir,sizeof g_q38_psd_dir,"%s",dir);
        else if(snap&&*snap)snprintf(g_q38_psd_dir,sizeof g_q38_psd_dir,"%s/.coli_ckpt",snap);
        else g_q38_psd_dir[0]='-';
        if(g_q38_psd_dir[0]!='-'&&coli_own_is_link(g_q38_psd_dir)){   /* the engine makes it: a link came with the model */
            fprintf(stderr,"[PREFIX] disk: %s is a link, not the engine's directory: checkpoints stay in memory\n",g_q38_psd_dir);
            g_q38_psd_dir[0]='-';
        }
        ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
        const int np=parts?q38_ps_parts(m,parts):0;
        size_t g[3]={0,0,0};
        if(!np||!coli_ps_layout(&g_q38_ps,parts,np)||!q38_prefix_geometry(m,&g[0],&g[1],&g[2]))g_q38_psd_dir[0]='-';
        free(parts);
        const Cfg *c=&m->c;
        const int64_t shape[8]={g_q38_ps.B,(int64_t)g[0],(int64_t)g[1],(int64_t)g[2],c->layers,c->vocab,c->hc_width,m->mtp!=0};
        uint64_t h=q38_psd_fnv(Q38_PSD_FNV0,Q38_PSD_MAGIC,8);
        h=q38_psd_fnv(h,shape,sizeof shape);
        h=q38_psd_fnv(h,&g_q38_ps.sig,sizeof g_q38_ps.sig);   /* every part's row size and heads */
        h=q38_psd_fnv(h,c->is_attn,(size_t)c->layers);
        /* the weights: SNAP's safetensors and config, a GGUF's files (they may sit elsewhere) */
        h=q38_psd_dir_stamp(h,snap,".safetensors");
        for(int k=0;g_q38_gguf&&k<g_q38gg.n_files;k++)h=q38_psd_stamp(h,g_q38gg.paths[k]);
        for(int k=0;g_q38_gguf&&k<g_q38gg_mtp.n_files;k++)h=q38_psd_stamp(h,g_q38gg_mtp.paths[k]);
        /* the routed experts attached (the int4 sidecar is taken unasked when it is complete): which, and their files */
        char path[1200];
        const int ex=m->x4?(m->x4->lb?2:1):0;
        h=q38_psd_fnv(h,&ex,sizeof ex);
        if(ex&&snap){
            snprintf(path,sizeof path,"%s/%s",snap,m->x4->lb?m->x4->lb->dir:Q38_INT4_DIR);
            h=q38_psd_dir_stamp(h,path,"");
        }
        /* the kernels loaded at run time: this binary, the backend DLL, the Vulkan shaders */
#ifdef _WIN32
        /* only the DLL this build loads (backend_loader.c's name for it): a DLL name in
           the image is how coli setup and doctor tell a CUDA, HIP or CPU build apart */
#if defined(COLI_HIP_DLL)
        static const char *dlls[]={NULL,"coli_hip.dll"};
#elif defined(COLI_CUDA)
        static const char *dlls[]={NULL,"coli_cuda.dll"};
#else
        static const char *dlls[]={NULL};
#endif
        for(size_t k=0;k<sizeof dlls/sizeof *dlls;k++){
            HMODULE mod=dlls[k]?GetModuleHandleA(dlls[k]):NULL;
            const DWORD n=dlls[k]&&!mod?0:GetModuleFileNameA(mod,path,(DWORD)sizeof path);
            if(n&&n<sizeof path)h=q38_psd_stamp(h,path);
        }
#elif defined(__linux__)
        h=q38_psd_stamp(h,"/proc/self/exe");
#endif
#ifdef COLI_VULKAN
        {
            char spv[1024];
            snprintf(path,sizeof path,"%s",coli_vk_shader_path(spv,sizeof spv));
            char *sl=strrchr(path,'/'),*bs=strrchr(path,'\\');
            if(bs&&(!sl||bs>sl))sl=bs;
            if(sl)*sl=0; else strcpy(path,".");
            h=q38_psd_dir_stamp(h,path,".spv");
        }
#endif
        /* the knobs that pick the prefill's kernels: their states' bits are not the same */
        static const char *knobs[]={"COLI_CUDA","COLI_CUDA_CHAIN","COLI_VULKAN","COLI_VK_CHAIN","Q38_TRUNK_GPU","Q38_DN_GPU",
                                    "Q38_EXPERT_INT4","Q38_EXPERT_INT2","Q38_EXPERT_LOWBIT","Q38_TRUNK_CPU_INT8",
                                    "Q38_TRUNK_CPU_INT4","Q38_TRUNK_MIN_KB","Q38_FP8_KERNEL","Q38_NATIVE_FP8",
                                    "Q38_NATIVE_BF16","Q38_PREFILL_BATCH","Q38_MTP","Q38_KV","GQ_EXACT","Q38_ILV16",
                                    "Q38_MOE_GROUPED","Q38_TRUNK_INT4_HEAD"};
        for(size_t k=0;k<sizeof knobs/sizeof *knobs;k++){
            const char *v=getenv(knobs[k]);
            h=q38_psd_fnv(h,knobs[k],strlen(knobs[k])+1);
            h=q38_psd_fnv(h,v?v:"",v?strlen(v)+1:0);
        }
        { unsigned char kv=(unsigned char)q38_kv16(); h=q38_psd_fnv(h,&kv,1); }   /* Q38_KV unset follows SERVE: hash what the rows hold */
        h=q38_psd_fnv(h,__DATE__ " " __TIME__,sizeof(__DATE__ " " __TIME__));   /* this build: a kernel change changes a state's bits */
        /* Q38_EXPERT_MASK routes differently: its allow table (not its path) in the identity; unset adds nothing */
        if(g_q38_mask)h=q38_psd_fnv(h,g_q38_mask,(size_t)g_q38_mask_layers*g_q38_mask_experts);
        if(g_q38_mask&&g_q38_mask_from){   /* a soft variant routes differently again */
            h=q38_psd_fnv(h,&g_q38_mask_from,sizeof g_q38_mask_from);h=q38_psd_fnv(h,&g_q38_mask_tau,sizeof g_q38_mask_tau);
        }
        if(g_q38_route_tau>0){   /* Q38_ROUTE_TAU routes differently too; unset adds nothing */
            h=q38_psd_fnv(h,"route-tau",10);h=q38_psd_fnv(h,&g_q38_route_tau,sizeof g_q38_route_tau);
        }
        if(g_q38_route_bias>0||g_q38_route_bias_file>0){   /* Q38_ROUTE_BIAS(_FILE) route differently as well; unset adds nothing */
            h=q38_psd_fnv(h,"route-bias",11);h=q38_psd_fnv(h,&g_q38_route_bias,sizeof g_q38_route_bias);
            h=q38_psd_fnv(h,&g_q38_route_bias_file,sizeof g_q38_route_bias_file);
        }
        g_q38_psd_id=h;
    }
    return g_q38_psd_dir[0]!='-';
}
static void q38_psd_path(char *out,size_t n,const int *ids,int P){
    snprintf(out,n,"%s/q38_%016llx_%016llx.bin",g_q38_psd_dir,(unsigned long long)g_q38_psd_id,
             (unsigned long long)q38_psd_fnv(Q38_PSD_FNV0,ids,(size_t)P*sizeof(int)));
}
/* a file's whole size at P: head, ids, state, rows, hash */
static int64_t q38_psd_size(const Model *m,int P,size_t rec,size_t conv,size_t ple){
    int64_t b=Q38_PSD_HEAD+(int64_t)P*(int64_t)sizeof(int)+(int64_t)ple*(int64_t)sizeof(float)+(int64_t)sizeof(int64_t[2])+(int64_t)sizeof(int);
    for(int i=0;i<m->c.layers;i++)if(!m->c.is_attn[i])b+=(int64_t)(rec+conv)*(int64_t)sizeof(float);
    if(m->mtp)b+=(int64_t)Q38_SPEC_ROWS*m->c.hc_width*(int64_t)sizeof(float)+2*(int64_t)sizeof(int)+Q38_SPEC_ROWS*(int64_t)sizeof(int);
    return b+(int64_t)P*(int64_t)(g_q38_ps.blk_bytes/g_q38_ps.B)+32;   /* every part a row a position (per 1) */
}
static double q38_psd_cap(void){ const char *e=getenv("Q38_PREFIX_DISK_MB"); return (e&&*e?atof(e):4096.0)*1048576.0; }
/* a name the engine writes: q38_<16 hex>_<16 hex>.bin, or its temp (.bin.<pid>.tmp) */
static int q38_psd_ours(const char *s){
    static const char hex[]="0123456789abcdef",dig[]="0123456789";
    const size_t n=strlen(s);
    if(n<41||strncmp(s,"q38_",4)||strspn(s+4,hex)!=16||s[20]!='_'||strspn(s+21,hex)!=16||strncmp(s+37,".bin",4))return 0;
    return n==41||(n>46&&s[41]=='.'&&strspn(s+42,dig)==n-46&&!strcmp(s+n-4,".tmp"));
}
typedef struct { char name[64]; int64_t bytes; time_t used; } Q38PsdFile;
static int q38_psd_older(const void *a,const void *b){
    const Q38PsdFile *x=(const Q38PsdFile*)a,*y=(const Q38PsdFile*)b;
    if(x->used!=y->used)return x->used<y->used?-1:1;
    return (x->bytes<y->bytes)-(x->bytes>y->bytes);   /* used at once: the deeper first */
}
/* The directory under Q38_PREFIX_DISK_MB: the least recently used of the engine's files go; keep stays. */
static void q38_psd_trim(const char *keep){
    DIR *d=opendir(g_q38_psd_dir);
    if(!d)return;
    Q38PsdFile *f=NULL; int n=0,room=0; double total=0;
    const double cap=q38_psd_cap(); char path[1200]; struct dirent *de; struct stat st;
    while((de=readdir(d))){
        if(!q38_psd_ours(de->d_name)||strlen(de->d_name)>=sizeof f->name)continue;
        snprintf(path,sizeof path,"%s/%s",g_q38_psd_dir,de->d_name);
        if(stat(path,&st)||!S_ISREG(st.st_mode))continue;
        total+=(double)st.st_size;
        if(!strcmp(path,keep))continue;
        if(n==room){
            Q38PsdFile *g=(Q38PsdFile*)realloc(f,(size_t)(room?2*room:64)*sizeof *f);
            if(!g)break;
            f=g; room=room?2*room:64;
        }
        snprintf(f[n].name,sizeof f->name,"%s",de->d_name);
        f[n].bytes=(int64_t)st.st_size; f[n++].used=st.st_mtime;
    }
    closedir(d);
    if(n)qsort(f,(size_t)n,sizeof *f,q38_psd_older);
    for(int i=0;i<n&&total>cap;i++){
        snprintf(path,sizeof path,"%s/%s",g_q38_psd_dir,f[i].name);
        if(remove(path))continue;
        total-=(double)f[i].bytes;
        fprintf(stderr,"[PREFIX] disk: evicted %s (Q38_PREFIX_DISK_MB)\n",f[i].name);
    }
    free(f);
}
/* What the writer's thread writes: whole images (all but the hash), freed as they go. */
typedef struct { char *img[Q38_PSD_JOBS]; size_t n[Q38_PSD_JOBS]; char path[Q38_PSD_JOBS][1100]; int count; time_t now; } Q38PsdJob;
/* The request's age (q38_psd_find): every file on its prompt's path gets it, the written ones too, so
 * the trim, the deeper first at one age, takes a chain's descendants before the system prompt's file. */
static time_t g_q38_psd_now;
static Q38PsdJob g_q38_psd_job;
static pthread_t g_q38_psd_th;
static int g_q38_psd_busy;
static void *q38_psd_write(void *arg){
    Q38PsdJob *j=(Q38PsdJob*)arg;
    for(int i=0;i<j->count;i++){
        char tmp[1200]; unsigned char dg[32]; int32_t P;
        memcpy(&P,j->img[i]+16,sizeof P);
        snprintf(tmp,sizeof tmp,"%s.%d.tmp",j->path[i],(int)q38_psd_pid());   /* its own temp: two engines never mix bytes */
        EvidenceSha256 sha; evidence_sha256_init(&sha);
        evidence_sha256_update(&sha,j->img[i],j->n[i]); evidence_sha256_final(&sha,dg);
        FILE *f=coli_own_fopen(tmp,"wb");
        if(!f){q38_psd_mkdir(g_q38_psd_dir);f=coli_own_fopen(tmp,"wb");}
        int ok=f&&fwrite(j->img[i],1,j->n[i],f)==j->n[i]&&fwrite(dg,1,sizeof dg,f)==sizeof dg;
        if(f)ok=!fclose(f)&&ok;
        if(ok&&rename(tmp,j->path[i]))ok=0;   /* compat.h's rename replaces on Windows too */
        if(!ok)remove(tmp);
        else{struct utimbuf t={j->now,j->now};utime(j->path[i],&t);}
        fprintf(stderr,"[PREFIX] disk: checkpoint at %d %s (%.1f MiB, %s)\n",P,ok?"written":"not written",
                (j->n[i]+sizeof dg)/1048576.0,j->path[i]);
        free(j->img[i]); j->img[i]=NULL;
        if(ok)q38_psd_trim(j->path[i]);
    }
    fflush(stderr);
    return NULL;
}
static void q38_psd_join(void){ if(g_q38_psd_busy){pthread_join(g_q38_psd_th,NULL);g_q38_psd_busy=0;} }
/* A tail's rows (`n` positions from `t0`, part by part and head by head, as coli_ps_rows lays them):
 * the MTP head's, for the positions it does not hold yet (`held` on), are zeros in the file and not
 * what its arrays last had there. A whole block always has them (q38_ps_save). 0: out of memory. */
static int q38_psd_head_tail(const Model *m,char *rows,int t0,int n,int held){
    ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
    if(!parts)return 0;
    const int np=q38_ps_parts(m,parts),L=m->c.layers,has=held<=t0?0:held-t0>=n?n:held-t0;
    for(int p=0;p<np;p++){
        const ColiPsPart *q=&parts[p];
        const int per=coli_ps_per(q),head=q->base==m->K[L]||q->base==m->V[L]||q->base==m->IK[L];
        const size_t len=(size_t)(n/per)*q->row,live=(size_t)(has/per)*q->row;
        for(int h=0;h<q->heads;h++,rows+=len)if(head&&live<len)memset(rows+live,0,len-live);
    }
    free(parts);
    return 1;
}
/* The image of the store's checkpoint at exactly ids[0, P) (its size in *bytes); NULL when the store
 * does not hold it, it is over the cap, or its copy would leave less than the store's RAM floor free. */
static char *q38_psd_image(Model *m,const int *ids,int P,size_t *bytes){
    size_t rec=0,conv=0,ple=0;
    if(!q38_prefix_geometry(m,&rec,&conv,&ple))return NULL;
    ColiPsHit h;
    const int got=coli_ps_lookup(&g_q38_ps,ids,P,P,1,&h);
    g_q38_ps.lookups--;   /* not a request's */
    const Q38PinState *st=got==P&&h.ck>=0?(const Q38PinState*)g_q38_ps.ck[h.ck].state:NULL;
    const int64_t size=q38_psd_size(m,P,rec,conv,ple)-32;
    const double avail=compat_mem_available_gb()*1024.0;
    char *img=NULL;
    if(st&&st->n_layers==m->c.layers&&(!m->mtp||st->mtp_pend)&&(!ple||st->ple)&&size+32<=q38_psd_cap()&&
       (avail<0||avail-size/1048576.0>=COLI_PS_RAM_FLOOR_MB))img=(char*)malloc((size_t)size);
    if(img){
        const ColiPsCkpt *ck=&g_q38_ps.ck[h.ck];
        const int32_t head[4]={P,ck->depth,ck->tail,g_q38_ps.B};
        char *w=img;
#define Q38_PSD_PUT(p,n) (memcpy(w,(p),(n)),w+=(n))
        Q38_PSD_PUT(Q38_PSD_MAGIC,8); Q38_PSD_PUT(&g_q38_psd_id,8); Q38_PSD_PUT(head,sizeof head);
        Q38_PSD_PUT(ids,(size_t)P*sizeof(int));
        for(int i=0;i<m->c.layers;i++)
            if(!m->c.is_attn[i]){Q38_PSD_PUT(st->rec[i],rec*sizeof(float));Q38_PSD_PUT(st->conv[i],conv*sizeof(float));}
        if(ple)Q38_PSD_PUT(st->ple,ple*sizeof(float));
        Q38_PSD_PUT(st->ple_hist,sizeof st->ple_hist); Q38_PSD_PUT(&st->ple_len,sizeof(int));
        int whole=1;
        if(m->mtp){
            /* the rows past mtp_pend_n are not pending ones: zeros, not what the buffer last had */
            const size_t row=(size_t)m->c.hc_width*sizeof(float);
            const int n=st->mtp_pend_n<0?0:st->mtp_pend_n>Q38_SPEC_ROWS?Q38_SPEC_ROWS:st->mtp_pend_n;
            Q38_PSD_PUT(st->mtp_pend,(size_t)n*row);
            memset(w,0,(size_t)(Q38_SPEC_ROWS-n)*row); w+=(size_t)(Q38_SPEC_ROWS-n)*row;
            Q38_PSD_PUT(&st->mtp_len,sizeof(int)); Q38_PSD_PUT(&st->mtp_pend_n,sizeof(int));
            Q38_PSD_PUT(st->mtp_pend_tok,sizeof st->mtp_pend_tok);
        }
        for(int k=0;k<h.depth;k++)Q38_PSD_PUT(g_q38_ps.blk[h.path[k]].rows,g_q38_ps.blk_bytes);
        if(ck->tail){
            char *tail=w;
            Q38_PSD_PUT(ck->trows,(size_t)ck->tail*(g_q38_ps.blk_bytes/g_q38_ps.B));
            if(m->mtp)whole=q38_psd_head_tail(m,tail,P-ck->tail,ck->tail,st->mtp_len);
        }
#undef Q38_PSD_PUT
        /* the geometry and the size disagree, or no memory to lay the tail out: nothing written */
        if(w-img!=size||!whole){free(img);img=NULL;}
        else *bytes=(size_t)size;
    }
    coli_ps_hit_free(&h);
    return img;
}
/* The checkpoints this request's prompt kept where conversations part from it, written after its
 * DONE (q38_psd_flush). */
static int *g_q38_psd_ids[Q38_PSD_JOBS],g_q38_psd_P[Q38_PSD_JOBS],g_q38_psd_n;
static void q38_psd_mark(Model *m,const int *ids,int P){
    if(g_q38_psd_n>=Q38_PSD_JOBS||!q38_psd_on(m))return;
    int *c=(int*)malloc((size_t)P*sizeof(int));
    if(!c)return;
    memcpy(c,ids,(size_t)P*sizeof(int));
    g_q38_psd_ids[g_q38_psd_n]=c; g_q38_psd_P[g_q38_psd_n++]=P;
}
/* After DONE: the marks' images to the writer's thread (the last request's writes finished first). */
static void q38_psd_flush(Model *m){
    if(!g_q38_psd_n)return;
    q38_psd_join();
    Q38PsdJob *j=&g_q38_psd_job;
    j->count=0; j->now=g_q38_psd_now?g_q38_psd_now:time(NULL); g_q38_psd_now=0;
    for(int i=g_q38_psd_n-1;i>=0;i--){   /* the deepest first: where the system prompt ends is the last trim's keep */
        const int P=g_q38_psd_P[i]; size_t n=0; char *img; struct stat sb;
        q38_psd_path(j->path[j->count],sizeof j->path[0],g_q38_psd_ids[i],P);
        if(!stat(j->path[j->count],&sb)){   /* there already: q38_psd_find gave it this request's age */
            if(getenv("COLI_PREFIX_LOG"))fprintf(stderr,"[PREFIX] disk: checkpoint at %d on disk already\n",P);
        }else if((img=q38_psd_image(m,g_q38_psd_ids[i],P,&n))){j->img[j->count]=img;j->n[j->count++]=n;}
        else fprintf(stderr,"[PREFIX] disk: checkpoint at %d not written (not in the store, over Q38_PREFIX_DISK_MB "
                            "or under the RAM floor)\n",P);
        free(g_q38_psd_ids[i]);
    }
    g_q38_psd_n=0;
    if(!j->count)return;
    if(pthread_create(&g_q38_psd_th,NULL,q38_psd_write,j))q38_psd_write(j);   /* no thread: here */
    else g_q38_psd_busy=1;
}
/* The deepest file of this identity that ids[0, np) starts with, floor < P < np and P within the
 * context: its P (its path in out), 0 none. Reads the heads and ids only; every file the prompt
 * starts with gets this request's age (g_q38_psd_now). */
static int q38_psd_find(Model *m,const int *ids,int np,int floor,char *out,size_t size){
    char want[32];
    const int wl=snprintf(want,sizeof want,"q38_%016llx_",(unsigned long long)g_q38_psd_id);
    DIR *d=opendir(g_q38_psd_dir);
    if(!d)return 0;
    int best=0,*fid=NULL; char path[1200]; struct dirent *de;
    g_q38_psd_now=time(NULL);
    struct utimbuf t={g_q38_psd_now,g_q38_psd_now};
    while((de=readdir(d))){
        if(strlen(de->d_name)!=41||!q38_psd_ours(de->d_name)||strncmp(de->d_name,want,(size_t)wl))continue;
        snprintf(path,sizeof path,"%s/%s",g_q38_psd_dir,de->d_name);
        FILE *f=coli_own_fopen(path,"rb");
        if(!f)continue;
        char magic[8]; uint64_t id=0; int32_t head[4]={0};
        int ok=fread(magic,8,1,f)==1&&!memcmp(magic,Q38_PSD_MAGIC,8)&&fread(&id,8,1,f)==1&&id==g_q38_psd_id&&
               fread(head,sizeof head,1,f)==1&&head[0]>0&&head[0]<np&&
               head[3]==g_q38_ps.B&&head[1]>=0&&head[2]>=0&&head[2]<head[3]&&(int64_t)head[1]*head[3]+head[2]==head[0];
        int *g=ok?(int*)realloc(fid,(size_t)head[0]*sizeof(int)):NULL;
        if(g)fid=g;
        ok=g&&fread(fid,sizeof(int),(size_t)head[0],f)==(size_t)head[0]&&!memcmp(fid,ids,(size_t)head[0]*sizeof(int));
        fclose(f);
        if(ok)utime(path,&t);   /* on this prompt's path: the age the trim goes by, the shallower kept too */
        if(ok&&head[0]>floor&&head[0]>best&&head[0]<=m->kv_cap){best=head[0];snprintf(out,size,"%s",path);}
    }
    closedir(d);
    free(fid);
    return best;
}
/* The file at path (P positions of ids) into the slot as a store hit: P; 0 refused (a file whose
 * size, hash or state fails is deleted; the slot untouched); -1 a read failed with rows already
 * written: the slot emptied, the caller reads the whole prompt. */
static int q38_psd_restore(Model *m,const char *path,const int *ids,int P,int np,int held){
    size_t rec=0,conv=0,ple=0;
    ColiPsPart *parts=(ColiPsPart*)malloc((size_t)3*q38_layer_rows(m)*sizeof *parts+1);
    const int nparts=parts?q38_ps_parts(m,parts):0;
    const size_t bb=g_q38_ps.blk_bytes,pos=bb/g_q38_ps.B;
    char *buf=parts?(char*)malloc(bb):NULL;
    Q38PinState *st=NULL; FILE *f=NULL; int rc=0,bad=0;
    if(!buf||!nparts||!coli_ps_layout(&g_q38_ps,parts,nparts)||!coli_ps_parts_hold(parts,nparts,P)||
       !q38_prefix_geometry(m,&rec,&conv,&ple)||!(f=coli_own_fopen(path,"rb")))goto out;
    const int64_t want=q38_psd_size(m,P,rec,conv,ple);
    unsigned char dg[32],stored[32];
    EvidenceSha256 sha; evidence_sha256_init(&sha);
    int ok=!q38_psd_seek(f,0,SEEK_END)&&q38_psd_tell(f)==want&&!q38_psd_seek(f,0,SEEK_SET);
    for(int64_t left=want-32;ok&&left>0;){
        const size_t n=left<(int64_t)bb?(size_t)left:bb;
        ok=fread(buf,1,n,f)==n;
        if(ok)evidence_sha256_update(&sha,buf,n);
        left-=(int64_t)n;
    }
    if(ok){evidence_sha256_final(&sha,dg);ok=fread(stored,1,32,f)==32&&!memcmp(dg,stored,32);}
    ok=ok&&!q38_psd_seek(f,Q38_PSD_HEAD+(int64_t)P*(int64_t)sizeof(int),SEEK_SET);
    if(!ok){bad=1;goto out;}
    if(!q38_pin_state_copy(m,&st,1))goto out;   /* a state's room, the model's shape, before anything is written */
#define Q38_PSD_GET(p,n) (fread((p),1,(n),f)==(n))
    for(int i=0;ok&&i<m->c.layers;i++)
        if(!m->c.is_attn[i])ok=Q38_PSD_GET(st->rec[i],rec*sizeof(float))&&Q38_PSD_GET(st->conv[i],conv*sizeof(float));
    if(ple)ok=ok&&st->ple&&Q38_PSD_GET(st->ple,ple*sizeof(float));
    ok=ok&&Q38_PSD_GET(st->ple_hist,sizeof st->ple_hist)&&Q38_PSD_GET(&st->ple_len,sizeof(int));
    if(m->mtp)ok=ok&&st->mtp_pend&&Q38_PSD_GET(st->mtp_pend,(size_t)Q38_SPEC_ROWS*m->c.hc_width*sizeof(float))&&
                 Q38_PSD_GET(&st->mtp_len,sizeof(int))&&Q38_PSD_GET(&st->mtp_pend_n,sizeof(int))&&
                 Q38_PSD_GET(st->mtp_pend_tok,sizeof st->mtp_pend_tok)&&
                 st->mtp_len>=0&&st->mtp_len<=P&&st->mtp_pend_n>=0&&st->mtp_pend_n<=Q38_SPEC_ROWS;
    ok=ok&&st->ple_len>=0&&st->ple_len<=2;   /* indices into the PLE history */
    /* the token ids the state carries index the embeddings: in the vocabulary, as the segment adapter checks */
    for(int j=0;ok&&j<st->ple_len;j++)ok=st->ple_hist[j]>=0&&st->ple_hist[j]<m->c.vocab;
    for(int j=0;ok&&m->mtp&&j+1<st->mtp_pend_n;j++)ok=st->mtp_pend_tok[j]>=0&&st->mtp_pend_tok[j]<m->c.vocab;
    if(!ok){bad=1;goto out;}
    q38_prefix_settle(m);   /* the chain's prompt-end snapshot is the host's before the state moves */
    /* the rows, block by block as the store keeps them, then the tail: from here the slot changes */
    for(int k=0;ok&&k<P/g_q38_ps.B;k++)
        if((ok=Q38_PSD_GET(buf,bb)))coli_ps_rows(parts,nparts,k*g_q38_ps.B,g_q38_ps.B,buf,0);
    if(ok&&P%g_q38_ps.B&&(ok=Q38_PSD_GET(buf,(size_t)(P%g_q38_ps.B)*pos)))
        coli_ps_rows(parts,nparts,P/g_q38_ps.B*g_q38_ps.B,P%g_q38_ps.B,buf,0);
#undef Q38_PSD_GET
    if(ok)q38_pin_state_copy(m,&st,0);   /* the state on the host, the devices told to take it up */
    m->kv_len=ok?P:0;
    q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,0,m->c.idx_ratio);
    kv_prefix_clear(&m->kvp);
    if(ok)kv_prefix_record(&m->kvp,ids,0,P);
#ifdef COLI_VULKAN
    q38c_rollback(m,-1,0);   /* every row came from the file: the mirrors take them all up again */
    q38c_mtp_host(m,0);
#endif
#ifdef COLI_CUDA
    q38cc_rollback(m,-1,0);
    q38cc_mtp_host(m,0);
#endif
    rc=ok?P:-1;
out:
    if(f)fclose(f);
    if(bad){
        remove(path);
        fprintf(stderr,"[PREFIX] disk: %s dropped (size, hash or state wrong)\n",path);
    }else if(rc>0)fprintf(stderr,"[PREFIX] %d of %d prompt tokens from disk (%s; the slot held %d)\n",P,np,path,held);
    else if(rc<0)fprintf(stderr,"[PREFIX] disk: %s failed part way: the prompt is read whole\n",path);
    fflush(stderr);
    q38_pin_state_free(st); free(buf); free(parts);
    return rc;
}
/* The deepest prefix of ids[0, np) the store holds, in RAM or on disk, past `held` (q38_ps_take_ram):
 * the positions now held; 0 nothing; -1 the slot emptied by a file that failed part way. The RAM's
 * when it reaches as far as the deepest file. */
static int q38_ps_take(Model *m,const int *ids,int np,int held){
    if(!q38_ps_on(m)||np<2)return 0;
    /* a few positions are worth a checkpoint here: its state back costs ~10 ms, a 38-token prompt's forward 65 (Qwen4-35B-A3B
     * on an RTX PRO 4000) */
    const int gain=coli_ps_min_gain(&g_q38_ps)<16?coli_ps_min_gain(&g_q38_ps):16;
    const int floor=held+gain;
    char path[1200];
    int dP=q38_psd_on(m)?q38_psd_find(m,ids,np,floor,path,sizeof path):0;
    if(!dP)return q38_ps_take_ram(m,ids,np,held,floor);
    int got=q38_ps_take_ram(m,ids,np,held,dP-1);
    for(int tries=0;!got&&dP>0&&tries<3;tries++)
        if(!(got=q38_psd_restore(m,path,ids,dP,np,held)))dP=q38_psd_find(m,ids,np,floor,path,sizeof path);   /* that one refused */
    return got?got:q38_ps_take_ram(m,ids,np,held,floor);
}
/* where a prompt read from `from` keeps checkpoints (coli_ps_marks): where its messages start */
static int q38_ps_marks(const Model *m,const int *ids,int np,int from,int *marks){
    static int start_id=-2;
    if(start_id==-2){
        start_id=-1;
        for(int k=0;k<g_nspecial&&g_sp_str&&start_id<0;k++)if(!strcmp(g_sp_str[k],"<|im_start|>"))start_id=g_sp_id[k];
    }
    if(start_id<0||!q38_ps_on(m))return 0;
    return coli_ps_marks(ids,np,from,g_q38_ps.B,&start_id,1,marks);
}

/* Where a chat prompt's answer starts: past its last "<|im_start|>assistant\n", when only the
 * template's opening of the answer follows it (a few tokens: Qwen3.8's "<think>\n"); -1 when
 * the prompt is not such a prompt. */
static int q38_answer_start(const int *ids,int np){
    static int *seq=NULL,n=-1;
    if(n<0){
        n=0;
        if(g_tok){const char *s="<|im_start|>assistant\n";encode_text_n(s,strlen(s),&seq,&n);}
    }
    if(n<=0||!ids)return -1;
    for(int j=np-n;j>=0&&j>=np-n-8;j--)
        if(!memcmp(ids+j,seq,(size_t)n*sizeof(int)))return j+n<np?j+n:-1;
    return -1;
}
/* An agent's conversations begin with the same long system prompt (Hermes: 14,500 tokens of
 * instructions and tools) and part right after its end. The live state and the prompt-end
 * snapshot run past that point, so every new conversation read the whole system prompt again
 * (25-30 s on Qwen3.8-Flash-Next IQ2_XS). A prompt whose first message is a system prompt of
 * COLI_HEAD_PIN_MIN tokens or more (1024 unset, 0 none) leaves a pin where it ends, in the pool
 * the client's pins use: the next prompt with that system prompt restores the deepest pin it
 * extends (coli_pin_best, the rows checked by kv_prefix_holds) and reads only what follows.
 * Q38_HEAD_PIN_MARKS="open|close" sets the message's markers (a byte tokenizer's tests). */
static int q38_head_pin_min(void){
    static int n=-2;
    if(n==-2){const char *e=getenv("COLI_HEAD_PIN_MIN");n=e&&*e?atoi(e):1024;if(n<0)n=0;}
    return n;
}
/* where the first message ends when it is such a system prompt and something follows it; -1 otherwise */
static int q38_head_end(const int *ids,int np){
    static int *op=NULL,*cl=NULL,no=-1,nc=-1;
    if(no<0){
        no=nc=0;
        const char *o="<|im_start|>system\n",*c="<|im_end|>\n",*e=getenv("Q38_HEAD_PIN_MARKS"),*bar=e?strchr(e,'|'):NULL;
        char ob[64],cb[64];
        if(bar&&bar>e&&bar[1]&&(size_t)(bar-e)<sizeof ob&&strlen(bar+1)<sizeof cb){
            memcpy(ob,e,(size_t)(bar-e));ob[bar-e]=0;snprintf(cb,sizeof cb,"%s",bar+1);o=ob;c=cb;
        }
        if(g_tok){encode_text_n(o,strlen(o),&op,&no);encode_text_n(c,strlen(c),&cl,&nc);}
    }
    const int least=q38_head_pin_min();
    if(least<=0||no<=0||nc<=0||!ids||np<no+nc||memcmp(ids,op,(size_t)no*sizeof(int)))return -1;
    for(int j=no;j+nc<=np;j++)
        if(!memcmp(ids+j,cl,(size_t)nc*sizeof(int)))return j+nc>=least&&j+nc<np?j+nc:-1;
    return -1;
}
static int q38_head_pinned(const int *ids,int h){
    for(int s=0;s<g_q38_pins.n;s++){
        const ColiPin *k=&g_q38_pins.slot[s];
        if(k->len==h&&k->ids&&k->state&&!memcmp(k->ids,ids,(size_t)h*sizeof(int)))return 1;
    }
    return 0;
}
static void q38_head_pin(Model *m,const int *ids,int h,const float *lo){
    coli_pin_pool_init(&g_q38_pins,m->c.vocab);
    ColiPin *k=coli_pin_store(&g_q38_pins,ids,h,lo);
    if(!k)return;
    Q38PinState *st=(Q38PinState*)k->state;
    if(q38_pin_state_copy(m,&st,1)){
        k->state=st;
        if(getenv("COLI_PREFIX_LOG"))fprintf(stderr,"[PREFIX] the %d-token system prompt pinned\n",h);
    }else k->len=0;   /* no state, no pin */
}

/* The prompt [from, np) in two stretches when the answer's opening follows its last turn: the
 * prompt-end snapshot is taken where the answer starts, not after the opening. A client that
 * sends an answer back without its reasoning renders "<think>" with what follows otherwise
 * ("\n\n</think>"): Hermes on Qwen3.8 left the snapshot one token short, and every turn read
 * 14,809 tokens again. *snapped: 1 when the snapshot was taken here. */
static float *q38_serve_prefill_at(Model *m,const int *ids,int from,int np,ColiPromptBreak *ctl,int snap_ok,int *snapped){
    *snapped=0;
    const int h=snap_ok?q38_head_end(ids,np):-1;
    if(h>from&&!q38_head_pinned(ids,h)){   /* the system prompt first, its pin, then the rest */
        float *lo=q38_serve_prefill(m,ids,from,h,ctl);
        if(!lo)return NULL;
        q38_head_pin(m,ids,h,lo);
        free(lo);
        from=h;
        double t0=now_s();
        if(q38_ps_save(m,ids,from))q38_psd_mark(m,ids,from);
        Q38_PFP("store save at %d: %.1f ms\n",from,(now_s()-t0)*1e3);
    }
    if(snap_ok){   /* in pieces where its messages start, the state there kept for later requests (q38_ps_save) */
        int marks[2],nm=q38_ps_marks(m,ids,np,from,marks);
        for(int k=0;k<nm;k++){
            if(marks[k]<=from)continue;
            float *lo=q38_serve_prefill(m,ids,from,marks[k],ctl);
            if(!lo)return NULL;
            free(lo);
            from=marks[k];
            double t0=now_s();
            if(q38_ps_save(m,ids,from))q38_psd_mark(m,ids,from);
            Q38_PFP("store save at %d: %.1f ms\n",from,(now_s()-t0)*1e3);
        }
    }
    const int a=snap_ok?q38_answer_start(ids,np):-1;
    if(a<=from)return q38_serve_prefill(m,ids,from,np,ctl);
    float *lo=q38_serve_prefill(m,ids,from,a,ctl);
    if(!lo)return NULL;
    q38_pf_mark("answer start",a,np);
    *snapped=q38_prefix_cache_save(m,ids,a,lo,0);
    q38_pf_mark("snapshot",a,np);
    free(lo);
    return q38_serve_prefill(m,ids,a,np,ctl);
}

/* COLI_PREFIX_LOG, a prompt that reused nothing: how far it follows what the engine holds (the
 * live state's tokens, the prompt-end snapshot's) and the text where it stops. A model with
 * recurrent layers restarts only from those two places, so a client that changes its history
 * before them (a system prompt with the time in it, an answer sent back without its
 * reasoning) re-reads the whole conversation every turn: this says where. */
static int q38_common_len(const int *a,int na,const int *b,int nb){
    int n=na<nb?na:nb,i=0;
    if(!a||!b)return 0;
    while(i<n&&a[i]==b[i])i++;
    return i;
}
static void q38_log_ids_text(const char *what,const int *ids,int from,int to){
    if(!g_tok||!ids)return;
    if(from<0)from=0;
    fprintf(stderr,"%s \"",what);
    for(int i=from;i<to;i++){
        unsigned char *t=NULL;int n=0;
        if(decode_id_alloc(ids[i],&t,&n))break;
        for(int j=0;j<n;j++){
            unsigned char ch=t[j];
            if(ch=='\n')fputs("\\n",stderr);else if(ch<32)fprintf(stderr,"\\x%02x",ch);else fputc(ch,stderr);
        }
        free(t);
    }
    fputs("\"\n",stderr);
}
static void q38_prefix_miss_log(Model *m,const int *ids,int np){
    int hl=m->kvp.fed?m->kvp.len:0,sl=g_q38_prefix.valid?g_q38_prefix.len:0;
    int dl=q38_common_len(ids,np,m->kvp.fed,hl),ds=q38_common_len(ids,np,g_q38_prefix.ids,sl);
    fprintf(stderr,"[PREFIX] the prompt follows the live state for %d of its %d tokens, the prompt-end snapshot for %d of %d\n",
            dl,hl,ds,sl);
    const int at=dl>=ds?dl:ds,*held=dl>=ds?m->kvp.fed:g_q38_prefix.ids,len=dl>=ds?hl:sl;
    if(at>=len)return;   /* it follows all of it: what stopped the reuse was not the text */
    q38_log_ids_text("[PREFIX]   before:",ids,at-16,at);
    q38_log_ids_text("[PREFIX]   prompt:",ids,at,at+16<np?at+16:np);
    q38_log_ids_text("[PREFIX]   held:  ",held,at,at+16<len?at+16:len);
}

/* lone: one conversation, whose prompt reads its STOP or CANCEL while it is read
 * (q38_serve_prefill); the multiplexed loop owns its command stream and passes 0. */
static int q38_serve_start(Model *m, ServeReq *q, int **ids_out, int *np_out, float **lo_out,
                           Q38ReqClock *clk, int lone){
    int *ids=NULL, np=0;
#ifdef COLI_VULKAN
    if(lone) q38c_retry(m);   /* a chain that stopped with the device alive comes back (vkc_chain_retry) */
#endif
    q38_pf_mark(NULL,0,0);
    double pf_e=now_s();
    encode_text_n(q->payload,(size_t)q->plen,&ids,&np); /* byte-counted prompt; qwen38 adds no BOS */
    if(np>8)Q38_PFP("encode %d tokens: %.1f ms\n",np,(now_s()-pf_e)*1e3);
    q38_pf_mark("encoded",np,0);
    if(g_pending_image.present&&!lone){
        /* a picture's answer turns by its 3D rope positions (q38_vision_attach) for as long as it
         * decodes; a multiplexed step's rows carry one position each */
        printf("ERROR %s BAD_IMAGE images need KV_SLOTS=1 (one conversation at a time)\n",q->id);
        fflush(stdout); q38_pending_image_clear(); free(ids); return 0;
    }
    if(g_pending_image.present){
        /* Le patch arrivano gia' float32 dal gateway: qui si controlla solo che
         * ce ne sia un numero intero e che la griglia le giustifichi, perche' un
         * conteggio storto darebbe una torre alimentata con byte disallineati. */
        Cfg *vc=&m->c;
        int features=vc->vis_in_ch*vc->vis_temporal*vc->vis_patch*vc->vis_patch;
        uint64_t want=(uint64_t)g_pending_image.grid_h*g_pending_image.grid_w*features*sizeof(float);
        if(!m->vis_ready||g_pending_image.bytes!=want){
            printf("ERROR %s BAD_IMAGE bytes=%llu expected=%llu\n",q->id,
                   (unsigned long long)g_pending_image.bytes,(unsigned long long)want);
            fflush(stdout); q38_pending_image_clear(); free(ids); return 0;
        }
        if(q38_vision_attach(m,(const float*)g_pending_image.patches,
                             g_pending_image.grid_h,g_pending_image.grid_w,ids,np)<0){
            printf("ERROR %s BAD_IMAGE the prompt and the grid disagree\n",q->id);
            fflush(stdout); q38_pending_image_clear(); free(ids); return 0;
        }
        q38_pending_image_clear();
    }
    int max_ctx=m->kv_cap;
    /* max_tokens=0 in modalita jev: leggere il prompt e fermarsi (serve_codec.h) */
    int budget = q38_serve_budget(np, q->max_tok, max_ctx, q->logprobs > 0);
    if(budget < 0){
        printf("ERROR %s CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d\n",q->id,np,q->max_tok,max_ctx);
        q38_vision_detach(m);   /* else the next request's rows at these positions would be the picture's */
        fflush(stdout); free(ids); return 0;
    }
    if(budget < q->max_tok){
        fprintf(stderr,"[serve] max_tokens %d clamped to %d (context %d - prompt %d); raise Q38_MAXT for longer answers\n",
                q->max_tok, budget, max_ctx, np);
        q->max_tok = budget;
    }
    printf("ACCEPT %s %d\n",q->id,np); fflush(stdout);
    q38_pf_mark("accepted",np,0);
    double pf_a=now_s();
    if(lone)q38_park_decide(m,ids,np,q->max_tok);   /* a conversation parked by the last request: back, kept or dropped */
    q38_pf_mark("park decided",np,0);
    clk->started=now_s(); clk->hits=m->hits; clk->misses=m->miss; clk->timers=m->timers; qt_counters(&clk->qt); q38_mask_snap(clk->mask);
    /* Prima gli scatti CHIESTI, e il piu profondo: sono punti di ritorno che
     * il client ha dichiarato, e battono la cache automatica, che insegue solo
     * l'ultimo prompt. Se nessuno serve, si ricade su quella. */
    int reuse=0; const float *pin_lo=NULL;
    /* Image embeddings are not described by token identity. */
    if(m->vis_map && m->vis_rows_n>0){
        kv_prefix_taint(&m->kvp);q38_prefix_cache_invalidate();
    }
    /* The live state first. After a turn it holds the prompt AND the answer this
     * engine wrote, recorded where they were fed (q38_spec_end undoes the drafts
     * nobody consumed), and a chat's next request begins with both: only its new
     * text is read. The snapshot below stops at the previous prompt's end, so
     * with it every turn re-read the whole answer before (15.8-24.5 s for a
     * 1,712-token second turn on a CPU box). An echo request (logprobs) still
     * goes through a snapshot: its first fresh token's predictor is the logits
     * saved with one. */
    /* COLI_KV_PREFIX=0 reads every prompt from the start (the B arm of the A/B
     * that shows reuse changes nothing but the time); a pin the client asked
     * for still counts. */
    const char *kv_prefix_env=getenv("COLI_KV_PREFIX");
    int prefix_off=kv_prefix_env&&*kv_prefix_env=='0';
    const char *reused_from="the live state";
    if(!q->logprobs&&!prefix_off){
        int live=kv_prefix_reuse(&m->kvp,ids,np);
        if(live>0&&m->kv_len==live)reuse=live;
    }
    const float *reuse_lo = NULL;
    if(!reuse)reused_from="a pin";
    if(!reuse){
        int ps=coli_pin_best(&g_q38_pins,ids,np);
        while(ps>=0){
            ColiPin *k=&g_q38_pins.slot[ps];
            Q38PinState *st=(Q38PinState*)k->state;
            /* Pins omit K/V/indexer rows. Reject one whose rows were overwritten. */
            if(st && kv_prefix_holds(&m->kvp,k->ids,k->len) &&
               q38_pin_state_copy(m,&st,0)){
                m->kv_len=k->len; m->kvp.len=k->len;
                q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,k->len,m->c.idx_ratio);
                reuse=k->len; pin_lo=k->logit; reuse_lo=k->logit;
                coli_pin_touch(&g_q38_pins,ps);
                break;
            }
            k->len=0;
            ps=coli_pin_best(&g_q38_pins,ids,np);
        }
    } else if(reuse==np && g_q38_prefix.valid && g_q38_prefix.len==np &&
              g_q38_prefix.ids && memcmp(g_q38_prefix.ids,ids,(size_t)np*sizeof(int))==0){
        reuse_lo=q38_prefix_cached_logits(m);
    }
    if(!reuse&&!prefix_off){
        reuse=q38_prefix_restore(m,ids,np);
        if(reuse){ reused_from="the prompt-end snapshot"; reuse_lo=q38_prefix_cached_logits(m); }
    }
    q38_pf_mark("reuse looked up",reuse,np);
    /* the prompt the store holds further than the slot does: another conversation's on the same
     * system prompt, this one's before another took the slot or on the other slot (q38_ps_take) */
    if(!q->logprobs&&!prefix_off&&!(m->vis_map&&m->vis_rows_n>0)){
        int got=q38_ps_take(m,ids,np,reuse);
        q38_pf_mark("store taken",got,np);
        if(got<0){reuse=0;pin_lo=NULL;reuse_lo=NULL;}   /* a file failed part way: the slot is empty */
        else if(got){reuse=got;pin_lo=NULL;reuse_lo=NULL;reused_from="the store";}
    }
    if(getenv("COLI_PREFIX_LOG")){
        if(reuse)
            fprintf(stderr,"[PREFIX] reusing %d of %d prompt tokens (%.0f%%) from %s\n",
                    reuse,np,100.0*reuse/np,reused_from);
        else{
            fprintf(stderr,"[PREFIX] no reuse: held=%d prompt=%d%s%s\n",m->kvp.len,np,
                    m->kvp.tainted?" tainted":"",prefix_off?" (COLI_KV_PREFIX=0)":"");
            q38_prefix_miss_log(m,ids,np);
        }
        fflush(stderr);
    }
    /* L'eco vale per il prefill, e il predittore del primo token fresco sono i
     * logit salvati con lo stato che si e appena rimesso. reuse==np e il caso
     * "prompt identico": li non c'e nessun token fresco da leggere. */
    g_echo_k=q->logprobs; g_echo_id=q->id;
    g_echo_pin_logit=(reuse>0&&reuse<np)
                     ? (pin_lo?pin_lo:reuse_lo) : NULL;
    float *lo=NULL;
    ColiPromptBreak ctl={.poll=q38_prompt_poll,.id=q->id},*pc=lone?&ctl:NULL;
    /* the prompt-end snapshot where the answer starts (q38_serve_prefill_at): not for an echo
     * (its logits per row), a pin (its own) or a picture's rows */
    int snapped=0;const int snap_ok=!prefix_off&&!q->logprobs&&!q->pin&&!(m->vis_map&&m->vis_rows_n>0);
    if(reuse==np){
        const float *cached=reuse_lo;
        if(!cached){
            q38_prefix_cache_invalidate();reset_recurrent(m);m->kv_len=0;
            q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,0,m->c.idx_ratio);
            lo=q38_serve_prefill(m,ids,0,np,pc);reuse=0;
        }else{
            lo=falloc(m->c.vocab);
            memcpy(lo,cached,(size_t)m->c.vocab*sizeof(float));
        }
    }else if(reuse>0){
        lo=q38_serve_prefill_at(m,ids,reuse,np,pc,snap_ok,&snapped);
    }else{
        if(lone&&!prefix_off&&!q->logprobs)q38_park(m,np,q->max_tok);   /* a short request: the conversation kept apart */
        q38_pf_mark("parked",np,0);
        /* A miss invalidates the snapshot before reset so no later request can
         * pair its recurrent state with the old token record. */
        q38_prefix_cache_invalidate();reset_recurrent(m);m->kv_len=0;
        q38_qsa_pk_drop_from(m->qsa_pk,m->c.layers,0,m->c.idx_ratio);
        lo=q38_serve_prefill_at(m,ids,0,np,pc,snap_ok,&snapped);
    }
    g_echo_k=0; g_echo_id=NULL; g_echo_pin_logit=NULL;   /* la lettura e finita col prefill */
    double pf_b=now_s();
    if(ctl.control){
        /* stopped while reading: what was read stays the live state; a STOP ends the turn
         * with no token, a CANCEL with the error the gateway waits for */
        coli_prompt_break_log(ctl.control==3,m->kvp.len,np);
        if(ctl.control==3)coli_serve_write_error(stdout,q->id,"CANCELLED");
        else{
            ColiServeDone done={0,0.0,0.0,rss_gb(),np,0};
            coli_serve_write_done(stdout,q->id,&done);
        }
        fflush(stdout);
        q38_vision_detach(m);   /* a picture's positions and rows must not reach the next request */
        free(ids);
        return 0;
    }
    /* Una fotografia chiesta esplicitamente sopravvive alle richieste che la
     * estendono; la si lascia andare solo quando non e servita a niente
     * (reuse==0: il prompt nuovo non comincia piu con lei), cosi la chat
     * normale ritrova subito il suo riuso di prefisso. */
    /* Uno scatto chiesto va nel pool, dove nessun'altra richiesta lo
     * sovrascrive; la cache automatica resta libera di inseguire la chat. */
    if(q->pin&&lo){
        coli_pin_pool_init(&g_q38_pins,m->c.vocab);
        ColiPin *k=coli_pin_store(&g_q38_pins,ids,np,lo);
        if(k){
            Q38PinState *st=(Q38PinState*)k->state;
            if(q38_pin_state_copy(m,&st,1)){ k->state=st; fprintf(stderr,"[PIN] scatto a %d token\n",np); }
            else k->len=0;                 /* senza stato lo scatto e una bugia */
        }
    }
    q38_pf_mark("prefilled",reuse,np);
    if(reuse!=np&&!snapped&&
       !q38_prefix_cache_save(m,ids,np,lo,0)&&getenv("Q38_PREFIX_LOG"))
        fprintf(stderr,"[qwen38 prefix] cache disabled for request %s (state snapshot unavailable)\n",q->id);
    if(getenv("Q38_PREFIX_LOG"))
        fprintf(stderr,"[qwen38 prefix] request=%s reused=%d/%d\n",q->id,reuse,np);
    Q38_PFP("request %d tokens (reuse %d): accept->prefill done %.1f ms, snapshot save %.1f ms\n",np,reuse,(pf_b-pf_a)*1e3,(now_s()-pf_b)*1e3);
    if(m->draft_vocab)draft_vocab_begin(m->draft_vocab,ids,np,reuse);
    /* the prompt has been read: what follows is the decode's share of the request */
    clk->prefill_hits=m->hits; clk->prefill_misses=m->miss; clk->prefill_timers=m->timers;
    qt_counters(&clk->prefill_qt); q38_mask_snap(clk->prefill_mask);
    q38_pf_mark("serve start done",np,0);
    *ids_out=ids; *np_out=np; *lo_out=lo;
    return 1;
}

#ifdef COLI_CUDA
/* Q38_GPU_SAMPLE: draw from the GPU-extracted nucleus candidates (cc_sample_rows); falls back to reading
 * the full logit row from ch->outdev when the candidate list cannot stand for the row. */
static int q38_spec_pick_card(Q38Spec *sp, int V, float temp, float top_p) {
    sp->temp = temp; sp->top_p = top_p;
    const CcSampleHdr *h; const CcSampleCand *cd;
    const int r = sp->card_row;
    if (q38cc_card_row(sp->card_m, r, sp->card_seq, &h, &cd)) {
        if (!h->flags && h->n > 0 && temp == sp->card_t && top_p == sp->card_p) {
            const int need_mtp_settle = (temp > 0.f && sp->q_ok && sp->ahead_n && sp->ahead_i < sp->ahead_n && sp->ahead_src == SPEC_SRC_MTP);
            if (!need_mtp_settle && h->picked > 0 && h->picked <= V) return h->picked - 1;
            SampleProb *rank = (SampleProb *)malloc((size_t)h->n * sizeof *rank);
            double kept = 0.0;
            int n = rank ? serve_nucleus_cand((const SampleCand *)cd, h->n, h->mx, h->sum, h->last, temp, top_p, rank, &kept) : -1;
            if (n > 0) {
                if (need_mtp_settle) {
                    const int i = sp->ahead_i;
                    const SpecQ *q = &sp->q[i - 1];
                    const int draft = sp->ids[i];
                    /* Update soft gate stats directly from sparse nucleus (exact P(t) = rank[j].p / kept). */
                    double p_top = 0.0, ov = 0.0, pd = 0.0;
                    for (int j = 0; j < n; j++) {
                        double pj = rank[j].p / kept;
                        if (rank[j].id == q->id[0]) p_top = pj;
                        if (rank[j].id == draft) pd = pj;
                        double qj = specq_prob(q, rank[j].id);
                        if (qj > 0.0) ov += (pj < qj ? pj : qj);
                    }
                    spec_soft_gate_observe_ab(&g_q38_soft, ov, p_top);
                    if (sp->drawn) {
                        double keep = q38_rand01();
                        double res  = q38_rand01();
                        double qd = specq_prob(q, draft);
                        g_q38_soft.drawn_drafts++;
                        if (qd > 0.0 && keep * qd <= pd) {
                            g_q38_soft.drawn_kept++;
                            free(rank);
                            return draft;
                        }
                        double rtot = 0.0;
                        for (int j = 0; j < n; j++) {
                            double d = rank[j].p / kept - specq_prob(q, rank[j].id);
                            if (d > 0.0) rtot += d;
                        }
                        int tok = rank[0].id;
                        if (rtot > 0.0) {
                            double thr = res * rtot, acc = 0.0;
                            for (int j = 0; j < n; j++) {
                                double d = rank[j].p / kept - specq_prob(q, rank[j].id);
                                if (d > 0.0) { acc += d; if (acc >= thr) { tok = rank[j].id; break; } }
                            }
                        }
                        free(rank);
                        return tok;
                    }
                }
                double u = q38cc_sample_u(sp->card_m);
                int tok = u >= 0.0 ? serve_draw_u(rank, n, kept, u) : serve_draw(rank, n, kept);
                free(rank);
                return tok;
            }
            free(rank);
        }
        float *row = falloc(V);
        if (q38cc_logit_row(sp->card_m, r, sp->card_seq, row)) {
            int tok = q38_spec_pick(sp, row, V, temp, top_p);
            free(row);
            return tok;
        }
        free(row);
    }
    fprintf(stderr, "[chain] qwen38: GPU sample row unavailable; aborting\n");
    exit(1);
}
#endif

static void q38_pen_reset(Model *m) {
    static int env_init = 0, env_win = 256;
    static float env_pres = 0.f, env_rep = 1.f;
    if (!env_init) {
        env_init = 1;
        const char *ep = getenv("Q38_PRESENCE_PENALTY");
        const char *er = getenv("Q38_REPEAT_PENALTY");
        const char *ew = getenv("Q38_REPEAT_LAST_N");
        if (ep && *ep) env_pres = (float)atof(ep);
        if (er && *er) env_rep = (float)atof(er);
        if (ew && *ew) { int w = atoi(ew); if (w >= 0) env_win = w; }
        if (env_pres < 0.f) env_pres = 0.f;
        if (env_rep < 1.f) env_rep = 1.f;
        if (env_win > 2048) env_win = 2048;
        if (env_pres > 0.f || env_rep > 1.f)
            fprintf(stderr, "[qwen38] logit penalty active: presence=%.2f repeat=%.2f window=%d\n",
                    env_pres, env_rep, env_win);
    }
    m->pen_pres = env_pres;
    m->pen_rep = env_rep;
    m->pen_win = env_win;
    m->pen_n = 0;
    m->pen_ring_pos = 0;
    m->pen_ring_len = 0;
    if (env_pres <= 0.f && env_rep <= 1.f) return;
    if (!m->pen_ids) m->pen_ids = (int *)malloc(2048 * sizeof(int));
    if (env_win > 0 && !m->pen_ring) m->pen_ring = (int *)malloc((size_t)env_win * sizeof(int));
    if (!m->pen_seen) {
        m->pen_seen = (uint32_t *)calloc((size_t)m->c.vocab, sizeof(uint32_t));
        m->pen_stamp = 0;
    }
    if (++m->pen_stamp == 0 && m->pen_seen) {
        memset(m->pen_seen, 0, (size_t)m->c.vocab * sizeof(uint32_t));
        m->pen_stamp = 1;
    }
}
static void q38_pen_push(Model *m, int tk) {
    if ((m->pen_pres <= 0.f && m->pen_rep <= 1.f) || !m->pen_ids || !m->pen_seen) return;
    if ((unsigned)tk >= (unsigned)m->c.vocab) return;
    if (m->pen_win <= 0) {
        if (m->pen_seen[tk] != m->pen_stamp && m->pen_n < 2048) {
            m->pen_seen[tk] = m->pen_stamp;
            m->pen_ids[m->pen_n++] = tk;
        }
        return;
    }
    if (!m->pen_ring) return;
    m->pen_ring[m->pen_ring_pos] = tk;
    m->pen_ring_pos = (m->pen_ring_pos + 1) % m->pen_win;
    if (m->pen_ring_len < m->pen_win) m->pen_ring_len++;
    if (++m->pen_stamp == 0) {
        memset(m->pen_seen, 0, (size_t)m->c.vocab * sizeof(uint32_t));
        m->pen_stamp = 1;
    }
    int n = 0;
    for (int i = 0; i < m->pen_ring_len; i++) {
        int id = m->pen_ring[i];
        if ((unsigned)id < (unsigned)m->c.vocab && m->pen_seen[id] != m->pen_stamp && n < 2048) {
            m->pen_seen[id] = m->pen_stamp;
            m->pen_ids[n++] = id;
        }
    }
    m->pen_n = n;
}
static void q38_pen_apply_cpu(const Model *m, float *lo, int V, float temp) {
    if (!lo || temp <= 0.f || m->pen_n <= 0 || !m->pen_ids) return;
    const float pp = m->pen_pres, rp = m->pen_rep;
    if (pp <= 0.f && rp <= 1.f) return;
    for (int i = 0; i < m->pen_n; i++) {
        int id = m->pen_ids[i];
        if ((unsigned)id < (unsigned)V) {
            float v = lo[id];
            if (rp > 1.f) v = v > 0.f ? v / rp : v * rp;
            if (pp > 0.f) v -= pp;
            lo[id] = v;
        }
    }
}

static int serve_one_turn(Model *m, ServeReq *q);
/* one request; a conversation parked for it (q38_park) waits for the next request (q38_park_decide) */
static int serve_one(Model *m, ServeReq *q){
    return serve_one_turn(m,q);
}
static int serve_one_turn(Model *m, ServeReq *q){
    int *ids=NULL, np=0; float *lo=NULL; Q38ReqClock clk;
    if(!q38_serve_start(m,q,&ids,&np,&lo,&clk,1)) return 0;
    double request_started=clk.started;
    uint64_t hits_before=clk.hits, misses_before=clk.misses;
    Q38Timers timers_before=clk.timers;
    int gen=0, limited=1, cancelled=0, stopped=0, input_eof=0;
    int eos_ids[4];int n_eos=serve_eos_ids(eos_ids,4,m->c.eos_id,m->c.vocab);
    /* Q38_MTP=1: the head drafts and a verify forward checks it; every token
     * is still sampled from the exact logits below, greedy or not. */
    Q38Spec spec=q38_spec_begin(m,ids,np);
    spec.greedy=q->temp<=0.f&&q->logprobs<=0&&!dump_on();   /* every pick the argmax and nothing else read: a step's pick may come without its logits (DUMP reads them) */
    spec.temp=q->temp; spec.top_p=q->top_p;
#ifdef COLI_CUDA
    spec.card=!spec.greedy&&q->temp>0.f&&q->top_p>0.f&&q->top_p<1.f&&q->logprobs<=0&&!dump_on();
#endif
    int picked=-1;
    double first_token_at=0.0,last_token_at=0.0;
    unsigned char sbuf[16]; int sbn=0;
    q38_pen_reset(m);
    for(int s=0;s<q->max_tok;s++){
        while(!input_eof&&coli_stdin_readable()){
            int control=serve_read_req(stdin,stdout,NULL,q->id);
            if(control<0){input_eof=1;break;}
            if(control==1)stopped=1;
            if(control==3)cancelled=1;
        }
        if(cancelled||stopped)break;
        if(!spec.card_valid) dump_logits(lo, m->c.vocab);
        int tk = picked>=0 ? picked
#ifdef COLI_CUDA
               : spec.card_valid ? q38_spec_pick_card(&spec, m->c.vocab, q->temp, q->top_p)
#endif
               : (q38_pen_apply_cpu(m, lo, m->c.vocab, q->temp), q38_spec_pick(&spec, lo, m->c.vocab, q->temp, q->top_p));
        char lptail[1024]; lptail[0]=0;
        if(q->logprobs>0) coli_logprob_tail(lptail,sizeof lptail,lo,m->c.vocab,tk,q->logprobs);
        free(lo); lo=NULL;
        int is_eos=0; for(int e=0;e<n_eos;e++) if(tk==eos_ids[e]) is_eos=1;
        if(is_eos){ limited=0; break; }
        double token_at=now_s();
        if(!gen)first_token_at=token_at;
        last_token_at=token_at;
        unsigned char *token=NULL;int token_n=0;
        if(decode_id_alloc(tk,&token,&token_n)){fprintf(stderr,"[decode] out of memory\n");exit(1);}
        if(token_n>(INT_MAX-3)/3){free(token);fprintf(stderr,"[decode] token is too large\n");exit(1);}
        int chunk_cap=token_n*3+3;
        unsigned char *chunk=(unsigned char*)malloc((size_t)chunk_cap);int chunk_n=0;
        if(!chunk||utf8_drain(sbuf,&sbn,token,token_n,chunk,chunk_cap,&chunk_n)<0){
            free(chunk);free(token);fprintf(stderr,"[decode] invalid output capacity\n");exit(1);
        }
        if(q->logprobs>0) serve_data_lp(q->id,(char*)chunk,chunk_n,lptail);
        else if(chunk_n>0) serve_data(q->id,(char*)chunk,chunk_n);
        free(chunk);free(token);
        serve_hits_live(m);
        gen++;
        q38_pen_push(m, tk);
        while(!input_eof&&coli_stdin_readable()){
            int control=serve_read_req(stdin,stdout,NULL,q->id);
            if(control<0){input_eof=1;break;}
            if(control==1)stopped=1;
            if(control==3)cancelled=1;
        }
        if(cancelled||stopped){limited=0;break;}
        /* The next logits are not needed after the final requested token.
         * A next request that continues this conversation reads the token in
         * its own prompt, after the live state's last one, so stepping here
         * would only run a decode pass that prefill repeats. */
        if(s == q->max_tok - 1) break;
        if(m->draft_vocab)draft_vocab_count_token(m->draft_vocab,tk);
        lo = q38_spec_step(m, &spec, tk, np+s, q->max_tok-1-s);
        picked = lo ? spec.next_tok : -1;
    }
    q38_spec_end(m, &spec);
    /* I vettori dell'immagine valgono per QUESTO turno soltanto: lasciarli
     * agganciati farebbe rispondere la richiesta successiva sulla foto
     * precedente, e la mappa e' per posizione assoluta, quindi combacerebbe
     * silenziosamente invece di dare errore. */
    q38_vision_detach(m);
    free(lo); free(ids);
    if(cancelled){coli_serve_write_error(stdout,q->id,"CANCELLED");return input_eof?-1:0;}
    if(stopped)limited=0;
    unsigned char tail[3];int tail_n=0;
    if(utf8_finish(sbuf,&sbn,tail,sizeof tail,&tail_n)<0){
        fprintf(stderr,"[decode] invalid UTF-8 finalization\n");exit(1);
    }
    if(tail_n)serve_data(q->id,(char*)tail,tail_n);
    double wall_s=now_s()-request_started;
    double decode_s=gen>1?last_token_at-first_token_at:0.0;
    uint64_t hits=m->hits-hits_before,misses=m->miss-misses_before;
    Q38Timers timers=q38_tm_delta(&m->timers,&timers_before);
    ColiServeDone done={gen,q38_decode_rate(gen,decode_s),
                        q38_cache_hit_percent(hits,misses),rss_gb(),np,limited};
    coli_serve_write_done(stdout,q->id,&done);
    /* Stable dashboard contract.  Disk service and synchronous miss wait
     * intentionally overlap; all finer Qwen phases remain available through
     * COLI_TIMERS=1 without widening the shared frame. */
    char profile[256];int profile_bytes=q38_format_prof(profile,sizeof profile,wall_s,np,gen,&timers);
    if(profile_bytes>0)fwrite(profile,1,(size_t)profile_bytes,stdout);
    else fprintf(stderr,"[qwen38] internal error: PROF frame overflow\n");
    fflush(stdout);
    /* the conversation as the turn left it, for its next turn after another took the slot (one as
     * long as a parked one at least: COLI_PARK_MIN); the marks' files first, before its save evicts them */
    q38_pf_mark("turn done",m->kv_len,0);
    q38_psd_flush(m);
    q38_pf_mark("marks flushed",m->kv_len,0);
    {
        const char *mn=getenv("COLI_PARK_MIN");
        const int least=mn&&atoi(mn)>0?atoi(mn):Q38_PARK_MIN;
        if(m->kv_len>=least&&m->kvp.len==m->kv_len)q38_ps_save(m,m->kvp.fed,m->kv_len);
        q38_ps_save_answer(m);
    }
    q38_pf_mark("store saved",m->kv_len,0);
    serve_hits(m);
    q38_tm_report_bank(&timers,"request");
    q38_report_request_split(m,&clk,q->id);
    q38_mask_request(&clk,q->id);
    {char scope[96];snprintf(scope,sizeof scope,"turn %s",q->id);q38_spec_report(m,&spec,scope);q38_vocab_report(m,scope);}
    q38_spec_free(&spec);
    return input_eof?-1:0;
}

/* ---- several conversations at once (KV_SLOTS>1) -----------------------------
 * The gateway's cache slots, each a conversation with a state of its own (Q38Seq,
 * qwen38_core.h). A SUBMIT on a free slot starts its request at once: the prompt goes
 * in through the same q38_serve_start as a lone request's, on that slot's state, with
 * its pins and its own prefix cache. Then every step picks the next token of each
 * active request from its logits and runs one forward over a row of each
 * (q38_forward_rows): the matrices and the experts are read once for all of them. A
 * request's frames are a lone request's; they interleave by id. Nothing drafts
 * (speculation follows one conversation), and the slot keeps its state between turns,
 * so a conversation's next turn reuses its prompt as a lone serve's does. */
static int g_q38_mux_slots = 1;
static Q38Seq *g_q38_mux_seq;              /* [slots]: the conversations the Model does not hold */
/* g_q38_mux_busy: the slots whose requests run (qwen38_core.h, before the chains) */
static Q38PrefixCache *g_q38_mux_prefix;   /* [slots]: their prefix caches */
static int g_q38_mux_cur;                  /* the slot the Model holds, -1 when every one is parked */

/* The state a serve allocates once it runs: the attention layers' K, V and index keys
 * at the context for every slot (the MTP head's rows with one), the DeltaNet layers'
 * state for the slots past the Model's. Pages the RAM does not count until they are
 * written, which a host pool (the Vulkan tier's, the CUDA chain's) must leave. */
static size_t q38_state_later(Model *m){
    const Cfg *c=&m->c;
    int ctx=m->max_t>0?m->max_t:qwen38_max_ctx();
    if(ctx>c->max_positions)ctx=c->max_positions;
    /* K and V in the caches' elements (halves where q38_kv16 rounds them, Q38Kv), the index keys floats */
    const size_t pos=(size_t)2*c->kv_heads*c->head_dim*q38_kv_es()+(size_t)c->idx_dim*sizeof(float);
    size_t t=(size_t)ctx,kv=0,dn=0;
    for(int i=0;i<c->layers;i++)
        if(c->is_attn[i])kv+=t*pos;
        else dn+=((size_t)c->dn_vheads*c->dn_kdim*c->dn_vdim+(size_t)c->dn_conv_dim*(c->dn_convk-1))*sizeof(float);
    if(g_q38_kv_defer)kv=0;   /* Q38_KV_HOSTBANK=0: attention rows live on the card only */
    int n=g_q38_mux_slots>1?g_q38_mux_slots:1;
    size_t mtp=q38_layer_rows(m)>c->layers&&n==1?t*pos:0;
    return kv*(size_t)n+dn*(size_t)(n-1)+mtp;
}


typedef struct {
    ServeReq q;
    int active, stop, cancel, limited;
    int waiting; unsigned long long wseq;   /* read, waiting for a place on the card (q38_mux_room), in arrival order */
    int *ids, np, gen, picked;
    float *lo;                      /* the logits the next pick reads */
    Q38ReqClock clk;
    double first_token_at, last_token_at;
    unsigned char sbuf[16]; int sbn;
} Q38MuxReq;

static void q38_mux_bind(Model *m,int slot){
    if(g_q38_mux_cur==slot)return;
    q38_prefix_settle(m);   /* another sequence's snapshot will take the chain's copy */
    for(int k=0;k<2;k++){   /* the held one back to its place, then the asked one in */
        int x=k?slot:g_q38_mux_cur;
        if(x<0)continue;
        q38_seq_swap(m,&g_q38_mux_seq[x]);
        Q38PrefixCache t=g_q38_prefix; g_q38_prefix=g_q38_mux_prefix[x]; g_q38_mux_prefix[x]=t;
    }
    g_q38_mux_cur=slot;
#ifdef COLI_CUDA
    q38cc_mux_enter(m,slot);   /* its place's arrays the chain's (-1: the chain's back into their place) */
#endif
#ifdef COLI_VULKAN
    q38c_mux_enter(m,slot);
#endif
}

/* Slot 0 is the Model's own state; the others get theirs here. 0: out of memory. */
static int q38_mux_alloc(Model *m){
    int n=g_q38_mux_slots;
    g_q38_mux_seq=(Q38Seq*)calloc((size_t)n,sizeof *g_q38_mux_seq);
    g_q38_mux_prefix=(Q38PrefixCache*)calloc((size_t)n,sizeof *g_q38_mux_prefix);
    if(!g_q38_mux_seq||!g_q38_mux_prefix)return 0;
    for(int i=1;i<n;i++)if(!q38_seq_alloc(m,&g_q38_mux_seq[i]))return 0;
    g_q38_mux_cur=0;
    return 1;
}
static void q38_mux_free(Model *m){
    if(!g_q38_mux_seq)return;
    for(int i=0;i<g_q38_mux_slots;i++){q38_mux_bind(m,i);q38_prefix_cache_release(m);}
    q38_mux_bind(m,0);   /* the Model's own state back where q38_model_free looks */
    for(int i=1;i<g_q38_mux_slots;i++)q38_seq_free(m,&g_q38_mux_seq[i]);
    free(g_q38_mux_seq);free(g_q38_mux_prefix);g_q38_mux_seq=NULL;g_q38_mux_prefix=NULL;
}

/* A request's end, as serve_one ends one: the UTF-8 tail, DONE and PROF, or the
 * ERROR of a cancel. */
static void q38_mux_finish(Model *m,Q38MuxReq *r){
    free(r->lo);r->lo=NULL;free(r->ids);r->ids=NULL;r->active=0;r->picked=-1;
    if(g_q38_mux_busy&&r->q.slot>=0&&r->q.slot<g_q38_mux_slots)g_q38_mux_busy[r->q.slot]=0;   /* its place may go to a waiting one */
    if(r->cancel){coli_serve_write_error(stdout,r->q.id,"CANCELLED");return;}
    if(r->stop)r->limited=0;
    unsigned char tail[3];int tail_n=0;
    if(utf8_finish(r->sbuf,&r->sbn,tail,sizeof tail,&tail_n)<0){
        fprintf(stderr,"[decode] invalid UTF-8 finalization\n");exit(1);
    }
    if(tail_n)serve_data(r->q.id,(char*)tail,tail_n);
    double wall_s=now_s()-r->clk.started;
    double decode_s=r->gen>1?r->last_token_at-r->first_token_at:0.0;
    uint64_t hits=m->hits-r->clk.hits,misses=m->miss-r->clk.misses;
    Q38Timers timers=q38_tm_delta(&m->timers,&r->clk.timers);
    ColiServeDone done={r->gen,q38_decode_rate(r->gen,decode_s),
                        q38_cache_hit_percent(hits,misses),rss_gb(),r->np,r->limited};
    coli_serve_write_done(stdout,r->q.id,&done);
    char profile[256];int profile_bytes=q38_format_prof(profile,sizeof profile,wall_s,r->np,r->gen,&timers);
    if(profile_bytes>0)fwrite(profile,1,(size_t)profile_bytes,stdout);
    else fprintf(stderr,"[qwen38] internal error: PROF frame overflow\n");
    fflush(stdout);
    serve_hits(m);
    q38_tm_report_bank(&timers,"request");
    q38_report_request_split(m,&r->clk,r->q.id);
    q38_mask_request(&r->clk,r->q.id);
    /* the slot's conversation as the turn left it, for its next turn on another slot (one as long
     * as a parked one at least: COLI_PARK_MIN) */
    q38_psd_flush(m);
    q38_mux_bind(m,r->q.slot);
    const char *mn=getenv("COLI_PARK_MIN");
    const int least=mn&&atoi(mn)>0?atoi(mn):Q38_PARK_MIN;
    if(m->kv_len>=least&&m->kvp.len==m->kv_len)q38_ps_save(m,m->kvp.fed,m->kv_len);
    q38_ps_save_answer(m);
}

/* The next token of an active request, as serve_one's loop picks and sends it: 1
 * with the token when the request goes on, 0 when it ended. */
static int q38_mux_pick(Model *m,Q38MuxReq *r,const int *eos_ids,int n_eos,int *tk_out){
    if(r->cancel||r->stop||r->gen>=r->q.max_tok){q38_mux_finish(m,r);return 0;}
    int tk;
    char lptail[1024];lptail[0]=0;
    if(r->picked>=0&&!r->lo){
        tk=r->picked;r->picked=-1;
    }else{
        dump_logits(r->lo,m->c.vocab);
        tk=serve_sample(r->lo,m->c.vocab,r->q.temp,r->q.top_p);
        if(r->q.logprobs>0)coli_logprob_tail(lptail,sizeof lptail,r->lo,m->c.vocab,tk,r->q.logprobs);
        free(r->lo);r->lo=NULL;
    }
    for(int e=0;e<n_eos;e++)if(tk==eos_ids[e]){r->limited=0;q38_mux_finish(m,r);return 0;}
    double token_at=now_s();
    if(!r->gen)r->first_token_at=token_at;
    r->last_token_at=token_at;
    unsigned char *token=NULL;int token_n=0;
    if(decode_id_alloc(tk,&token,&token_n)){fprintf(stderr,"[decode] out of memory\n");exit(1);}
    if(token_n>(INT_MAX-3)/3){free(token);fprintf(stderr,"[decode] token is too large\n");exit(1);}
    int chunk_cap=token_n*3+3;
    unsigned char *chunk=(unsigned char*)malloc((size_t)chunk_cap);int chunk_n=0;
    if(!chunk||utf8_drain(r->sbuf,&r->sbn,token,token_n,chunk,chunk_cap,&chunk_n)<0){
        free(chunk);free(token);fprintf(stderr,"[decode] invalid output capacity\n");exit(1);
    }
    if(r->q.logprobs>0)serve_data_lp(r->q.id,(char*)chunk,chunk_n,lptail);
    else if(chunk_n>0)serve_data(r->q.id,(char*)chunk,chunk_n);
    free(chunk);free(token);
    serve_hits_live(m);
    r->gen++;
    /* the next logits are not needed after the last requested token (serve_one) */
    if(r->gen>=r->q.max_tok){q38_mux_finish(m,r);return 0;}
    *tk_out=tk;return 1;
}

/* KV_SLOTS on the CUDA chain: can slot's conversation start now with its state on the card (its own place, a free
 * one, one more, or a not running conversation's)? It waits otherwise, and the running ones keep their places and
 * their speed: a step with one conversation short of a place would run every row on the CPU's path. 1 without the
 * chain's places. */
static unsigned long long g_q38_wclock;
static int q38_mux_room(Model *m,int slot){
#ifdef COLI_CUDA
    if(g_cuda_chain)return q38cc_mux_room(m,slot);
#endif
#ifdef COLI_VULKAN
    if(g_vk_chain)return q38c_mux_room(m,slot);
#endif
    (void)m;(void)slot;return 1;
}
/* a read request's prompt and first token, when it has a place */
static void q38_mux_admit(Model *m,Q38MuxReq *r){
    r->waiting=0;r->picked=-1;
    q38_mux_bind(m,r->q.slot);
    int ok=q38_serve_start(m,&r->q,&r->ids,&r->np,&r->lo,&r->clk,0);
    free(r->q.payload);r->q.payload=NULL;
    if(!ok)return;
    q38_vision_detach(m);   /* the image's rows are the prompt's: no decode row reads them */
    r->active=1;r->limited=1;
    if(g_q38_mux_busy)g_q38_mux_busy[r->q.slot]=1;
}
/* the waiting requests that find a place start, the oldest first (a later one does not pass it) */
static int g_q38_waits;
static void q38_mux_admit_waiting(Model *m,Q38MuxReq *rq,int n){
    for(;;){
        int k=-1;
        for(int i=0;i<n;i++)if(rq[i].waiting&&(k<0||rq[i].wseq<rq[k].wseq))k=i;
        if(k<0)return;
        if(!q38_mux_room(m,rq[k].q.slot)){
            if(!g_q38_waits++)fprintf(stderr,"[qwen38] KV_SLOTS=%d: a conversation waits for a place on the card (the others "
                                             "keep theirs and their speed; it starts when one of them ends)\n",n);
            return;
        }
        q38_mux_admit(m,&rq[k]);
    }
}

/* One command: a SUBMIT on a free slot starts its request, STOP and CANCEL mark the
 * request they name, IMAGE waits for its SUBMIT. -1 at the end of the input. */
static int q38_serve_take_image(FILE *out,ColiServeCommand *command);
static int q38_mux_read(Model *m,Q38MuxReq *rq,int n){
    ColiServeCommand command;
    ColiServeReadResult result=coli_serve_read_command(stdin,&q38_wire,&command);
    if(result==COLI_SERVE_READ_EOF||result==COLI_SERVE_READ_BAD_FRAME)return -1;
    if(result==COLI_SERVE_READ_NOMEM){coli_serve_write_error(stdout,command.id,"out of memory");return -1;}
    if(result==COLI_SERVE_READ_BAD_REQUEST){
        if(command.kind==COLI_SERVE_COMMAND_SUBMIT)
            coli_serve_write_error(stdout,command.id,"bad submit header");
        coli_serve_command_dispose(&command);return 0;
    }
    if(result!=COLI_SERVE_READ_OK)return 0;
    if(command.kind==COLI_SERVE_COMMAND_STOP||command.kind==COLI_SERVE_COMMAND_CANCEL){
        for(int i=0;i<n;i++)if(rq[i].active&&!strcmp(rq[i].q.id,command.id)){
            if(command.kind==COLI_SERVE_COMMAND_STOP)rq[i].stop=1; else rq[i].cancel=1;
        }
        for(int i=0;i<n;i++)if(rq[i].waiting&&!strcmp(rq[i].q.id,command.id)){
            if(command.kind==COLI_SERVE_COMMAND_CANCEL){   /* cancelled before it started: as a cancelled prompt ends */
                coli_serve_write_error(stdout,rq[i].q.id,"CANCELLED");
                free(rq[i].q.payload);rq[i].q.payload=NULL;rq[i].waiting=0;
            } else rq[i].stop=1;   /* stopped: it starts and its first pick ends it */
        }
        coli_serve_command_dispose(&command);return 0;
    }
    if(command.kind==COLI_SERVE_COMMAND_IMAGE)return q38_serve_take_image(stdout,&command);
    if(command.kind!=COLI_SERVE_COMMAND_SUBMIT){coli_serve_command_dispose(&command);return 0;}
    if(command.slot<0||command.slot>=n){
        coli_serve_write_error(stdout,command.id,"invalid cache slot");
        coli_serve_command_dispose(&command);return 0;
    }
    Q38MuxReq *r=&rq[command.slot];
    if(r->active||r->waiting){
        coli_serve_write_error(stdout,command.id,"SLOT_BUSY");
        coli_serve_command_dispose(&command);return 0;
    }
    memset(r,0,sizeof *r);
    snprintf(r->q.id,sizeof(r->q.id),"%s",command.id);
    r->q.slot=command.slot;
    r->q.max_tok=command.max_tokens;r->q.temp=command.temperature;r->q.top_p=command.top_p;
    r->q.payload=(char*)coli_serve_command_take_payload(&command);r->q.plen=(int)command.payload_bytes;
    r->q.logprobs=command.logprobs;r->q.pin=command.pin;
    coli_serve_command_dispose(&command);
    r->waiting=1;r->wseq=++g_q38_wclock;   /* it starts when its conversation has a place (q38_mux_admit_waiting) */
    return 1;
}

static void serve_mux(Model *m){
    int n=g_q38_mux_slots,V=m->c.vocab,input_eof=0;
    Q38MuxReq *rq=(Q38MuxReq*)calloc((size_t)n,sizeof *rq);
    unsigned char *busy=(unsigned char*)calloc((size_t)n,1);
    g_q38_mux_busy=busy;
    Q38Row *rows=(Q38Row*)malloc((size_t)n*sizeof *rows);
    int *tok=(int*)malloc((size_t)n*sizeof(int)),*who=(int*)malloc((size_t)n*sizeof(int));
    if(!rq||!busy||!rows||!tok||!who){fprintf(stderr,"[serve] out of memory\n");exit(1);}
    int eos_ids[4];int n_eos=serve_eos_ids(eos_ids,4,m->c.eos_id,V);
    unsigned long long steps=0,nrows=0;
    fprintf(stderr,"[qwen38] serving %d conversations at once (KV_SLOTS)\n",n);
#ifdef COLI_CUDA
    q38cc_mux_init(m);   /* each conversation's state on the card while there is room */
#endif
#ifdef COLI_VULKAN
    q38c_mux_init(m);    /* the same on the Vulkan chain, or the chain off */
#endif
    for(;;){
        q38_mux_admit_waiting(m,rq,n);
        int active=0;for(int i=0;i<n;i++)active+=rq[i].active;
        /* idle: wait for a command; decoding: take one only when one is there */
        if(!input_eof&&(!active||coli_stdin_readable())&&q38_mux_read(m,rq,n)<0)input_eof=1;
        q38_mux_admit_waiting(m,rq,n);
        active=0;for(int i=0;i<n;i++)active+=rq[i].active;
        if(!active){if(input_eof)break;continue;}
        int S=0,ended=0;
        for(int i=0;i<n;i++)if(rq[i].active){
            int tk;
            if(!q38_mux_pick(m,&rq[i],eos_ids,n_eos,&tk)){ended=1;continue;}
            rows[S]=(Q38Row){&g_q38_mux_seq[i],rq[i].np+rq[i].gen-1};tok[S]=tk;who[S]=i;S++;
        }
        if(S){
            /* every conversation parked: the rows read theirs from g_q38_mux_seq */
            q38_mux_bind(m,-1);
            float *lo=NULL;
            int gdone=0;
#ifdef COLI_CUDA
            if(g_cuda_chain){   /* on the card, each row on its conversation's place; else the CPU's path */
                int all_greedy=!g_capture_last_logit&&!(getenv("DUMP")&&*getenv("DUMP"))&&S<=16;
                for(int s=0;s<S&&all_greedy;s++)if(rq[who[s]].q.temp>0.f||rq[who[s]].q.logprobs>0)all_greedy=0;
                if(all_greedy){
                    int gpick[16];
                    m->greedy_out=gpick;m->greedy_done=0;
                    int gok=q38cc_mux_step(m,rows,tok,S,NULL)&&m->greedy_done;
                    m->greedy_out=NULL;m->greedy_done=0;
                    if(gok){
                        for(int s=0;s<S;s++){rq[who[s]].picked=gpick[s];rq[who[s]].lo=NULL;}
                        gdone=1;
                    }
                }
                if(!gdone){
                    lo=falloc((int64_t)S*V);
                    if(!q38cc_mux_step(m,rows,tok,S,lo)){free(lo);lo=NULL;q38cc_mux_host(m,rows,S,0);}
                }
            }
#endif
#ifdef COLI_VULKAN
            if(!gdone&&!lo&&g_vk_chain){
                lo=falloc((int64_t)S*V);
                if(!q38c_mux_step(m,rows,tok,S,lo)){free(lo);lo=NULL;q38c_mux_host(m,rows,S,0);}
            }
#endif
            if(!gdone&&!lo){
                lo=q38_forward_rows(m,rows,tok,S);
#ifdef COLI_CUDA
                q38cc_mux_host(m,rows,S,1);   /* the host's state the newer one for these conversations */
#endif
#ifdef COLI_VULKAN
                q38c_mux_host(m,rows,S,1);
#endif
            }
            steps++;nrows+=(unsigned long long)S;
            if(!gdone){
                for(int s=0;s<S;s++){
                    Q38MuxReq *r=&rq[who[s]];
                    r->lo=falloc(V);memcpy(r->lo,lo+(int64_t)s*V,(size_t)V*sizeof(float));
                }
                free(lo);
            }
        }
        if(ended){
#ifdef COLI_VULKAN
            q38_vk_report();
            vkt_report("turn", m->hits, m->miss);
#endif
            serve_emap(m);
        }
    }
    fprintf(stderr,"[qwen38] KV_SLOTS=%d: %llu decode steps, %llu rows (%.2f a step)\n",n,steps,nrows,
            steps?(double)nrows/(double)steps:0.0);
#ifdef COLI_CUDA
    q38cc_mux_report(m);
#endif
#ifdef COLI_VULKAN
    q38c_mux_report(m);
#endif
    if(g_q38_waits)fprintf(stderr,"[qwen38] KV_SLOTS=%d: requests waited for a place on the card %d time%s\n",n,g_q38_waits,g_q38_waits==1?"":"s");
    g_q38_mux_busy=NULL;
    free(rq);free(busy);free(rows);free(tok);free(who);
}

static void serve_loop(Model *m){
    g_serve_model=m;
    coli_serve_binary_mode();
    setvbuf(stdin,NULL,_IONBF,0);
    int max_ctx=qwen38_max_ctx();
    if(max_ctx>m->c.max_positions)max_ctx=m->c.max_positions;
    if(!q38_serve_ensure_kv(m,max_ctx)){
        fprintf(stderr,"[serve] unable to allocate QSA state\n");return;
    }
    if(g_q38_mux_slots>1&&!q38_mux_alloc(m)){
        fprintf(stderr,"[serve] unable to allocate the state of %d conversations (KV_SLOTS)\n",g_q38_mux_slots);return;
    }
    /* the recurrent state's first zeros here: a first prompt's reset otherwise touched 118 MB of
     * Qwen3.8-Flash-Next's DeltaNet state for the first time, 25 ms of page faults against 10 */
    reset_recurrent(m);
#ifdef COLI_CUDA
    q38cc_prewarm(m);   /* the CUDA chain's buffers for a chunk, before the first request */
#endif
    fputs("\x01\x01READY\x01\x01\n",stdout);
    /* between READY and STAT: the gateway reads it in the handshake, so it knows
     * the served modalities before the first request (docs/serve_protocol.md); ctx is
     * the context this engine holds, which the gateway compacts to when it is lower */
    printf("CAPS vision=%d ctx=%d\n",m->vis_ready?1:0,max_ctx);
    printf("STAT 0 0.00 0.0 %.2f\n",rss_gb());
    fflush(stdout);
    serve_emap(m);                       /* after READY and STAT: the boot reader discards what precedes them */
    if(g_q38_mux_slots>1){serve_mux(m);q38_mux_free(m);q38_psd_join();coli_ps_report(&g_q38_ps);return;}
    for(;;){
        ServeReq q={0}; int r;
#ifdef COLI_VULKAN
vkc_restart_if_lost("qwen38");   /* a device lost for real: a fresh engine (the gateway) */
#endif
        do r=serve_read_req(stdin,stdout,&q,NULL); while(r!=2&&r>=0);
        if(r<0){q38_prefix_cache_release(m);q38_psd_join();coli_ps_report(&g_q38_ps);return;}
        if(r==2){
            int status=serve_one(m,&q);free(q.payload);
#ifdef COLI_CUDA
            q38cc_report(m);
#endif
#ifdef COLI_VULKAN
            q38_vk_report();   /* stderr: the wire protocol on stdout is untouched */
            q38c_report(m);
            vkt_report("turn", m->hits, m->miss);
#endif
            if(status<0){q38_prefix_cache_release(m);q38_psd_join();coli_ps_report(&g_q38_ps);return;}
            serve_emap(m);
        }
    }
}

static int q38_reference_mode(const char *path,int serve_mode){
    if(serve_mode||!path)return 0;
    size_t length=strlen(path);
    return length>=5&&!strcmp(path+length-5,".json");
}

static void q38_expert_report(Model *m, int cap);   /* below, beside the expert layout accounting */
#ifdef COLI_VULKAN
static void q38_vk_tier_start(Model *m, int cap);   /* below: the Vulkan routed-expert tier */
#endif

#ifdef COLI_VULKAN
/* After the device and the chain are decided, before the expert tier sizes its budget:
 * the trunk goes up now, so the tier sees it placed. */
static void q38_dho_start(Model *m) {
    if(!g_vk_ready)return;
    g_q38_dho_model=m;
    size_t bytes=0; int n=0,layers=m->c.layers,head=1,dev=(g_vk_chain||g_vk_dense)&&!qt_ready();
    q38c_dho_bound(&layers,&head,&dev);   /* a partial chain: its N layers' matrices only (qwen38_chain.h) */
    q38_dho_each(m,q38_dho_count,&bytes,&n,layers,head);
    if(!coli_vk_dense_host_decide("qwen38",dev,bytes))return;
    g_vk_dense=1;   /* the steps the chain declines run their matrices on the device too: the CPU has none */
    bytes=0; n=0;
    /* the full chain fitted: layer by layer, each dropped once all of it is on the device */
    if(!q38c_dho_place(m,&bytes,&n))q38_dho_each(m,q38_dho_drop,&bytes,&n,layers,head);
    q38c_dho_layers();
    coli_vk_dense_host_placed("qwen38",m->draft_vocab
        ? "the embedding (its rows are gathered on the CPU), the lm_head's int8 rows (the MTP draft list is scored from them), the vision tower, norms"
        : "the embedding (its rows are gathered on the CPU), the vision tower, norms");
}
#endif

#ifndef QWEN38_TEST_SERVE
int main(int argc, char **argv) {
    /* DUMP: a fresh file each run (the engine tests call main() again in one process) */
    if (g_dump) fclose(g_dump);
    g_dump = NULL; g_dump_init = 0;
    coli_env_check(CE_QWEN38, "qwen38");
    coli_env_dump(CE_QWEN38, "qwen38");
    /* Physical-core team sizing, as colibri/inkling/kimi_k3/olmoe/deepseek-v41
     * do. Without it this engine takes one thread per logical CPU, which on an
     * SMT host doubles the team for no arithmetic and pays a barrier per tiny
     * per-expert region (#718 measured +2.3x from the sizing alone on a
     * 16C/32T part). OMP_NUM_THREADS wins, COLI_NO_OMP_TUNE=1 disables. Before it,
     * the hot team (omp_tune.h), which re-runs the engine once with libgomp's settings. */
    coli_omp_hot_team(argv, "qwen38", coli_omp_env_on("COLI_CUDA") || coli_omp_env_on("COLI_METAL"));
    coli_omp_tune_threads("qwen38");
    sp_init();   /* the spinning team's size is this thread's choice, whichever thread dispatches first */
    /* The sampler draws from libc's rand() (glibc seeds it with 1: the same sequence every run);
     * SEED seeds it as on qwen36, mimo, inkling and deepseek_v41 (coli_env.h). */
    { const char *seed = getenv("SEED");
      srand(seed && *seed ? (unsigned)strtoul(seed, NULL, 10) : (unsigned)(time(NULL) ^ (unsigned)getpid())); }
    const char *snap = getenv("SNAP");
    if (!snap || !*snap) snap = getenv("COLI_MODEL");   /* the launcher's name for it, as colibri.c takes it */
    if (!snap || !*snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    {   /* a model directory made by tools/gguf_import.py: gguf.json names llama.cpp's
         * qwen4exp GGUF, read in place (qwen38_core.h, "GGUF mode") */
        char gj[4096]; snprintf(gj, sizeof gj, "%s/gguf.json", snap);
        FILE *f = fopen(gj, "rb");
        if (f) {
            char buf[8192], gp[4096]; size_t n = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[n] = 0;
            char *arena = NULL; jval *r = json_parse(buf, &arena);
            const char *g = r ? jstr(r, "gguf") : NULL;
            if (!g || !*g) { fprintf(stderr, "%s: no \"gguf\" path\n", gj); return 1; }
            gguf_path_join(gp, sizeof gp, snap, g);
            const char *mt = jstr(r, "mtp");   /* the MTP head's own GGUF (unsloth's mtp-*.gguf), optional */
            char mp[4096] = "";
            if (mt && *mt) gguf_path_join(mp, sizeof mp, snap, mt);
            const char *mm = jstr(r, "mmproj");   /* the vision tower's own GGUF (unsloth's mmproj-*.gguf), optional */
            if (mm && *mm) gguf_path_join(g_q38_mmproj_path, sizeof g_q38_mmproj_path, snap, mm);
            free(arena);
            if (gguf_open(&g_q38gg, gp)) { fprintf(stderr, "GGUF: %s\n", g_q38gg.err); return 1; }
            if (mp[0]) {
                if (gguf_open(&g_q38gg_mtp, mp)) { fprintf(stderr, "GGUF (MTP head): %s\n", g_q38gg_mtp.err); return 1; }
                const char *ma = gguf_get_str(&g_q38gg_mtp, "general.architecture");
                const gguf_kv *nx = gguf_get(&g_q38gg_mtp, "qwen4exp.nextn_predict_layers");
                if (!ma || strcmp(ma, "qwen4exp") || !nx) {
                    fprintf(stderr, "GGUF %s: not a qwen4exp MTP head (architecture %s, nextn_predict_layers %s)\n",
                            mp, ma ? ma : "(none)", nx ? "present" : "missing"); return 1;
                }
                fprintf(stderr, "[gguf] MTP head %s: %d tensors\n", mp, g_q38gg_mtp.n_tensors);
            }
            const char *arch = gguf_get_str(&g_q38gg, "general.architecture");
            if (!arch || strcmp(arch, "qwen4exp")) { fprintf(stderr, "GGUF %s: architecture %s, not qwen4exp\n", gp, arch ? arch : "(none)"); return 1; }
            g_q38_gguf = 1; g_q38_a_direct = 1; g_q38_dn_tiled = 1;
            fprintf(stderr, "[gguf] %s: %d file(s), %d tensors, read in place (native ggml types, no conversion)\n",
                    gp, g_q38gg.n_files, g_q38gg.n_tensors);
            /* The CUDA chain runs a GGUF whose experts' types its frame computes (their blocks on
             * the card and in a host pool; Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000: prompt
             * 209-213 tok/s and decode 49.6-50.8 against the Vulkan chain's 194-197 and 44-51). Any
             * other GGUF runs on Vulkan in a build with both backends when CUDA was asked for and
             * COLI_VULKAN was not set; COLI_VULKAN=0 keeps CUDA. */
            int cuda_blocks = 1;
#ifdef COLI_CUDA
            for (int i = 0; i < g_q38gg.n_tensors && cuda_blocks; i++) {
                if (!strstr(g_q38gg.t[i].name, "_exps.weight")) continue;
                const int t = g_q38gg.t[i].type;
                cuda_blocks = cc_moe_block_type(t) && coli_cuda_block_elems(100 + t) > 0;
            }
#else
            cuda_blocks = 0;
#endif
            {   const char *cu = getenv("COLI_CUDA"), *vk = getenv("COLI_VULKAN");
                if (cu && *cu == '1' && !(vk && *vk) && !cuda_blocks) {
#if defined(COLI_CUDA) && defined(COLI_VULKAN)
                    setenv("COLI_VULKAN", "1", 1); setenv("COLI_CUDA", "0", 1);
                    fprintf(stderr, "[gguf] the CUDA chain's frame does not take every expert type of this GGUF: it runs on "
                                    "Vulkan, the same card (COLI_VULKAN=0 keeps CUDA, those experts then on the CPU)\n");
#endif
                }
            }
        }
    }
    {   /* the vision tower's own GGUF: gguf.json's "mmproj", Q38_MMPROJ over it (0: none); for a
         * safetensors directory Q38_MMPROJ stands in for the checkpoint's own tower */
        const char *e = getenv("Q38_MMPROJ");
        const char *mp = e ? (strcmp(e, "0") ? e : NULL) : (g_q38_mmproj_path[0] ? g_q38_mmproj_path : NULL);
        if (mp && *mp) {
            if (gguf_open(&g_q38mm, mp)) fprintf(stderr, "[qwen38] mmproj %s: %s; text only\n", mp, g_q38mm.err);
            else {
                g_q38mm_open = 1;
                fprintf(stderr, "[gguf] mmproj %s: %d tensors\n", mp, g_q38mm.n_tensors);
            }
        }
    }
    if (getenv("OPENAI")) g_openai = 1;                       /* OpenAI-compatible output */
    const char *mv = getenv("MODEL");
    if (mv && *mv) snprintf(g_model, sizeof g_model, "%s", mv);
    int cap   = argc > 1 ? coli_arg_int(argv[1], "cache/layer") : 1;
    int bits  = argc > 2 ? coli_arg_int(argv[2], "expert bits") : 8;
    /* cap < 1 leaves every layer cache empty, so expert_get finds no slot to
     * evict and waits for a publish that can never come. The old lru=0 fallback
     * turned that into a heap OOB instead; neither is a failure mode to ship. */
    if (cap < 1) { fprintf(stderr, "cache/layer must be >= 1 (got %d)\n", cap); return 1; }
    if (bits < 2 || bits > 8) { fprintf(stderr, "reserved bits argument must be 2..8 (got %d)\n", bits); return 1; }
    const char *refpath = argc > 3 ? argv[3] : "ref.json";
    int serve_mode=getenv("SERVE")&&getenv("SERVE")[0]=='1';

    fprintf(stderr, "== Qwen3.8-Flash-Next native text engine | cache=%d/layer | CPU ==\n", cap);

    int is_ref=q38_reference_mode(refpath,serve_mode);

    int *prompt=NULL, *full=NULL, *out=NULL;
    int np=0, nfull=0, n_new=0;
    char *buf=NULL, *arena=NULL; jval *ref_root=NULL,*ref_logits=NULL;
    /* serve mode gets its prompts over the wire: skip the argv prompt file
     * entirely, or the default "ref.json" kills the engine before serve_loop
     * is ever reached — which is exactly how `coli` launches it (SERVE=1, no
     * prompt argument). */
    /* Load before model_init so malformed/missing tokenizer state cannot spend
     * minutes materializing a model that serve/text mode must then refuse. A
     * numeric reference run deliberately remains tokenizer-optional. */
    int tokenizer_status=-1;
    {
        const char *tokpath = getenv("TOK");
        if (tokpath && *tokpath) tokenizer_status=load_tokenizer(tokpath);
        else if (argc > 4 && argv[4] && *argv[4])
            tokenizer_status=load_tokenizer(argv[4]);
        else {
            tokenizer_status=load_tokenizer_from_dir(snap);
        }
    }
    if(tokenizer_status&&(serve_mode||!is_ref)){
        fprintf(stderr,serve_mode?
                "[serve] a complete tokenizer.json is required (put it in SNAP or set TOK)\n":
                "[enc] a complete tokenizer.json is required (put it in SNAP or set TOK)\n");
        free_tokenizer();return 1;
    }

    if (serve_mode) {
        /* no argv prompt to load */
    } else if (is_ref) {
        FILE *f = fopen(refpath, "rb"); if (!f) { perror(refpath); return 1; }
        if (fseek(f,0,SEEK_END)) { perror(refpath); fclose(f); return 1; }
        long n=ftell(f);
        if (n<0 || n>(256L<<20) || fseek(f,0,SEEK_SET)) {
            fprintf(stderr, "%s: invalid or oversized reference file\n", refpath);
            fclose(f); return 1;
        }
        buf=malloc((size_t)n+1);
        if (!buf || fread(buf,1,(size_t)n,f)!=(size_t)n) {
            fprintf(stderr, "cannot read %s\n", refpath); free(buf); fclose(f); return 1;
        }
        buf[n]=0; fclose(f);
        ref_root = json_parse(buf, &arena);
        if (!ref_root || ref_root->t != J_OBJ) {
            fprintf(stderr, "%s: expected a JSON object\n", refpath); json_free(ref_root); free(buf); free(arena); return 1;
        }
        prompt = read_int_array(ref_root,"prompt_ids",&np);
        full   = read_int_array(ref_root,"full_ids",&nfull);
        if (nfull<=np) {
            fprintf(stderr, "%s: full_ids must extend prompt_ids\n", refpath); return 1;
        }
        for (int i=0;i<np;i++) if (prompt[i]!=full[i]) {
            fprintf(stderr, "%s: full_ids does not begin with prompt_ids at token %d\n",
                    refpath,i); return 1;
        }
        n_new  = nfull - np;
    } else {
        /* text-prompt mode: read file as raw text, encode in C */
        FILE *f = fopen(refpath, "rb"); if (!f) { perror(refpath); return 1; }
        if (fseek(f,0,SEEK_END)) { perror(refpath); fclose(f); return 1; }
        long n=ftell(f);
        if (n<0 || n>(256L<<20) || fseek(f,0,SEEK_SET)) {
            fprintf(stderr, "%s: invalid or oversized prompt file\n", refpath);
            fclose(f); return 1;
        }
        char *txt=malloc((size_t)n+1);
        if (!txt || fread(txt,1,(size_t)n,f)!=(size_t)n) {
            fprintf(stderr, "cannot read %s\n", refpath); free(txt); fclose(f); return 1;
        }
        txt[n]=0; fclose(f);
        if (!g_tok) { fprintf(stderr, "[enc] no tokenizer loaded; cannot encode text. Put tokenizer.json in SNAP or set TOK.\n"); free(txt); return 1; }
        encode_text_n(txt,(size_t)n,&prompt,&np);
        free(txt);
        n_new = 64;
        const char *nnew_env=getenv("N_NEW");
        if (nnew_env && *nnew_env) {
            char *end=NULL; errno=0; long value=strtol(nnew_env,&end,10);
            if (errno || end==nnew_env || *end || value<1 || value>INT_MAX) {
                fprintf(stderr, "N_NEW must be an integer in [1,%d]\n",INT_MAX); return 1;
            }
            n_new=(int)value;
        }
        fprintf(stderr, "[enc] prompt tokens: %d | generating %d new tokens\n", np, n_new);
        if (getenv("ENC_DEBUG") && np <= 300) { fprintf(stderr, "[enc] prompt ids: "); for (int i=0;i<np;i++) fprintf(stderr, "%d ", prompt[i]); fprintf(stderr, "\n"); }
    }

    Model m; model_init(&m, snap, cap, bits);
    q38_expert_int4_attach(&m, snap);   /* <snap>/experts-int4g64/ when present (Q38_EXPERT_INT4) */
    if (serve_mode) {   /* KV_SLOTS: how many conversations the serve decodes at once */
        const char *ks=getenv("KV_SLOTS");
        if (ks && *ks) {
            char *end=NULL; long v=strtol(ks,&end,10);
            if (end==ks || *end || v<1 || v>16) { fprintf(stderr, "KV_SLOTS must be between 1 and 16\n"); return 2; }
            g_q38_mux_slots=(int)v;
        }
    }
    if (g_q38_mux_slots>1)
        fprintf(stderr, "[qwen38] KV_SLOTS=%d: the MTP head stays unloaded and nothing drafts "
                        "(speculation follows one conversation)\n", g_q38_mux_slots);
    else q38_mtp_attach(&m, cap);       /* Q38_MTP=1: the checkpoint's MTP head drafts (qwen38_core.h) */
#ifdef COLI_CUDA
    {   /* Q38_KV_HOSTBANK=0: keep the attention layers' K/V rows on the card only (q38_kv_bank_pos_bytes) */
        const char *hb = getenv("Q38_KV_HOSTBANK");
        g_q38_kv_defer = 0;   /* tests start the engine again in one process */
        if (hb && *hb == '0') {
            if (serve_mode && g_q38_mux_slots == 1 && q38cc_env_on()) {
                g_q38_kv_defer = 1;
                fprintf(stderr, "[qwen38] Q38_KV_HOSTBANK=0: the attention layers' K/V rows on the card only, no host bank "
                                "(%.0f KiB a position less in RAM; the prefix store reads them off the card)\n",
                                q38_kv_bank_pos_bytes(&m) / 1024.0);
            } else
                fprintf(stderr, "[qwen38] Q38_KV_HOSTBANK=0 needs serve, KV_SLOTS=1 and COLI_CUDA_CHAIN=1: the host bank stays\n");
        }
    }
#endif
    q38_act_init(&m);                   /* Q38_ACT_STATS: the experts' input statistics, for a calibrated quantizer */
    q38_cov_init(&m);                   /* Q38_ACT_COV: their input second moments, for the error-compensating one */
    q38_dump_init(&m);                  /* Q38_ACT_DUMP: their inputs and routes, row by row */
    if (g_q38_gguf) {   /* a tensor the files have and nothing loaded: a weight the engine would ignore */
        int unused = 0, head = 0; char hp[32]; snprintf(hp, sizeof hp, "blk.%d.", m.c.layers);
        const gguf_ctx *files[2] = { &g_q38gg, &g_q38gg_mtp };
        for (int f = 0; f < 2; f++)
            for (int i = 0; i < files[f]->n_tensors; i++) {
                const gguf_tensor *t = &files[f]->t[i];
                if (t->used || strstr(t->name, "_exps.weight")) continue;   /* the experts load on demand */
                if (f == 1 && (!strcmp(t->name, "token_embd.weight") || !strcmp(t->name, "output.weight"))) continue;   /* the model's own are used */
                if (g_q38_gg_mtp_layer < 0 && !strncmp(t->name, hp, strlen(hp))) { head++; continue; }   /* the head, not attached */
                fprintf(stderr, "[gguf] not used by the engine: %s\n", t->name); unused++;
            }
        if (head) fprintf(stderr, "[gguf] the MTP head's %d tensors (%s*) stay unread: it is not attached\n", head, hp);
        if (unused && getenv("GGUF_STRICT") && getenv("GGUF_STRICT")[0] == '1') return 3;
    }
    /* Q38_EXPERT_MASK: route among a per-layer allow-list only (qwen38_core.h), before the
     * tier starts so its warm start plans the allowed experts and nothing else */
    if (!q38_mask_load(&m.c) || !q38_route_tau_load(&m.c) || !q38_route_bias_load(&m.c)) { q38_model_free(&m); free_tokenizer(); return 1; }
    q38_tier_start(&m, cap);   /* COLI_CUDA=1: hot experts stream to VRAM (qwen36_tier.c) */
    if (g_q38_mux_slots>1 && m.dn_dev) {
        m.dn_dev=0;
        fprintf(stderr, "[qwen38] KV_SLOTS=%d: DeltaNet on the CPU (Q38_DN_GPU keeps one conversation's state on the card)\n",
                g_q38_mux_slots);
    }
    q38_trunk_cpu_int8(&m);    /* the trunk's int8 rows on the CPU, BF16 released (Q38_TRUNK_CPU_INT8=0 keeps BF16) */
    q38_draft_head_build(&m);  /* Q38_DRAFT_HEAD=int4: the MTP drafts' lm_head in int4 */
#ifdef COLI_CUDA
    /* COLI_CUDA_CHAIN=1: every layer on the device as one chain (qwen38_cuda_chain.h), set up
     * now that the tier placed the trunk and the CPU holds its int8 rows (the chain's own
     * copies of the rest come from the same bytes) */
    if (q38cc_env_on() && q38cc_setup(&m, g_q38_mux_slots)) { g_cuda_chain=1; atexit(cc_shutdown); sp_quiet(); }   /* the chain's threads spin: the team sleeps between its CPU jobs */
    if (g_q38_kv_defer && !g_cuda_chain) {   /* the chain did not come up: the host runs attention, from its bank */
        fprintf(stderr, "[qwen38] Q38_KV_HOSTBANK=0: no CUDA chain, so the host bank stays\n");
        g_q38_kv_defer = 0;
    }
    if (g_cuda_chain && !q38_trunk_host_keep()) q38_trunk_card_only(&m, 1);
    q38_df_attach(&m);   /* COLI_DFLASH=<dir>: DFlash2's drafter, in the MTP head's place */
    /* The MTP head stays on the CPU beside the CUDA chain, and its drafts cost more than they
     * save there (an RTX PRO 4000, Qwen3.8-Flash-Next IQ2_XS with the host pool: plain decode
     * 46-48 tok/s, the head's drafts 42.5-44.7, the prompt 180 against 150 tok/s as the head
     * reads every prompt row): unset, Q38_MTP leaves it off as beside the Vulkan chain. */
    if (g_q38_df.on) m.mtp = 0;
    else if (g_cuda_chain && m.mtp && q38cc_head_on_card(&m)) {
        q38_mtp_card_defaults(&m);
    }
    else if (g_cuda_chain && m.mtp && !(getenv("Q38_MTP") && *getenv("Q38_MTP"))) {
        m.mtp = 0;
        fprintf(stderr, "[qwen38] speculative decoding with the MTP head: off (its routed experts did not reach the card; "
                        "Q38_MTP=1 drafts anyway)\n");
    }
#endif
    if(m.mtp&&getenv("Q38_MTP_DUMP")&&*getenv("Q38_MTP_DUMP")){
        g_q38_mtp_dump=fopen(getenv("Q38_MTP_DUMP"),"wb");
        if(!g_q38_mtp_dump){perror(getenv("Q38_MTP_DUMP"));return 1;}
    }
    q38_vocab_decide(&m, snap);   /* the draft list or the whole vocabulary, before COLI_VK_DENSE_HOST releases the lm_head rows */
    q38_mask_tier_report(&m.c);         /* Q38_EXPERT_MASK: did every allowed expert fit */
    q38_expert_report(&m, cap);         /* expert format, bytes per expert, what the cache costs */
#ifdef COLI_VULKAN
    /* After the trunk is int8: those rows upload at their first matmul. No
     * device (or COLI_VULKAN unset) leaves g_vk_ready 0, the CPU path. */
    g_vk_ready=coli_vk_init_env_tier("qwen38",vkt_wanted()&&m.c.experts>0&&!qt_ready());
    g_vk_dense=coli_vk_dense();   /* COLI_VK_DENSE; unset, off on a device sharing the CPU's RAM with the tier on */
    /* COLI_VK_CHAIN: every layer's dense chain on the device (qwen38_chain.h); the CUDA
     * tier keeps its priority */
    /* measured on a Radeon 780M: prefill faster, decode slower in either mode, so opt-in on an
     * integrated GPU, and on by default from many compute units (docs/vulkan.md, "The dense chain") */
    if(g_vk_ready&&!qt_ready())
        g_vk_chain=coli_vk_chain_decide("qwen38",vkt_wanted()&&m.c.experts>0,
                                        coli_vk_device_igpu_many_cu()?COLI_VK_CHAIN_ON:COLI_VK_CHAIN_OFF);
    /* KV_SLOTS > 1: the chain takes places (each conversation's state on the device) or turns off at serve_mux's
     * start (q38c_mux_init), as it did here before */
    q38c_start(&m);      /* the layers that fit the device, before anything of the chain goes up (a partial chain placed now; qwen38_chain.h) */
    if(g_vk_chain&&!vkc_init())g_vk_chain=0;
    q38_dho_start(&m);   /* COLI_VK_DENSE_HOST: the trunk on the device only, before the tier sizes its budget */
#endif
    if(is_ref)ref_logits=read_reference_logits(ref_root,m.c.vocab);
    /* the last row exact for the oracle and for DUMP (an MTP run's last logits are the plain run's) */
    g_capture_last_logit=ref_logits!=NULL||(getenv("DUMP")&&*getenv("DUMP"));
    if(is_ref){g_q38_mtp_oracle=full;g_q38_mtp_oracle_n=nfull;}   /* Q38_MTP_FORCE=accept|mixed */
    int64_t hist = q38_telemetry_init(snap, &m);
    if (g_q38_gguf_tier || g_q38_i4_tier || g_q38_mx4_tier) q38_tier_warm(&m, hist > 0);   /* the CUDA tier's warm start, the history's most used experts first */
#ifdef COLI_CUDA
    if (g_cuda_chain) q38cc_dm_recheck(&m);   /* every expert on the card: the frame takes them, whatever the RAM cache's size */
    if (g_cuda_chain) q38cc_pool_init(&m);    /* the experts the card leaves, in RAM it reads over the bus */
#endif
    q38_vocab_init(snap, &m);
#ifdef COLI_VULKAN
    q38_vk_tier_start(&m, cap);   /* COLI_VULKAN=1: hot routed experts on the device (vk_tier.c) */
    if(g_vk_ready&&!vkt_ready()&&!g_vk_dense)g_vk_dense=coli_vk_dense_decide("qwen38",0,1);   /* no tier after all */
    if(g_vk_chain)atexit(vkc_shutdown_all);   /* registered after the tier's: runs before the device goes */
#endif
    {   /* the trunk's int8 rows interleaved for the CPU, when no device reads them as rows */
        int dev=qt_ready();
#ifdef COLI_VULKAN
        dev=dev||g_vk_ready;
#endif
        if(!dev)q38_trunk_q8_interleave(&m);
    }
    fprintf(stderr, "resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());

    /* coli serve mode: speak the gateway wire protocol instead of argv
     * generation. AFTER the tier init: serve sessions ride the VRAM experts
     * exactly like argv runs, and serve_loop never returns. */
    if (getenv("SERVE") && getenv("SERVE")[0] == '1') {
        if (!g_tok) { fprintf(stderr, "[serve] tokenizer.json required (put in SNAP or set TOK)\n");
            q38_model_free(&m); rt_destroy(); return 1; }
        coli_rt_term_arm();   /* SIGTERM must reach the save below (#1629) */
        serve_loop(&m);
        q38_mask_report();
        rt_save(g_q38_usage, 0);
        q38_vocab_save(&m);
        q38_prefix_cache_release(&m);
        q38_model_free(&m); free_tokenizer(); rt_destroy();
        return 0;
    }

    if (is_ref && getenv("PPL") && atoi(getenv("PPL")) == 1) {
        double nll; double t = now_s();
        int scored = tf_nll(&m, full, nfull, np, &nll);
        double dt = now_s() - t;
        double tot = m.hits + m.miss;
        printf("TF-NLL: %.4f nats/token over %d tokens | ppl = %.2f\n", nll, scored, exp(nll));
        qt_stats();   /* VRAM tier hits/misses/swaps, if on */
        q38_mask_report();
        printf("Expert cache hit rate: %.1f%% (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss);
        printf("Speed: %.2f tok/s (%.1fs for %d tokens) | PEAK RSS: %.2f GB\n", scored/dt, dt, scored, rss_gb());
#ifdef COLI_CUDA
        q38cc_report(&m);
#endif
#ifdef COLI_VULKAN
        q38_vk_report();
        q38c_report(&m);
        vkt_report("run", m.hits, m.miss);
#endif
        rt_save(g_q38_usage,0);
        q38_vocab_save(&m);
        q38_model_free(&m); free(prompt); free(full); json_free(ref_root);
        free(buf); free(arena); free_tokenizer(); rt_destroy(); return 0;
    }

    q38_validate_ids(&m.c,prompt,np,"prompt_ids");
    if(is_ref) q38_validate_ids(&m.c,full,nfull,"full_ids");
    jval *ref_image=is_ref?json_get(ref_root,"image"):NULL;
    if(ref_image){   /* {"grid_h", "grid_w", "patches": [...]}: the oracle's one picture (tools/make_qwen4_vl_tiny.py) */
        jval *gh=json_get(ref_image,"grid_h"),*gw=json_get(ref_image,"grid_w"),*pv=json_get(ref_image,"patches");
        if(ref_image->t!=J_OBJ||!gh||!gw||!pv||gh->t!=J_NUM||gw->t!=J_NUM||pv->t!=J_ARR||
           gh->num<1||gw->num<1||gh->num>4096||gw->num>4096){
            fprintf(stderr,"%s: image needs grid_h, grid_w and patches\n",refpath);return 1;
        }
        const Cfg *vc=&m.c;
        long long want=(long long)gh->num*(long long)gw->num*vc->vis_in_ch*vc->vis_temporal*vc->vis_patch*vc->vis_patch;
        float *px=m.vis_ready&&pv->len==want?(float*)malloc((size_t)pv->len*sizeof(float)):NULL;
        for(int i=0;px&&i<pv->len;i++)px[i]=pv->kids[i]->t==J_NUM?(float)pv->kids[i]->num:0.f;
        if(!px||q38_vision_attach(&m,px,(int)gh->num,(int)gw->num,prompt,np)<0){
            fprintf(stderr,"%s: the image does not fit this model (%d values, %lld expected, tower %s)\n",
                    refpath,pv->len,want,m.vis_ready?"loaded":"absent");
            free(px);return 1;
        }
        free(px);
        fprintf(stderr,"[qwen38] oracle image: %dx%d patches, %d tokens, rope delta %d\n",
                (int)gh->num,(int)gw->num,m.vis_rows_n,m.rope_delta);
    }
    int total_tokens=q38_context_total(&m.c,np,n_new,"generation");
    out = malloc((size_t)total_tokens * sizeof(int));
    if(!out){fprintf(stderr,"OOM allocating generation token buffer\n");
        q38_model_free(&m); free(prompt); free(full); json_free(ref_root);
        free(buf); free(arena); free_tokenizer(); rt_destroy(); return 1;}
    /* timing + OpenAI id setup (before generation) */
    g_ttft = -1; g_gen_t0 = now_s();
    if (g_openai){
        g_oa_created = (long)time(NULL);
        snprintf(g_oa_id,sizeof g_oa_id,"chatcmpl-%ld%04d",g_oa_created,
                 q38_completion_nonce(now_s()));
    }
    /* streaming text: emit tokens as they are produced (text mode + tokenizer only) */
    if (!is_ref && g_tok && !getenv("NOSTREAM")) {
        g_stream = 1; g_sbn = 0;
        if (g_openai){
            char *model=json_escape_alloc((const unsigned char*)g_model,strlen(g_model));
            char *jb=model?q38_format_alloc(
              "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
              "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}",
              g_oa_id,g_oa_created,model):NULL;
            free(model);if(!jb){fprintf(stderr,"[openai] out of memory formatting response\n");exit(1);}
            sse_chunk(jb);free(jb);
        } else {
            fprintf(stderr, "Generated (%d new tokens):\nText : ", n_new); fflush(stderr);
        }
    }
    double t = now_s();
    generate(&m, prompt, np, n_new, out);
    double dt = now_s() - t;
    q38_vision_detach(&m);

    /* DUMP=<path>: the rows went out as they were sampled (dump_logits); say how many */
    if (g_dump) { fclose(g_dump); g_dump = NULL;
                  fprintf(stderr, "[dump] wrote %ld rows of %d logits -> %s\n", g_dump_rows, m.c.vocab, getenv("DUMP")); }
    else if (getenv("DUMP") && *getenv("DUMP") && g_dump_init) fprintf(stderr, "[dump] cannot open %s\n", getenv("DUMP"));

    int ref_match = 0,ref_numeric_match=1;
    if (is_ref) {
        int match = 0;
        printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
        printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
        /* the "C engine :" line holds the ids only */
        if (g_tok) { printf("\nText      : "); print_decoded(stdout,out,np,nfull); }
        printf("\nMatching tokens: %d/%d\n", match, n_new);
        if(ref_logits)ref_numeric_match=compare_reference_logits(g_last_logit,ref_logits);
        ref_match = match;
    } else {
    if (g_openai) {
        emit_openai_result(out, np, n_new, g_stream);
    } else if (g_stream) {
        stream_flush(); fprintf(stderr, "\n");
    } else {
        fprintf(stderr, "\nGenerated (%d new tokens):\n", n_new);
        if (g_tok) { fprintf(stderr,"Text      : "); print_decoded(stderr,out,np,np+n_new); fprintf(stderr,"\n"); }
        else { fprintf(stderr, "Ids       : "); for (int i=np;i<np+n_new;i++) fprintf(stderr, "%d ", out[i]); fprintf(stderr, "\n"); }
    }
    }
    double tot = m.hits + m.miss;
    if (g_ttft >= 0) fprintf(stderr, "TTFT: %.2f s (time to first token)\n", g_ttft);
    q38_spec_report(&m, &g_q38_run_spec, "run");
    q38_vocab_report(&m, "run");
    q38_spec_free(&g_q38_run_spec);
    if (g_q38_mtp_dump) { fclose(g_q38_mtp_dump); g_q38_mtp_dump = NULL; }
    tm_report(&m);
    fprintf(stderr, "\nPEAK RSS: %.2f GB\n", rss_gb());
    qt_stats();   /* VRAM tier hits/misses/swaps, if on */
    q38_mask_report();
    fprintf(stderr, "Expert cache hit rate: %.1f%% (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
           (unsigned long long)m.hits, (unsigned long long)m.miss);
    fprintf(stderr, "Speed: %.2f tok/s (%.1fs for %d tokens)\n", n_new/dt, dt, n_new);
#ifdef COLI_CUDA
    q38cc_report(&m);
#endif
#ifdef COLI_VULKAN
    q38_vk_report();
    q38c_report(&m);
    vkt_report("run", m.hits, m.miss);
#endif
    rt_save(g_q38_usage, 0);
    q38_vocab_save(&m);
    free(g_last_logit); g_last_logit=NULL;
    q38_model_free(&m); free(out); free(prompt); free(full); json_free(ref_root);
    free(buf); free(arena); free_tokenizer(); rt_destroy();
    /* Oracle mode is a gate, not a report: a mismatch must fail the caller.
     * inkling.c does the same (`return (match == ngen) ? 0 : 1;`) and its CI
     * job relies on it — without this, tools/make_qwen38_oracle.py could be
     * wired into a workflow that stays green through any regression. */
    if (is_ref) return ref_match == n_new && ref_numeric_match ? 0 : 1;
    return 0;
}
#endif /* QWEN38_TEST_SERVE */
#endif /* !QWEN38_NO_MAIN || QWEN38_TEST_SERVE */
#if defined(QWEN38_NO_MAIN) && !defined(QWEN38_TEST_SERVE)
/* q38_state_later and q38_ps_plan (above) count what a serve allocates once it runs; a test
 * build has no serve, and the tier's start (below) still asks */
static size_t q38_state_later(Model *m){ (void)m; return 0; }
static size_t q38_ps_plan(const Model *m){ (void)m; return 0; }
#endif

static int q38_u64_mul(uint64_t left,uint64_t right,uint64_t *out){
    if(!out||(right&&left>UINT64_MAX/right))return -1;*out=left*right;return 0;
}
static int q38_u64_add(uint64_t *total,uint64_t value){
    if(!total||*total>UINT64_MAX-value)return -1;*total+=value;return 0;
}

static int q38_segment_tensor_storage_valid(const st_tensor *tensor){
    uint64_t expected_bytes;
    if(!tensor||tensor->dtype<0||tensor->dtype>6||tensor->numel<1||
       tensor->nbytes<1||q38_u64_mul((uint64_t)tensor->numel,
                                    (uint64_t)st_dtype_esz(tensor->dtype),
                                    &expected_bytes)||
       expected_bytes>INT64_MAX)return 0;
    return tensor->nbytes==(int64_t)expected_bytes;
}

enum {
    Q38_EXPERT_FP8_BLOCK = 1u << 0,
    Q38_EXPERT_FP8_EXPANDED = 1u << 1,
    Q38_EXPERT_BF16 = 1u << 2,
    Q38_EXPERT_F16 = 1u << 3,
    Q38_EXPERT_F32 = 1u << 4
};

/* Return the bytes retained by one cache matrix after loading.  The source
 * dtype alone is not enough: native FP8 retains its F32 block scales, native
 * BF16 retains two-byte elements, and both opt-out modes retain expanded F32.
 * Keeping this calculation beside the loader's representation choices makes
 * Segment's memory contract describe the allocation it actually performs. */
static int q38_segment_matrix_bytes(Model *m,const char *weight_name,
                                    int rows,int cols,uint64_t *bytes,
                                    unsigned *numeric_kinds){
    uint64_t elements;
    if(!m||!weight_name||!bytes||!numeric_kinds||rows<1||cols<1||
       q38_u64_mul((uint64_t)rows,(uint64_t)cols,&elements)||
       elements>INT64_MAX)return -1;
    st_tensor *weight=st_find(&m->S,weight_name);
    if(!weight||!q38_segment_tensor_storage_valid(weight)||
       (weight->dtype>2&&weight->dtype!=4)||weight->rank!=2||
       weight->shape[0]!=rows||weight->shape[1]!=cols||
       weight->numel!=(int64_t)elements)return -1;
    if(weight->dtype==4){
        char scale_name[340];
        int length=snprintf(scale_name,sizeof scale_name,"%s_scale_inv",weight_name);
        int64_t block_rows=fp8_nblk(rows),block_cols=fp8_nblk(cols);
        st_tensor *scale=length>0&&(size_t)length<sizeof scale_name?
                         st_find(&m->S,scale_name):NULL;
        if(!scale||scale->dtype<0||scale->dtype>2||scale->rank!=2||
           scale->shape[0]!=block_rows||scale->shape[1]!=block_cols||
           scale->numel!=block_rows*block_cols||
           !q38_segment_tensor_storage_valid(scale))return -1;
        if(m->native_fp8){
            uint64_t scale_bytes;
            if(q38_u64_mul((uint64_t)scale->numel,sizeof(float),&scale_bytes)||
               q38_u64_add(&elements,scale_bytes))return -1;
            *bytes=elements;*numeric_kinds|=Q38_EXPERT_FP8_BLOCK;
        }else{
            if(q38_u64_mul(elements,sizeof(float),bytes))return -1;
            *numeric_kinds|=Q38_EXPERT_FP8_EXPANDED;
        }
        return 0;
    }
    if(weight->dtype<0||weight->dtype>2)return -1;
    uint64_t element_bytes=weight->dtype==0&&m->native_bf16?
                           sizeof(uint16_t):sizeof(float);
    if(q38_u64_mul(elements,element_bytes,bytes))return -1;
    *numeric_kinds|=weight->dtype==0?Q38_EXPERT_BF16:
                    weight->dtype==1?Q38_EXPERT_F16:Q38_EXPERT_F32;
    return 0;
}

static int q38_segment_fused_matrix_bytes(Model *m,const st_tensor *tensor,
                                          int64_t elements,uint64_t *bytes,
                                          unsigned *numeric_kinds){
    if(!m||!bytes||!numeric_kinds||!tensor||tensor->dtype<0||
       tensor->dtype>2||elements<1||elements>tensor->numel||
       !q38_segment_tensor_storage_valid(tensor))return -1;
    uint64_t element_bytes=tensor->dtype==0&&m->native_bf16?
                           sizeof(uint16_t):sizeof(float);
    if(q38_u64_mul((uint64_t)elements,element_bytes,bytes))return -1;
    *numeric_kinds|=tensor->dtype==0?Q38_EXPERT_BF16:
                    tensor->dtype==1?Q38_EXPERT_F16:Q38_EXPERT_F32;
    return 0;
}

/* Sum the maximum possible resident expert slot for every layer in the loaded
 * range.  Individual-expert containers are allowed to be heterogeneous, so a
 * layer is priced at its largest expert rather than assuming expert zero is
 * representative.  Fused containers have one dtype/geometry for every expert. */
static int q38_segment_expert_layout(Model *m,uint32_t begin,uint32_t end,
                                     uint64_t *bytes_per_capacity,
                                     uint64_t *fixed_scale_bytes,
                                     unsigned *numeric_kinds){
    if(!m||!bytes_per_capacity||!fixed_scale_bytes||!numeric_kinds||begin>=end||
       end>(uint32_t)q38_layer_rows(m))return -1;
    Cfg *c=&m->c;uint64_t range_bytes=0,range_scales=0;unsigned kinds=0;
    for(uint32_t layer=begin;layer<end;layer++){
        char name[320];q38_name(m,name,sizeof name,(int)layer,
                                "mlp.experts.gate_up_proj");
        st_tensor *gate_up=st_find(&m->S,name);uint64_t layer_bytes=0;
        if(gate_up){
            if(gate_up->rank!=3||gate_up->shape[0]!=c->experts||
               gate_up->shape[1]!=(int64_t)2*c->inter||
               gate_up->shape[2]!=c->hidden)return -1;
            uint64_t part;
            if(q38_segment_fused_matrix_bytes(m,gate_up,
                 (int64_t)2*c->inter*c->hidden,&part,&kinds)||
               q38_u64_add(&layer_bytes,part))return -1;
            q38_name(m,name,sizeof name,(int)layer,"mlp.experts.down_proj");
            st_tensor *down=st_find(&m->S,name);
            if(!down||down->rank!=3||down->shape[0]!=c->experts||
               down->shape[1]!=c->hidden||down->shape[2]!=c->inter||
               q38_segment_fused_matrix_bytes(m,down,
                    (int64_t)c->hidden*c->inter,&part,&kinds)||
               q38_u64_add(&layer_bytes,part))return -1;
        }else{
            const char *projection[3]={"gate_proj","up_proj","down_proj"};
            int rows[3]={c->inter,c->inter,c->hidden};
            int cols[3]={c->hidden,c->hidden,c->inter};
            int all_native_fp8=m->native_fp8;
            for(int expert=0;expert<c->experts;expert++){
                uint64_t expert_bytes=0;
                for(int projection_index=0;projection_index<3;projection_index++){
                    char suffix[192];
                    int length=snprintf(suffix,sizeof suffix,
                        "mlp.experts.%d.%s.weight",expert,
                        projection[projection_index]);
                    if(length<0||(size_t)length>=sizeof suffix)return -1;
                    q38_name(m,name,sizeof name,(int)layer,suffix);
                    st_tensor *weight=st_find(&m->S,name);
                    if(!weight||weight->dtype!=4)all_native_fp8=0;
                    uint64_t part;
                    if(q38_segment_matrix_bytes(m,name,rows[projection_index],
                         cols[projection_index],&part,&kinds)||
                       q38_u64_add(&expert_bytes,part))return -1;
                }
                if(expert_bytes>layer_bytes)layer_bytes=expert_bytes;
            }
            if(all_native_fp8){
                uint64_t scale_count=(uint64_t)fp8_nblk(c->inter)*
                                     (uint64_t)fp8_nblk(c->hidden);
                uint64_t per_slot_scales,layer_scale_bank;
                if(q38_u64_mul(3u,scale_count,&per_slot_scales)||
                   q38_u64_mul(per_slot_scales,sizeof(float),&per_slot_scales)||
                   layer_bytes<per_slot_scales||
                   q38_u64_mul(per_slot_scales,(uint64_t)c->experts,
                               &layer_scale_bank)||
                   q38_u64_add(&range_scales,layer_scale_bank))return -1;
                /* Eligible checkpoints borrow normalized scales from one
                 * per-layer bank, so only raw FP8 payload belongs to a slot.
                 * Charging the full bank even for a repacked checkpoint that
                 * later falls back is conservative and keeps tight Segment
                 * memory limits safe. */
                layer_bytes-=per_slot_scales;
            }
        }
        if(!layer_bytes||q38_u64_add(&range_bytes,layer_bytes))return -1;
    }
    *bytes_per_capacity=range_bytes;*fixed_scale_bytes=range_scales;
    *numeric_kinds=kinds;return 0;
}

/* Said once at startup: the representation the routed-expert cache holds,
 * what one expert costs in it, what the cache costs full at this cap, and
 * how many experts per layer the RAM still available now (resident weights
 * loaded, cache empty) would hold at that size -- the number a cap is chosen
 * against, and the one the int4-g64 sidecar moves. */
static void q38_expert_report(Model *m, int cap) {
    Cfg *c = &m->c;
    int layers = m->range_end - m->range_begin;
    if (g_q38_gguf) {
        char nm[3][64]; const char *kn[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
        uint64_t bytes = 0; const gguf_tensor *t[3];
        for (int k = 0; k < 3; k++) {
            snprintf(nm[k], sizeof nm[k], "blk.%d.%s.weight", m->range_begin, kn[k]);
            t[k] = gguf_find(&g_q38gg, nm[k]);
            if (t[k]) bytes += (uint64_t)(t[k]->nbytes / c->experts);
        }
        fprintf(stderr, "[qwen38] routed experts: GGUF %s/%s/%s (layer %d), %.2f MiB per expert; cache %d/layer\n",
                t[0] ? gq_type_name(t[0]->type) : "?", t[1] ? gq_type_name(t[1]->type) : "?",
                t[2] ? gq_type_name(t[2]->type) : "?", m->range_begin, bytes / 1048576.0, cap);
        return;
    }
    uint64_t per_capacity = 0, fixed = 0, snapshot_expert = 0;
    unsigned kinds = 0;
    if (layers < 1) return;
    if (!q38_segment_expert_layout(m, (uint32_t)m->range_begin, (uint32_t)m->range_end,
                                   &per_capacity, &fixed, &kinds))
        snapshot_expert = per_capacity / (uint64_t)layers;
    const char *what = kinds == Q38_EXPERT_FP8_BLOCK ? "native FP8" :
                       kinds == Q38_EXPERT_FP8_EXPANDED ? "FP8 expanded to f32 (Q38_NATIVE_FP8=0)" :
                       kinds == Q38_EXPERT_BF16 ? (m->native_bf16 ? "BF16" : "BF16 expanded to f32") :
                       kinds == Q38_EXPERT_F16 || kinds == Q38_EXPERT_F32 ? "f32" : "mixed";
    uint64_t per_expert = snapshot_expert;
    char extra[160] = "";
    if (m->x4) {
        per_expert = (uint64_t)m->x4->record_bytes;
        snprintf(extra, sizeof extra, " (the snapshot's %s: %llu bytes)", what,
                 (unsigned long long)snapshot_expert);
        what = m->x4->lb ? m->x4->lb->dir : "int4-g64 from " Q38_INT4_DIR "/";   /* and no FP8 scale bank is built */
    } else if (fixed) {
        snprintf(extra, sizeof extra, " + %.1f MiB resident scale bank", fixed / 1048576.0);
    }
    if (!per_expert) {
        fprintf(stderr, "[qwen38] routed experts: %s, size unknown; cache %d/layer\n", what, cap);
        return;
    }
    double full = (double)per_expert * (double)cap * (double)layers;
    fprintf(stderr, "[qwen38] routed experts: %s, %llu bytes (%.2f MiB) per expert%s; "
                    "cache %d/layer x %d layers = %.2f GiB full",
            what, (unsigned long long)per_expert, per_expert / 1048576.0, extra,
            cap, layers, full / 1073741824.0);
    double available = compat_mem_available_gb() * 1e9;
    if (available > 0) {
        double room = available / ((double)per_expert * (double)layers);
        int holds = room > (double)c->experts ? c->experts : (int)room;
        fprintf(stderr, "; %.1f GB available now holds %d/layer", available / 1e9, holds);
    }
    fprintf(stderr, "\n");
}

/* ---- the Vulkan routed-expert tier (vk_tier.c) ---------------------------------
 * After the dense trunk is int8, the device is open and the history is read: tell
 * the tier how this snapshot's experts sit in RAM, what else will live on the
 * device, and how much RAM the expert cache may still take; then fill it from the
 * history, reading the planned experts straight from the files (not through the
 * LRU, which keeps its own working set). The MTP head's layer goes on the tier as
 * an extra layer, its experts in the form the snapshot keeps them (FP8 beside the
 * int4 sidecar); it has no history, so the drafts fill it. */
#ifdef COLI_VULKAN
static void q38_vk_dense_add(const Q38Weight *w,size_t *bytes){
    if(!w||!q38_vk_eligible(w))return;
    *bytes+=w->q8?(size_t)w->rows*w->cols+(size_t)w->rows*sizeof(float):(size_t)q38_weight_bytes(w);
}
static size_t q38_vk_dense_bytes(Model *m){
    size_t b=0;
    if(!g_vk_dense&&!g_vk_chain)return 0;
    if(coli_vk_dense_device_only())return 0;   /* placed already (q38_dho_start): the free memory the tier reads counts them */
    if(g_q38_vk_noup)return 0;   /* a partial chain placed its layers already, and nothing else goes up */
    q38_vk_dense_add(&m->lm_head,&b);
    const GatedResidual *f=&m->final_gr;
    q38_vk_dense_add(&f->down,&b);q38_vk_dense_add(&f->up,&b);q38_vk_dense_add(&f->inject,&b);
    for(int i=0;i<q38_layer_rows(m);i++){
        const Layer *L=&m->L[i];
        const Q38Weight *w[]={&L->router,&L->sh_g,&L->sh_u,&L->sh_d,&L->q,&L->k,&L->v,&L->o,&L->idx_qk,
                              &L->dn_qkv,&L->dn_z,&L->dn_b,&L->dn_a,&L->dn_out,&L->ple_key,&L->ple_value,
                              &L->attn_gr.down,&L->attn_gr.up,&L->attn_gr.inject,
                              &L->mlp_gr.down,&L->mlp_gr.up,&L->mlp_gr.inject};
        for(size_t k=0;k<sizeof w/sizeof *w;k++)q38_vk_dense_add(w[k],&b);
    }
    if(m->mtp){
        q38_vk_dense_add(&m->mtp_fc_emb,&b);q38_vk_dense_add(&m->mtp_fc_hid,&b);
        q38_vk_dense_add(&m->mtp_mixer.down,&b);q38_vk_dense_add(&m->mtp_mixer.up,&b);
    }
    return b;
}
/* One planned expert read without the LRU: the int4 record, or the native FP8
 * ranges with the layer's scale bank. buf holds the bytes; 0 when this layout has
 * no direct read (the caller loads it through a temporary slot instead). */
static int q38_vk_read_direct(Model *m,int layer,int e,uint8_t *buf,int64_t cap,VktExpertSrc *src){
    if(q38_layer_int4(m,layer)){
        Q38Int4Experts *x=m->x4;
        if(x->record_bytes>cap)return 0;
        q38_x4_read(m,layer,e,buf,cap,"pread Qwen3.8 int4 expert (Vulkan tier)");
        const float *sc=(const float*)(buf+x->scale_off);
        *src=(VktExpertSrc){buf,buf+x->code_bytes[0],buf+x->code_bytes[0]+x->code_bytes[1],
                            sc,sc+x->scale_count[0],sc+x->scale_count[0]+x->scale_count[1]};
        return 1;
    }
    st_tensor *w[3];
    if(!q38_native_fp8_expert_tensors(m,layer,e,w)||m->expert_scales[layer].ready!=1)return 0;
    int64_t pair=w[0]->nbytes+w[1]->nbytes;
    if(pair+w[2]->nbytes>cap)return 0;
    st_read_range_raw_cap(&m->S,w[0]->fd,w[0]->off,pair,buf,cap,1,"pread Qwen3.8 gate/up expert (Vulkan tier)");
    st_read_range_raw_cap(&m->S,w[2]->fd,w[2]->off,w[2]->nbytes,buf+pair,cap-pair,1,"pread Qwen3.8 down expert (Vulkan tier)");
    const Q38ExpertScaleCache *bank=&m->expert_scales[layer];
    const float *sc=bank->values+(int64_t)e*3*bank->scale_count;
    *src=(VktExpertSrc){buf,buf+w[0]->nbytes,buf+pair,sc,sc+bank->scale_count,sc+2*bank->scale_count};
    return 1;
}
/* Is the expert in this layer's RAM cache now (the tier's balance asks)? */
static int q38_vk_in_ram(void *ctx,int layer,int e){
    Model *m=(Model*)ctx; LCache *lc=&m->cache[layer];
    int si=lc->by_expert?lc->by_expert[e]:-1;
    return si>=0&&si<lc->n&&lc->slots[si].eid==e;
}
/* The tier's host pool took `bytes` of the RAM the expert cache was sized from (vk_tier.h,
 * ram_given): fewer slots a layer, top-k at least (COLI_VK_TIER_HOST_GB sizes the pool
 * instead, and the cache keeps its size). */
static size_t g_q38_vk_slot_bytes;
static void q38_vk_ram_given(void *ctx,size_t bytes){
    Model *m=(Model*)ctx;Cfg *c=&m->c;int L=0,was=0,now=0;
    for(int i=0;m->cache&&i<c->layers;i++)L+=m->cache[i].slots!=NULL;
    if(L<1||!g_q38_vk_slot_bytes)return;
    const size_t per=g_q38_vk_slot_bytes*(size_t)L;
    const int cut=(int)((bytes+per-1)/per);
    for(int i=0;i<c->layers;i++){
        LCache *lc=&m->cache[i];
        if(!lc->slots)continue;
        int cap=lc->cap-cut;
        if(cap<c->topk)cap=c->topk;
        if(cap<lc->n)cap=lc->n;   /* slots filled already stay */
        if(cap>lc->cap)cap=lc->cap;
        was=lc->cap;now=cap;lc->cap=cap;
    }
    fprintf(stderr,"[VK] qwen38: the tier's host pool took %.1f GiB of the RAM the expert cache was sized from: %d slots a layer, not %d\n",
            bytes/1073741824.0,now,was);
}
/* The tier's streaming (a big prompt chunk's cold experts on the device): an expert's
 * bytes as the CPU path has them, through the layer's RAM cache (a slot stays valid
 * until the next load); several at once through the parallel reads. */
static int q38_vk_load(void *ctx,int layer,int e,VktExpertSrc *src,void **h){
    Model *m=(Model*)ctx;Slot *s=q38_expert_get(m,layer,e);
    if(!s)return 0;
    *src=q38_vk_src(s);*h=s;return 1;
}
static void q38_vk_release(void *ctx,void *h){(void)ctx;q38_vk_src_done((Slot*)h);}   /* GGUF: the int8-g32 copy the tier read */
static int q38_vk_load_batch(void *ctx,int layer,const int *e,int n,VktExpertSrc *srcs,void **h){
    Model *m=(Model*)ctx;Slot *sl[64];
    if(n>m->cache[layer].cap)n=m->cache[layer].cap;
    if(n<2||n>64||!q38_expert_get_batch(m,layer,e,n,sl))return 0;
    for(int i=0;i<n;i++){srcs[i]=q38_vk_src(sl[i]);h[i]=sl[i];}
    return n;
}
/* The GGUF experts of layers [begin,end) as the device takes them: their ggml blocks, gate
 * and up of one type in a layer, whole blocks in both widths. The types may change from
 * layer to layer (published files give a few layers bigger ones): *gu, *dn the commonest
 * layer's, lgu/ldn [end-begin] every layer's, *mixed whether they differ (lgu NULL: they
 * may not). *ram_expert: the biggest expert's bytes in RAM. 0 when they do not go raw. */
static int q38_vk_gguf_fmts(Model *m,int begin,int end,VktFmt *gu,VktFmt *dn,size_t *ram_expert,
                            VktFmt *lgu,VktFmt *ldn,int *mixed){
    Cfg *c=&m->c;int n=end-begin,mx=0,best=0,bestn=0;
    const char *e=getenv("COLI_VK_GGUF_RAW");
    if(e&&e[0]=='0')return 0;
    if(begin>=c->layers&&g_q38_gg_mtp_layer<0)return 0;
    int *ty=(int*)malloc((size_t)n*2*sizeof(int));
    if(!ty)return 0;
    *ram_expert=0;
    for(int l=begin;l<end;l++){
        const gguf_tensor *t[3];q38_gg_expert_tensors(m,l,t);
        int bg=coli_vk_block_elems(100+t[0]->type),bd=coli_vk_block_elems(100+t[2]->type);
        if(t[0]->type!=t[1]->type||!bg||!bd||c->hidden%bg||c->inter%bd){free(ty);return 0;}
        size_t b=0;for(int k=0;k<3;k++)b+=(size_t)(t[k]->nbytes/c->experts);
        if(b>*ram_expert)*ram_expert=b;
        ty[2*(l-begin)]=t[0]->type;ty[2*(l-begin)+1]=t[2]->type;
        if(ty[2*(l-begin)]!=ty[0]||ty[2*(l-begin)+1]!=ty[1])mx=1;
    }
    if(mx&&!lgu){free(ty);return 0;}
    for(int a=0;a<n;a++){
        int k=0;for(int b=0;b<n;b++)k+=ty[2*b]==ty[2*a]&&ty[2*b+1]==ty[2*a+1];
        if(k>bestn){bestn=k;best=a;}
        if(lgu){lgu[a]=(VktFmt){(VktSrc)(VKT_SRC_GGML+ty[2*a]),0};ldn[a]=(VktFmt){(VktSrc)(VKT_SRC_GGML+ty[2*a+1]),0};}
    }
    gu->kind=(VktSrc)(VKT_SRC_GGML+ty[2*best]);gu->gs=0;dn->kind=(VktSrc)(VKT_SRC_GGML+ty[2*best+1]);dn->gs=0;
    if(mixed)*mixed=mx;
    free(ty);
    return 1;
}
/* The tier's source form of layers [begin,end)'s routed experts as the snapshot
 * keeps them (not the int4 sidecar's), and one expert's bytes in RAM; VKT_SRC_NONE
 * when they mix formats. */
static VktFmt q38_vk_native_fmt(Model *m,int begin,int end,size_t *ram_expert){
    Cfg *c=&m->c;int H=c->hidden,F=c->inter;
    uint64_t per_capacity=0,fixed=0;unsigned kinds=0;
    VktFmt f={VKT_SRC_NONE,0};
    if(g_q38_gguf){   /* the ggml blocks go to the device as int8 per 32 (q38_vk_src); in RAM, what the file holds */
        if(begin>=c->layers&&g_q38_gg_mtp_layer<0)return f;
        const gguf_tensor *t[3]; q38_gg_expert_tensors(m,begin,t);
        *ram_expert=0; for(int k=0;k<3;k++)*ram_expert+=(size_t)(t[k]->nbytes/c->experts);
        f.kind=VKT_SRC_I8_GS; f.gs=32; (void)H; (void)F; return f;
    }
    if(q38_segment_expert_layout(m,(uint32_t)begin,(uint32_t)end,&per_capacity,&fixed,&kinds))return f;
    if(kinds==Q38_EXPERT_FP8_BLOCK&&m->native_fp8){
        for(int l=begin;l<end;l++)
            if(!q38_prepare_expert_scale_bank(m,l))return f;
        f.kind=VKT_SRC_FP8_BLOCK; f.gs=FP8_BLOCK; *ram_expert=(size_t)3*H*F;
    } else if(kinds==Q38_EXPERT_BF16&&m->native_bf16){ f.kind=VKT_SRC_BF16; *ram_expert=(size_t)3*H*F*2; }
    else if(kinds==Q38_EXPERT_BF16||kinds==Q38_EXPERT_F16||kinds==Q38_EXPERT_F32||kinds==Q38_EXPERT_FP8_EXPANDED){
        f.kind=VKT_SRC_F32; *ram_expert=(size_t)3*H*F*4;
    }
    return f;
}
/* the context the chain's KV mirror will hold: the cache's when it is there, else what a
 * server allocates at its start (q38_serve_ensure_kv) */
static int q38_vk_chain_ctx(const Model *m){
    if(m->max_t>0)return m->max_t;
    int n=qwen38_max_ctx();
    return n>m->c.max_positions?m->c.max_positions:n;
}
static void q38_vk_tier_start(Model *m,int cap){
    if(!g_vk_ready||qt_ready()){
        if(g_vk_ready&&qt_ready())
            fprintf(stderr,"[VK] tier qwen38: the CUDA expert tier is on and wins; the Vulkan tier stays off\n");
        return;
    }
    Cfg *c=&m->c;int H=c->hidden,F=c->inter,mixed=0;
    VktFmt f={VKT_SRC_NONE,0},fd;size_t ram_expert=0;
    /* a GGUF's types by layer, for the tier when they differ */
    VktFmt *lgu=g_q38_gguf?(VktFmt*)malloc((size_t)c->layers*sizeof(VktFmt)):NULL,
           *ldn=g_q38_gguf?(VktFmt*)malloc((size_t)c->layers*sizeof(VktFmt)):NULL;
    if(m->x4&&m->x4->lb&&(m->x4->lb->vq==2||m->x4->lb->mx)){
        fprintf(stderr,"[VK] tier qwen38: the %s experts have no device form yet; they stay on the CPU\n",
                m->x4->lb->vq==2?"vq1":m->x4->lb->name);
        free(lgu);free(ldn);return;
    }
    if(m->x4&&m->x4->lb&&m->x4->lb->vq&&coli_vk_set_vq2_books(&m->x4->vqb->a[0][0],&m->x4->vqb->b[0][0])){
        fprintf(stderr,"[VK] tier qwen38: the device's block table already holds other vq2 codebooks; the experts stay on the CPU\n");
        free(lgu);free(ldn);return;
    }
    if(m->x4&&m->x4->lb){
        /* colibri's low-bit experts: the same codes and scales on the device (blockdec.glsl;
         * vq2's codebooks in its table buffer, set above) */
        f.kind=m->x4->lb->vq?VKT_SRC_LB_VQ2:!strcmp(m->x4->lb->name,"int2g32")?VKT_SRC_LB_I2G32:
               !strcmp(m->x4->lb->name,"int2g16")?VKT_SRC_LB_I2G16:VKT_SRC_LB_I3G16;
        f.gs=0;ram_expert=(size_t)m->x4->record_bytes;
    }
    else if(m->x4){ f.kind=VKT_SRC_I4U_PLANAR64; f.gs=64; ram_expert=(size_t)m->x4->record_bytes; }
    else if(g_q38_gguf&&lgu&&ldn&&q38_vk_gguf_fmts(m,0,c->layers,&f,&fd,&ram_expert,lgu,ldn,&mixed)){
        g_q38_vk_raw=1;
        int same=0;for(int l=0;l<c->layers;l++)same+=lgu[l].kind==f.kind&&ldn[l].kind==fd.kind;
        fprintf(stderr,"[VK] tier qwen38: the GGUF experts' blocks go to the device as the file has them (%s gate/up, %s down",
                gq_type_name((int)(f.kind-VKT_SRC_GGML)),gq_type_name((int)(fd.kind-VKT_SRC_GGML)));
        if(mixed)fprintf(stderr," on %d of %d layers, the others their own types",same,c->layers);
        fprintf(stderr,"; COLI_VK_GGUF_RAW=0: int8 per 32)\n");
    }
    else f=q38_vk_native_fmt(m,0,c->layers,&ram_expert);
    if(!g_q38_vk_raw)fd=f;
    if(!mixed){free(lgu);free(ldn);lgu=ldn=NULL;}
    if(f.kind==VKT_SRC_NONE){
        fprintf(stderr,"[VK] tier qwen38: the routed experts mix formats; they stay on the CPU\n");
        free(lgu);free(ldn);
        return;
    }
    /* the MTP head's layer (index c->layers): by default on a discrete GPU only. On a
     * Radeon 780M (shared RAM) it ran 3.44 tok/s against 3.48 on the CPU, its share of
     * the budget taken from the model's layers; COLI_VK_TIER_MTP=1 or 0 decides. */
    VktFmt fm={VKT_SRC_NONE,0};size_t ram_mtp=0;
    const char *tm=getenv("COLI_VK_TIER_MTP");
    int want_mtp=tm&&*tm?*tm!='0':!coli_vk_device_shares_ram();
    VktFmt fmd={VKT_SRC_NONE,0};
    if(m->mtp&&want_mtp){
        if(g_q38_vk_raw){ if(!q38_vk_gguf_fmts(m,c->layers,c->layers+1,&fm,&fmd,&ram_mtp,NULL,NULL,NULL))fm.kind=VKT_SRC_NONE; }
        else { fm=q38_vk_native_fmt(m,c->layers,c->layers+1,&ram_mtp); fmd=fm; }
        if(fm.kind==VKT_SRC_NONE)fprintf(stderr,"[VK] tier qwen38: the MTP head's experts mix formats; they stay on the CPU\n");
    }
    g_q38_vk_slot_bytes=ram_expert;
    /* the chain's own mirrors, and every expert's room: the planned places come out of what is past them (#3325) */
    const size_t chain_own=g_vk_chain?q38c_late_bytes(m,q38_vk_chain_ctx(m)):0;
    const size_t every_expert=ram_expert*(size_t)c->experts*(size_t)c->layers;
    int igpu=q38_mtp_igpu_wanted(m,coli_vk_device_igpu_many_cu(),g_vk_chain==COLI_VK_CHAIN_ON);
    VktConfig vc={.engine="qwen38",.layers=c->layers,.experts=c->experts,.hidden=H,.inter=F,.topk=c->topk,
                  .gate_up=f,.down=fd,.act=VKT_ACT_SWIGLU,
                  .extra_layers=fm.kind!=VKT_SRC_NONE,.extra_gate_up=fm,.extra_down=fmd,
                  .extra_whole=q38c_mtp_planned(m),   /* the head's layer on the device: its experts whole, in the frame */
                  .max_rows=q38_moe_prefill_rows(c,q38_prefill_batch_rows())*c->topk,
                  .ram_reserve=q38_vk_tier_ram_reserve(m,cap,ram_expert,igpu),
                  .ram_floor=q38_vk_tier_ram_reserve(m,c->topk,ram_expert,igpu),.ram_given=q38_vk_ram_given,
                  .ram_later=q38_state_later(m)+q38_ps_plan(m),
                  .dense_bytes=q38_vk_dense_bytes(m),
                  .chain_bytes=g_vk_chain?chain_own+q38c_places_bytes(m,chain_own+q38_vk_dense_bytes(m)+every_expert):0,
                  .stage=g_vk_chain,   /* the chain stages a prompt chunk's host pool experts */
                  .in_ram=q38_vk_in_ram,.ram_ctx=m,
                  .load=q38_vk_load,.release=q38_vk_release,.load_ctx=m,.load_batch=q38_vk_load_batch,
                  .layer_gate_up=lgu,.layer_down=ldn};
    if(vc.max_rows<64)vc.max_rows=64;
    uint32_t **heat=rt_counts_all();
    atexit(coli_vk_shutdown);   /* before vkt_init, which makes the expert batch's pipelines and can still refuse (no room): the device goes at exit either way, after the tier's teardown */
    int tier_on=vkt_init(&vc,heat);
    free(lgu);free(ldn);   /* read during vkt_init only */
    if(!tier_on)return;
    atexit(vkt_shutdown);
    if(igpu)q38_mtp_igpu_defaults(m);   /* the tier is up and has left room for the cache of the head */
    /* the warm start: the history's hottest experts, read in parallel */
    int all=(c->layers+(m->mtp?1:0))*c->experts,*pl=(int*)malloc((size_t)all*sizeof(int)),*pe=(int*)malloc((size_t)all*sizeof(int));
    if(!pl||!pe){free(pl);free(pe);return;}
    const char *warm=getenv("COLI_VK_TIER_WARM");   /* 0: no warm start, the tier fills as experts pass by */
    int n=warm&&*warm=='0'?0:vkt_plan(pl,pe,all);
    if(n>0){
        double t0=now_s();
        int64_t bufb=m->x4?m->x4->record_bytes:(int64_t)3*H*F;
        int direct=(m->x4&&!m->x4->lb)||f.kind==VKT_SRC_FP8_BLOCK;   /* the int4 record or FP8 ranges read straight */
        if(direct){
            #pragma omp parallel
            {
                uint8_t *buf=(uint8_t*)malloc((size_t)bufb);
                #pragma omp for schedule(dynamic,4)
                for(int i=0;i<n;i++){
                    VktExpertSrc src;
                    if(buf&&q38_vk_read_direct(m,pl[i],pe[i],buf,bufb,&src))vkt_put(pl[i],pe[i],&src);
                    else vkt_put(pl[i],pe[i],NULL);
                }
                free(buf);
            }
        } else {
            /* BF16/f32 experts (the small fixtures): through a temporary slot, serially */
            for(int i=0;i<n;i++){
                Slot tmp; memset(&tmp,0,sizeof tmp);
                q38_load_expert(m,pl[i],pe[i],&tmp);
                VktExpertSrc src=q38_vk_src(&tmp); vkt_put(pl[i],pe[i],&src); q38_vk_src_done(&tmp);
                q38_weight_free(&tmp.gate);q38_weight_free(&tmp.up);q38_weight_free(&tmp.down);
                free(tmp.fp8_slab);free(tmp.int4_slab);
            }
        }
        vkt_put_done();
        vkt_warm_report("qwen38", n, now_s() - t0);
    }
    free(pl);free(pe);
}
#endif


static int q38_segment_cache_capacity(uint64_t bytes_per_capacity,
                                      uint64_t fixed_scale_bytes,int experts,
                                      uint64_t memory_limit,int *capacity){
    if(!bytes_per_capacity||experts<1||!capacity)return -1;
    if(!memory_limit){*capacity=1;return 0;}
    if(memory_limit<=fixed_scale_bytes)return -1;
    uint64_t slots=(memory_limit-fixed_scale_bytes)/bytes_per_capacity;
    if(!slots)return -1;
    if(slots>(uint64_t)experts)slots=(uint64_t)experts;
    *capacity=(int)slots;return 0;
}

static void q38_segment_numeric_class(char *out,size_t capacity,
                                      unsigned numeric_kinds){
    const char *known=NULL;
    switch(numeric_kinds){
        case Q38_EXPERT_FP8_BLOCK:
            known="qwen38/fp8-block-f32dot-f64blocksum/cpu-v1";break;
        case Q38_EXPERT_FP8_EXPANDED:
            known="qwen38/fp8-expanded-f32dot/cpu-v1";break;
        case Q38_EXPERT_BF16:
            known="qwen38/bf16-values-f32dot/cpu-v1";break;
        case Q38_EXPERT_F16:
            known="qwen38/f16-expanded-f32dot/cpu-v1";break;
        case Q38_EXPERT_F32:
            known="qwen38/f32dot/cpu-v1";break;
        default:
            /* The bitset is part of this opaque compatibility identifier. In
             * particular, FP8_BLOCK and FP8_EXPANDED are different bits, so a
             * heterogeneous range cannot silently change its reduction rules
             * while continuing to claim snapshot/numeric compatibility. */
            snprintf(out,capacity,"qwen38/mixed-expert-arithmetic-%02x/cpu-v1",
                     numeric_kinds);return;
    }
    snprintf(out,capacity,"%s",known);
}

static int q38_segment_cache_resize(Model *m,int capacity){
    if(!m||capacity<1)return -1;
    for(int layer=m->range_begin;layer<m->range_end;layer++){
        LCache *cache=&m->cache[layer];
        if(cache->n||q38_cache_slots_set(cache,capacity))return -1;
    }
    return 0;
}

static int q38_segment_session_state_bytes(const Cfg *c,uint32_t begin,
                                            uint32_t end,uint32_t context,
                                            uint64_t *out){
    if(!c||!out||begin>=end||end>(uint32_t)c->layers||!context)return -1;
    uint64_t total=0,cells,bytes;
    for(uint32_t layer=begin;layer<end;layer++){
        if(c->is_attn[layer]){
            if(q38_u64_mul((uint64_t)c->kv_heads,context,&cells)||
               q38_u64_mul(cells,(uint64_t)c->head_dim,&cells)||
               q38_u64_mul(cells,2u*q38_kv_es(),&bytes)||
               q38_u64_add(&total,bytes)||
               q38_u64_mul(context,(uint64_t)c->idx_dim,&cells)||
               q38_u64_mul(cells,sizeof(float),&bytes)||q38_u64_add(&total,bytes))return -1;
        }else{
            if(q38_u64_mul((uint64_t)c->dn_vheads,(uint64_t)c->dn_kdim,&cells)||
               q38_u64_mul(cells,(uint64_t)c->dn_vdim,&cells)||
               q38_u64_mul(cells,sizeof(float),&bytes)||q38_u64_add(&total,bytes)||
               q38_u64_mul((uint64_t)c->dn_conv_dim,(uint64_t)(c->dn_convk-1),&cells)||
               q38_u64_mul(cells,sizeof(float),&bytes)||q38_u64_add(&total,bytes))return -1;
        }
    }
    if(c->ple_layer>=0&&(uint32_t)c->ple_layer>=begin&&(uint32_t)c->ple_layer<end){
        if(q38_u64_mul((uint64_t)c->hc_width,(uint64_t)(c->ple_convk-1),&cells)||
           q38_u64_mul(cells,(uint64_t)c->ngram_size,&cells)||
           q38_u64_mul(cells,sizeof(float),&bytes)||q38_u64_add(&total,bytes)||
           q38_u64_add(&total,2u*sizeof(int64_t)+sizeof(int)))return -1;
    }
    *out=total;return 0;
}

#ifdef COLI_SEGMENT_ADAPTER
/* ---------- engine-owned Segment adapter ------------------------------ */

typedef struct {
    Model model;
    uint32_t layer_begin, layer_end, context_tokens;
    pthread_mutex_t run_lock;
} Qwen38SegmentEngine;

typedef struct {
    Qwen38SegmentEngine *engine;
    Q38Kv **K, **V;                  /* halves or floats, as the Model's (q38_kv16) */
    float **IK, **DN_rec, **DN_conv;
    int64_t ple_history[2];
    int ple_history_len;
    float *PLE_conv_state;
    uint32_t context_tokens, position;
} Qwen38SegmentSession;

static void qwen38_segment_session_state_free(Qwen38SegmentSession *s) {
    if (!s) return;
    Cfg *c=&s->engine->model.c;
    for (uint32_t i=s->engine->layer_begin;i<s->engine->layer_end;i++) {
        free(s->K ? s->K[i] : NULL); free(s->V ? s->V[i] : NULL); free(s->IK ? s->IK[i] : NULL);
        free(s->DN_rec ? s->DN_rec[i] : NULL); free(s->DN_conv ? s->DN_conv[i] : NULL);
    }
    free(s->K); free(s->V); free(s->IK); free(s->DN_rec); free(s->DN_conv);
    (void)c;
    free(s->PLE_conv_state);
}

static int qwen38_segment_engine_open(
    void **engine_impl, ColiSegmentCapabilities *capabilities,
    const ColiSegmentEngineOptions *options, char *error, size_t error_size) {
    if (!engine_impl || !capabilities || !options || !options->model_dir)
        return coli_segment_adapter_error(error,error_size,"invalid Qwen3.8 Segment open");
    *engine_impl=NULL;
    if (options->backend_mask && (options->backend_mask & ~COLI_SEGMENT_CAP_CPU))
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment currently supports CPU");
    Cfg probe; q38_load_cfg(&probe,options->model_dir); q38_validate_cfg(&probe);
    int layers=probe.layers, maxctx=probe.max_positions;
    uint32_t end=options->layer_end ? options->layer_end : (uint32_t)layers;
    if (options->layer_begin>=end || end>(uint32_t)layers){free(probe.is_attn);
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment range exceeds model");
    }
    if (!options->context_tokens || options->context_tokens>(uint32_t)maxctx || options->context_tokens>INT_MAX){free(probe.is_attn);
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment context exceeds model limit");
    }
    free(probe.is_attn);
    Qwen38SegmentEngine *e=(Qwen38SegmentEngine*)calloc(1,sizeof(*e));
    if(!e) return coli_segment_adapter_error(error,error_size,"out of memory opening Qwen3.8 Segment");
    e->layer_begin=options->layer_begin; e->layer_end=end; e->context_tokens=options->context_tokens;
    if(pthread_mutex_init(&e->run_lock,NULL)){free(e);return coli_segment_adapter_error(error,error_size,"cannot initialize Qwen3.8 Segment lock");}
    /* Open with a single empty cache slot so tensor metadata and the effective
     * native-storage switches are available before honoring the caller's
     * budget. No expert is loaded during model_init_range, so resizing here
     * cannot discard data or perturb LRU state. */
    model_init_range(&e->model,options->model_dir,1,8,
                     (int)e->layer_begin,(int)e->layer_end,0,0);
    uint64_t bytes_per_capacity=0,fixed_scale_bytes=0;
    unsigned numeric_kinds=0;int cap=1;
    if(q38_segment_expert_layout(&e->model,e->layer_begin,e->layer_end,
                                 &bytes_per_capacity,&fixed_scale_bytes,
                                 &numeric_kinds)){
        q38_model_free(&e->model);pthread_mutex_destroy(&e->run_lock);free(e);
        return coli_segment_adapter_error(error,error_size,
            "Qwen3.8 Segment checkpoint has an unsupported expert layout");
    }
    if(q38_segment_cache_capacity(bytes_per_capacity,fixed_scale_bytes,
                                  e->model.c.experts,
                                  options->memory_limit_bytes,&cap)){
        q38_model_free(&e->model);pthread_mutex_destroy(&e->run_lock);free(e);
        return coli_segment_adapter_error(error,error_size,
            "Qwen3.8 Segment memory limit cannot hold one expert per loaded layer");
    }
    if(cap!=1&&q38_segment_cache_resize(&e->model,cap)){
        q38_model_free(&e->model);pthread_mutex_destroy(&e->run_lock);free(e);
        return coli_segment_adapter_error(error,error_size,
            "out of memory sizing Qwen3.8 Segment expert cache");
    }
    e->model.max_t=(int)e->context_tokens; e->model.kv_cap=(int)e->context_tokens;
    memset(capabilities,0,sizeof(*capabilities)); capabilities->struct_size=sizeof(*capabilities);
    capabilities->abi_version=COLI_SEGMENT_ABI_VERSION;
    capabilities->flags=COLI_SEGMENT_CAP_TOKEN_IDS|COLI_SEGMENT_CAP_SNAPSHOT|COLI_SEGMENT_CAP_RANGE_NATIVE|
                        COLI_SEGMENT_CAP_MULTI_SESSION|COLI_SEGMENT_CAP_CPU;
    coli_segment_capability_string(capabilities->engine_id,sizeof(capabilities->engine_id),"qwen38");
    coli_segment_capability_string(capabilities->state_schema,sizeof(capabilities->state_schema),"qwen38/hyper-kv-deltanet-ple-f32-v1");
    q38_segment_numeric_class(capabilities->numeric_class,
                              sizeof(capabilities->numeric_class),numeric_kinds);
    capabilities->state_dtype=COLI_SEGMENT_DTYPE_F32; capabilities->state_width=(uint32_t)e->model.c.hc_width;
    capabilities->max_batch_rows=128; capabilities->max_context_tokens=(uint32_t)maxctx; capabilities->num_layers=(uint32_t)layers;
    *engine_impl=e; return 0;
}

static void qwen38_segment_engine_destroy(void *impl) {
    Qwen38SegmentEngine *e=(Qwen38SegmentEngine*)impl; if(!e)return;
    q38_model_free(&e->model); pthread_mutex_destroy(&e->run_lock); free(e);
}

static int qwen38_segment_session_create(void *impl,void **out,const ColiSegmentSessionOptions *options,char *error,size_t error_size) {
    Qwen38SegmentEngine *e=(Qwen38SegmentEngine*)impl;
    if(!e||!out||!options)
        return coli_segment_adapter_error(error,error_size,"invalid Qwen3.8 Segment session context");
    *out=NULL;
    if(!options->context_tokens||options->context_tokens>e->context_tokens)
        return coli_segment_adapter_error(error,error_size,"invalid Qwen3.8 Segment session context");
    uint64_t state_bytes=0;
    if(q38_segment_session_state_bytes(&e->model.c,e->layer_begin,e->layer_end,
                                       options->context_tokens,&state_bytes))
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 session state size overflow");
    if(options->memory_limit_bytes&&state_bytes>options->memory_limit_bytes)
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 session state exceeds memory limit");
    Qwen38SegmentSession *s=(Qwen38SegmentSession*)calloc(1,sizeof(*s)); if(!s)return coli_segment_adapter_error(error,error_size,"out of memory creating Qwen3.8 session");
    s->engine=e;s->context_tokens=options->context_tokens;
    int n=e->model.c.layers; s->K=(Q38Kv**)calloc((size_t)n,sizeof(Q38Kv*));s->V=(Q38Kv**)calloc((size_t)n,sizeof(Q38Kv*));s->IK=(float**)calloc((size_t)n,sizeof(float*));
    s->DN_rec=(float**)calloc((size_t)n,sizeof(float*));s->DN_conv=(float**)calloc((size_t)n,sizeof(float*));
    if(!s->K||!s->V||!s->IK||!s->DN_rec||!s->DN_conv)goto oom;
    Cfg *c=&e->model.c;
    for(uint32_t i=e->layer_begin;i<e->layer_end;i++){
        size_t cells,bytes;
        if(c->is_attn[i]){
            if(coli_segment_size_mul((size_t)c->kv_heads,s->context_tokens,&cells)||coli_segment_size_mul(cells,(size_t)c->head_dim,&cells))goto oom;
            if(coli_segment_size_mul(cells,q38_kv_es(),&bytes))goto oom;
            s->K[i]=(Q38Kv*)calloc(cells,q38_kv_es());s->V[i]=(Q38Kv*)calloc(cells,q38_kv_es());
            if(coli_segment_size_mul((size_t)s->context_tokens,(size_t)c->idx_dim,&cells)||coli_segment_size_mul(cells,sizeof(float),&bytes))goto oom;s->IK[i]=(float*)calloc(cells,sizeof(float));
            if(!s->K[i]||!s->V[i]||!s->IK[i])goto oom;
        }else{
            if(coli_segment_size_mul((size_t)c->dn_vheads,(size_t)c->dn_kdim,&cells)||coli_segment_size_mul(cells,(size_t)c->dn_vdim,&cells))goto oom;s->DN_rec[i]=(float*)calloc(cells,sizeof(float));
            if(coli_segment_size_mul(cells,sizeof(float),&bytes))goto oom;
            if(coli_segment_size_mul((size_t)c->dn_conv_dim,(size_t)c->dn_convk-1,&cells)||coli_segment_size_mul(cells,sizeof(float),&bytes))goto oom;s->DN_conv[i]=(float*)calloc(cells,sizeof(float));
            if(!s->DN_rec[i]||!s->DN_conv[i])goto oom;
        }
    }
    if(c->ple_layer>=0&&(uint32_t)c->ple_layer>=e->layer_begin&&(uint32_t)c->ple_layer<e->layer_end){
        size_t cells,bytes;if(coli_segment_size_mul((size_t)c->hc_width,(size_t)c->ple_convk-1,&cells)||coli_segment_size_mul(cells,(size_t)c->ngram_size,&cells)||coli_segment_size_mul(cells,sizeof(float),&bytes))goto oom;
        s->PLE_conv_state=(float*)calloc(cells,sizeof(float));if(!s->PLE_conv_state)goto oom;
    }
    *out=s;return 0;
oom:qwen38_segment_session_state_free(s);free(s);return coli_segment_adapter_error(error,error_size,"out of memory allocating Qwen3.8 state");
}

static void qwen38_segment_session_destroy(void *impl){Qwen38SegmentSession *s=(Qwen38SegmentSession*)impl;if(!s)return;qwen38_segment_session_state_free(s);free(s);}

static int qwen38_segment_session_run(void *impl,const ColiSegmentRunRequest *r,char *error,size_t error_size){
    Qwen38SegmentSession *s=(Qwen38SegmentSession*)impl; Qwen38SegmentEngine *e=s?s->engine:NULL; Cfg *c=e?&e->model.c:NULL;
    if(!s||!r||r->position!=s->position)return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment requires contiguous positions");
    if(!r->rows||r->rows>128||r->rows>s->context_tokens||
       r->position>s->context_tokens-r->rows||!r->input||!r->output||
       !r->token_ids||r->token_count!=r->rows)
        return coli_segment_adapter_error(error,error_size,"invalid Qwen3.8 Segment run request");
    size_t cells,bytes;if(coli_segment_size_mul((size_t)r->rows,(size_t)c->hc_width,&cells)||coli_segment_size_mul(cells,sizeof(float),&bytes)||r->input_bytes!=bytes||r->output_bytes!=bytes)
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment activation size mismatch");
    for(uint32_t i=0;i<r->rows;i++)if(r->token_ids[i]<0||r->token_ids[i]>=c->vocab)return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment token id outside vocabulary");
    if(r->should_cancel&&r->should_cancel(r->cancel_user_data))return coli_segment_adapter_error(error,error_size,"Qwen3.8 Segment run cancelled");
    if(r->output!=r->input)memcpy(r->output,r->input,bytes);
    pthread_mutex_lock(&e->run_lock); Model *m=&e->model;
    m->K=s->K;m->V=s->V;m->IK=s->IK;m->DN_rec=s->DN_rec;m->DN_conv=s->DN_conv;m->ple_history=s->ple_history;m->ple_history_len=s->ple_history_len;m->PLE_conv_state=s->PLE_conv_state;m->kv_cap=(int)s->context_tokens;m->kv_len=(int)s->position;
    q38_layers_forward_range(m,(float*)r->output,r->token_ids,(int)r->rows,(int)r->position,(int)e->layer_begin,(int)e->layer_end);
    s->ple_history_len=m->ple_history_len;m->K=NULL;m->V=NULL;m->IK=NULL;m->DN_rec=NULL;m->DN_conv=NULL;m->ple_history=NULL;m->PLE_conv_state=NULL;m->kv_len=0;
    pthread_mutex_unlock(&e->run_lock);s->position+=r->rows;return 0;
}

static int qwen38_segment_spans(Qwen38SegmentSession *s,uint32_t position,ColiSegmentStateSpan **out,size_t *count,char *error,size_t error_size){
    Cfg *c=&s->engine->model.c;
    if(position>s->context_tokens)return coli_segment_adapter_error(error,error_size,"Qwen3.8 snapshot position exceeds context");
    size_t cap=0;
    for(uint32_t i=s->engine->layer_begin;i<s->engine->layer_end;i++){
        size_t add=2;
        if(c->is_attn[i]){
            /* One indexer span plus one K and one V span for every KV head. */
            if((uint64_t)c->kv_heads>(SIZE_MAX-1)/2)
                return coli_segment_adapter_error(error,error_size,"Qwen3.8 state span count overflow");
            add=2*(size_t)c->kv_heads+1;
        }
        if(add>SIZE_MAX-cap){return coli_segment_adapter_error(error,error_size,"Qwen3.8 state span count overflow");}
        cap+=add;
    }
    if(c->ple_layer>=0&&(uint32_t)c->ple_layer>=s->engine->layer_begin&&(uint32_t)c->ple_layer<s->engine->layer_end){if(cap>SIZE_MAX-3)return coli_segment_adapter_error(error,error_size,"Qwen3.8 state span count overflow");cap+=3;}
    if(cap>SIZE_MAX/sizeof(ColiSegmentStateSpan))return coli_segment_adapter_error(error,error_size,"Qwen3.8 state span count overflow");
    ColiSegmentStateSpan *v=(ColiSegmentStateSpan*)calloc(cap,sizeof(*v));if(cap&&!v)return coli_segment_adapter_error(error,error_size,"out of memory describing Qwen3.8 state");size_t n=0;
    for(uint32_t i=s->engine->layer_begin;i<s->engine->layer_end;i++)if(c->is_attn[i]){
        size_t cells,rb,stride;
        if(coli_segment_size_mul((size_t)position,(size_t)c->head_dim,&cells)||coli_segment_size_mul(cells,q38_kv_es(),&rb)||coli_segment_size_mul((size_t)s->context_tokens,(size_t)c->head_dim,&stride)){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 attention state size overflow");}
        for(int h=0;h<c->kv_heads;h++){v[n++]=(ColiSegmentStateSpan){q38_kv_at(s->K[i],(size_t)h*stride),rb};v[n++]=(ColiSegmentStateSpan){q38_kv_at(s->V[i],(size_t)h*stride),rb};}
        if(coli_segment_size_mul((size_t)position,(size_t)c->idx_dim,&cells)||coli_segment_size_mul(cells,sizeof(float),&cells)){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 indexer state size overflow");} v[n++]=(ColiSegmentStateSpan){s->IK[i],cells};
    }else{
        size_t cells;
        if(coli_segment_size_mul((size_t)c->dn_vheads,(size_t)c->dn_kdim,&cells)||coli_segment_size_mul(cells,(size_t)c->dn_vdim,&cells)||coli_segment_size_mul(cells,sizeof(float),&cells)){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 recurrent state size overflow");} v[n++]=(ColiSegmentStateSpan){s->DN_rec[i],cells};
        if(coli_segment_size_mul((size_t)c->dn_conv_dim,(size_t)c->dn_convk-1,&cells)||coli_segment_size_mul(cells,sizeof(float),&cells)){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 convolution state size overflow");} v[n++]=(ColiSegmentStateSpan){s->DN_conv[i],cells};
    }
    if(c->ple_layer>=0&&(uint32_t)c->ple_layer>=s->engine->layer_begin&&(uint32_t)c->ple_layer<s->engine->layer_end){v[n++]=(ColiSegmentStateSpan){&s->ple_history_len,sizeof(s->ple_history_len)};v[n++]=(ColiSegmentStateSpan){s->ple_history,sizeof(s->ple_history)};size_t cells;if(coli_segment_size_mul((size_t)c->hc_width,(size_t)c->ple_convk-1,&cells)||coli_segment_size_mul(cells,(size_t)c->ngram_size,&cells)||coli_segment_size_mul(cells,sizeof(float),&cells)){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 PLE state size overflow");}v[n++]=(ColiSegmentStateSpan){s->PLE_conv_state,cells};}
    if(n!=cap){free(v);return coli_segment_adapter_error(error,error_size,"Qwen3.8 state span topology mismatch");}
    *out=v;*count=n;return 0;
}

static int qwen38_segment_session_snapshot(void *impl,ColiSegmentWriteFn wf,void *wd,char *error,size_t es){Qwen38SegmentSession *s=(Qwen38SegmentSession*)impl;ColiSegmentStateSpan *sp=NULL;size_t n=0,bytes=0;if(!s||qwen38_segment_spans(s,s?s->position:0,&sp,&n,error,es)||coli_segment_spans_size(sp,n,&bytes)){free(sp);return coli_segment_adapter_error(error,es,"Qwen3.8 snapshot size overflow");}ColiSegmentSnapshotHeader h;coli_segment_snapshot_header_init(&h,"qwen38",s->engine->layer_begin,s->engine->layer_end,s->context_tokens,s->position,bytes,coli_segment_spans_hash(sp,n));int rc=coli_segment_stream_write(wf,wd,&h,sizeof(h),error,es);if(!rc)rc=coli_segment_spans_write(sp,n,wf,wd,error,es);free(sp);return rc;}

static int qwen38_segment_payload_valid(
    const ColiSegmentStateSpan *spans,size_t count,
    const unsigned char *payload,size_t payload_bytes,
    void *user_data,char *error,size_t error_size){
    Qwen38SegmentSession *s=(Qwen38SegmentSession*)user_data;
    const unsigned char *cursor=payload; size_t consumed=0;
    int found_len=0,found_history=0;
    int history_len=0; int64_t history[2]={0,0};
    for(size_t i=0;i<count;i++){
        if(spans[i].size>payload_bytes-consumed)
            return coli_segment_adapter_error(error,error_size,"Qwen3.8 snapshot payload layout is invalid");
        if(spans[i].data==&s->ple_history_len&&spans[i].size==sizeof(history_len)){
            memcpy(&history_len,cursor,sizeof(history_len));found_len=1;
        }else if(spans[i].data==s->ple_history&&spans[i].size==sizeof(history)){
            memcpy(history,cursor,sizeof(history));found_history=1;
        }
        cursor+=spans[i].size;consumed+=spans[i].size;
    }
    if(!s->PLE_conv_state)return 0;
    Cfg *c=&s->engine->model.c;
    if(!found_len||!found_history||history_len<0||history_len>2||
       (history_len>0&&(history[0]<0||history[0]>=c->vocab))||
       (history_len>1&&(history[1]<0||history[1]>=c->vocab)))
        return coli_segment_adapter_error(error,error_size,"Qwen3.8 snapshot PLE history is invalid");
    return 0;
}

static int qwen38_segment_session_restore(void *impl,ColiSegmentReadFn rf,void *rd,char *error,size_t es){
    Qwen38SegmentSession *s=(Qwen38SegmentSession*)impl; ColiSegmentSnapshotHeader h;
    if(!s||coli_segment_stream_read(rf,rd,&h,sizeof(h),error,es))return -1;
    if(h.position>s->context_tokens||h.layer_begin!=s->engine->layer_begin||
       h.layer_end!=s->engine->layer_end||h.context_tokens!=s->context_tokens)
        return coli_segment_adapter_error(error,es,"Qwen3.8 snapshot identity is incompatible");
    ColiSegmentStateSpan *sp=NULL; size_t n=0,bytes=0;
    if(qwen38_segment_spans(s,h.position,&sp,&n,error,es)||
       coli_segment_spans_size(sp,n,&bytes)||
       coli_segment_snapshot_header_valid(&h,"qwen38",s->engine->layer_begin,
                                          s->engine->layer_end,s->context_tokens,
                                          bytes,error,es)){
        free(sp);return -1;
    }
    int rc=coli_segment_spans_restore_checked(
        sp,n,h.payload_hash,rf,rd,qwen38_segment_payload_valid,s,error,es);
    free(sp);if(rc)return rc;
    pthread_mutex_lock(&s->engine->run_lock);
    q38_qsa_pk_drop_from(s->engine->model.qsa_pk,s->engine->model.c.layers,0,s->engine->model.c.idx_ratio);
    pthread_mutex_unlock(&s->engine->run_lock);
    s->position=h.position;return 0;
}

static const ColiSegmentAdapter qwen38_segment_adapter={sizeof(ColiSegmentAdapter),COLI_SEGMENT_ABI_VERSION,"qwen38",qwen38_segment_engine_open,qwen38_segment_engine_destroy,qwen38_segment_session_create,qwen38_segment_session_destroy,qwen38_segment_session_run,qwen38_segment_session_snapshot,qwen38_segment_session_restore,{0}};
int coli_qwen38_segment_adapter_register(void){return coli_segment_adapter_register(&qwen38_segment_adapter);}
#endif /* COLI_SEGMENT_ADAPTER */

#ifdef COLI_EDGE_ADAPTER
/* ---------- engine-owned model Edge adapter --------------------------- */

typedef struct {
    Model model;
} Qwen38EdgeEngine;

/* Edge owns only the tokenizer and boundary tensors.  Do not call
 * q38_model_free(): a boundary-only model deliberately has no Layer/cache
 * arrays, and keeping this destructor explicit makes it impossible for a
 * later core change to make the Edge process load or free transformer state. */
static void qwen38_edge_engine_destroy(void *engine_impl) {
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)engine_impl;
    if(!engine)return;
    Model *model=&engine->model;
    q38_weight_free(&model->embed);
    q38_weight_free(&model->lm_head);
    free(model->final_gr.norm);
    q38_weight_free(&model->final_gr.down);
    q38_weight_free(&model->final_gr.up);
    free(model->c.is_attn);
    st_destroy(&model->S);
    free_tokenizer();
    free(engine);
}

static int qwen38_edge_engine_open(
    void **engine_impl,ColiEdgeCapabilities *capabilities,
    const ColiEdgeEngineOptions *options,char *error,size_t error_size) {
    if(!engine_impl||!capabilities||!options||!options->model_dir)
        return coli_edge_adapter_error(error,error_size,
                                       "invalid Qwen3.8 Edge open");
    *engine_impl=NULL;
    if(options->backend_mask&&(options->backend_mask&~COLI_EDGE_CAP_CPU))
        return coli_edge_adapter_error(error,error_size,
                                       "Qwen3.8 Edge supports CPU only");
    /* The production tokenizer is process-global.  Segment-only engines do
     * not touch it, so a distributed process may host every Segment adapter
     * plus one Qwen3.8 Edge engine without cross-wiring vocabularies. */
    if(g_tok)
        return coli_edge_adapter_error(error,error_size,
                                       "a Qwen3.8 tokenizer is already active");
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)calloc(1,sizeof(*engine));
    if(!engine)
        return coli_edge_adapter_error(error,error_size,
                                       "out of memory opening Qwen3.8 Edge");
    Model *model=&engine->model;
    model->native_bf16=q38_env_bool("Q38_NATIVE_BF16",1);
    model->native_fp8=q38_env_bool("Q38_NATIVE_FP8",1);
    q38_load_cfg(&model->c,options->model_dir);
    q38_validate_cfg(&model->c);
    st_init(&model->S,options->model_dir);
    if(st_has(&model->S,"model.language_model.embed_tokens.weight"))
        snprintf(model->prefix,sizeof model->prefix,"model.language_model");
    else if(st_has(&model->S,"model.embed_tokens.weight"))
        snprintf(model->prefix,sizeof model->prefix,"model");
    else {
        qwen38_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error,error_size,
            "Qwen3.8 checkpoint has no text embedding");
    }

    Cfg *config=&model->c;char name[320];
    snprintf(name,sizeof name,"%s.embed_tokens.weight",model->prefix);
    model->embed=q38_load_weight(model,name,config->vocab,config->hidden);
    model->lm_head=q38_load_weight(model,"lm_head.weight",
                                   config->vocab,config->hidden);
    q38_load_gr(model,&model->final_gr,-1,NULL,0);

    if(load_tokenizer_from_dir(options->model_dir)) {
        qwen38_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error,error_size,
                                       "cannot load Qwen3.8 tokenizer");
    }

    uint64_t resident=model->resident_weight_bytes;
    uint64_t norm_bytes=(uint64_t)config->hc_width*sizeof(float);
    if(resident>UINT64_MAX-norm_bytes) {
        qwen38_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error,error_size,
                                       "Qwen3.8 Edge resident size overflows");
    }
    resident+=norm_bytes;
    if(options->memory_limit_bytes&&resident>options->memory_limit_bytes) {
        qwen38_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error,error_size,
                                       "Qwen3.8 Edge exceeds memory limit");
    }

    /* Numeric compatibility includes the actual routed-expert representation
     * even though Edge does not load those tensors.  This must be byte-for-byte
     * identical to the full Segment range or the runtime refuses the pairing. */
    uint64_t slot_bytes=0,fixed_scale_bytes=0;unsigned numeric_kinds=0;
    if(q38_segment_expert_layout(model,0,(uint32_t)config->layers,
                                 &slot_bytes,&fixed_scale_bytes,
                                 &numeric_kinds)) {
        qwen38_edge_engine_destroy(engine);
        return coli_edge_adapter_error(error,error_size,
            "Qwen3.8 Edge checkpoint has an unsupported expert layout");
    }
    (void)slot_bytes;(void)fixed_scale_bytes;

    memset(capabilities,0,sizeof(*capabilities));
    capabilities->struct_size=sizeof(*capabilities);
    capabilities->abi_version=COLI_EDGE_ABI_VERSION;
    capabilities->flags=COLI_EDGE_CAP_TOKENIZE|COLI_EDGE_CAP_DETOKENIZE|
                        COLI_EDGE_CAP_GREEDY|COLI_EDGE_CAP_LOGITS|
                        COLI_EDGE_CAP_CPU;
    coli_edge_capability_string(capabilities->engine_id,
                                sizeof(capabilities->engine_id),"qwen38");
    coli_edge_capability_string(
        capabilities->state_schema,sizeof(capabilities->state_schema),
        "qwen38/hyper-kv-deltanet-ple-f32-v1");
    q38_segment_numeric_class(capabilities->numeric_class,
                              sizeof(capabilities->numeric_class),numeric_kinds);
    coli_edge_capability_string(
        capabilities->tokenizer_class,sizeof(capabilities->tokenizer_class),
        "qwen38/hf-byte-bpe-nfc-v1");
    capabilities->state_dtype=COLI_EDGE_DTYPE_F32;
    capabilities->state_width=(uint32_t)config->hc_width;
    capabilities->vocab_size=(uint32_t)config->vocab;
    capabilities->max_batch_rows=128;
    capabilities->max_context_tokens=(uint32_t)config->max_positions;
    capabilities->num_layers=(uint32_t)config->layers;
    capabilities->bos_token_id=-1;
    capabilities->eos_token_id=config->eos_id;
    capabilities->resident_bytes=resident;
    *engine_impl=engine;
    return 0;
}

static int qwen38_edge_tokenize(
    void *engine_impl,const char *text,size_t text_bytes,
    int32_t *token_ids,size_t token_capacity,size_t *token_count,
    char *error,size_t error_size) {
    (void)engine_impl;
    if(!text||!token_count||text_bytes>INT_MAX)
        return coli_edge_adapter_error(error,error_size,
                                       "invalid Qwen3.8 tokenizer input");
    int *ids=NULL,count=0;
    encode_text_n(text,text_bytes,&ids,&count);
    if(count<0||(token_ids&&token_capacity<(size_t)count)) {
        free(ids);
        return coli_edge_adapter_error(error,error_size,
                                       "Qwen3.8 token output buffer is too small");
    }
    *token_count=(size_t)count;
    if(token_ids)
        for(int item=0;item<count;item++)token_ids[item]=ids[item];
    free(ids);
    return 0;
}

static int qwen38_edge_detokenize(
    void *engine_impl,const int32_t *token_ids,size_t token_count,
    char *text,size_t text_capacity,size_t *text_bytes,
    char *error,size_t error_size) {
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)engine_impl;
    if(!engine||!token_ids||!token_count||!text_bytes||token_count>INT_MAX||
       token_count>SIZE_MAX/sizeof(int))
        return coli_edge_adapter_error(error,error_size,
                                       "invalid Qwen3.8 detokenizer input");
    int *ids=(int*)malloc(token_count*sizeof(*ids));
    if(!ids)
        return coli_edge_adapter_error(error,error_size,
            "out of memory detokenizing Qwen3.8 tokens");
    for(size_t item=0;item<token_count;item++){
        int token=token_ids[item];
        if(token<0||token>=engine->model.c.vocab||token>=g_tok_n||
           !g_tok||!g_tok[token]){
            free(ids);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 token ID is not decodable");
        }
        ids[item]=token;
    }
    unsigned char *decoded=NULL;size_t decoded_bytes=0;
    int result=decode_range_alloc(ids,0,(int)token_count,
                                  &decoded,&decoded_bytes);
    free(ids);
    if(result) {
        free(decoded);
        return coli_edge_adapter_error(error,error_size,
            "cannot detokenize Qwen3.8 tokens");
    }
    *text_bytes=decoded_bytes;
    if(text&&text_capacity<decoded_bytes+1u) {
        free(decoded);
        return coli_edge_adapter_error(error,error_size,
                                       "Qwen3.8 text output buffer is too small");
    }
    if(text)memcpy(text,decoded,decoded_bytes+1u);
    free(decoded);
    return 0;
}

static int qwen38_edge_embed(void *engine_impl,
                             const ColiEdgeEmbedRequest *request,
                             char *error,size_t error_size) {
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)engine_impl;
    Cfg *config=&engine->model.c;
    float *output=(float*)request->output;
    float *row=(float*)malloc((size_t)config->hidden*sizeof(*row));
    if(!row)
        return coli_edge_adapter_error(error,error_size,
            "out of memory embedding Qwen3.8 tokens");
    for(uint32_t index=0;index<request->rows;index++) {
        if(request->should_cancel&&
           request->should_cancel(request->cancel_user_data)) {
            free(row);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 Edge embedding cancelled");
        }
        int token=request->token_ids[index];
        if(token<0||token>=config->vocab) {
            free(row);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 token ID is out of range");
        }
        q38_weight_row(&engine->model.embed,token,row);
        float *state=output+(size_t)index*config->hc_width;
        for(int copy=0;copy<config->hc_count;copy++)
            memcpy(state+(size_t)copy*config->hidden,row,
                   (size_t)config->hidden*sizeof(*row));
    }
    free(row);
    return 0;
}

static int qwen38_edge_select(void *engine_impl,
                              const ColiEdgeSelectRequest *request,
                              char *error,size_t error_size) {
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)engine_impl;
    Cfg *config=&engine->model.c;
    float *hidden=(float*)malloc((size_t)config->hidden*sizeof(*hidden));
    float *logits=(float*)malloc((size_t)config->vocab*sizeof(*logits));
    if(!hidden||!logits) {
        free(logits);free(hidden);
        return coli_edge_adapter_error(error,error_size,
                                       "out of memory running Qwen3.8 head");
    }
    const float *input=(const float*)request->input;
    for(uint32_t row=0;row<request->rows;row++) {
        if(request->should_cancel&&
           request->should_cancel(request->cancel_user_data)) {
            free(logits);free(hidden);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 Edge selection cancelled");
        }
        q38_gr_read(&engine->model,&engine->model.final_gr,
                    input+(size_t)row*config->hc_width,1,hidden,NULL);
        q38_weight_matmul(logits,hidden,&engine->model.lm_head,
                          1,config->hidden,config->vocab);
        if(coli_edge_argmax(logits,(uint32_t)config->vocab,
                            &request->token_ids[row],
                            request->scores?&request->scores[row]:NULL)) {
            free(logits);free(hidden);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 Edge head failed");
        }
    }
    free(logits);free(hidden);
    return 0;
}

static int qwen38_edge_logits(void *engine_impl,
                              const ColiEdgeLogitsRequest *request,
                              char *error,size_t error_size) {
    Qwen38EdgeEngine *engine=(Qwen38EdgeEngine*)engine_impl;
    Cfg *config=&engine->model.c;
    float *hidden=(float*)malloc((size_t)config->hidden*sizeof(*hidden));
    if(!hidden)
        return coli_edge_adapter_error(error,error_size,
                                       "out of memory running Qwen3.8 head");
    const float *input=(const float*)request->input;
    for(uint32_t row=0;row<request->rows;row++) {
        if(request->should_cancel&&
           request->should_cancel(request->cancel_user_data)) {
            free(hidden);
            return coli_edge_adapter_error(error,error_size,
                                           "Qwen3.8 Edge logits cancelled");
        }
        q38_gr_read(&engine->model,&engine->model.final_gr,
                    input+(size_t)row*config->hc_width,1,hidden,NULL);
        q38_weight_matmul(request->logits+(size_t)row*config->vocab,hidden,
                          &engine->model.lm_head,1,config->hidden,config->vocab);
    }
    free(hidden);
    return 0;
}

static const ColiEdgeAdapter qwen38_edge_adapter={
    .struct_size = sizeof(ColiEdgeAdapter),
    .abi_version = COLI_EDGE_ABI_VERSION,
    .engine_id = "qwen38",
    .engine_open = qwen38_edge_engine_open,
    .engine_destroy = qwen38_edge_engine_destroy,
    .tokenize = qwen38_edge_tokenize,
    .detokenize = qwen38_edge_detokenize,
    .embed = qwen38_edge_embed,
    .select = qwen38_edge_select,
    .logits = qwen38_edge_logits,
    .reserved_fn = {0}
};

int coli_qwen38_edge_adapter_register(void) {
    return coli_edge_adapter_register(&qwen38_edge_adapter);
}
#endif /* COLI_EDGE_ADAPTER */
