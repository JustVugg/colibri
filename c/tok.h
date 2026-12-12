/* Tokenizer GLM-5.2 in C puro (byte-level BPE stile cl100k / tiktoken).
 * Replica fedele di tokenizer.json:
 *   - model.type = BPE, ignore_merges=true, byte_fallback=false
 *   - pre_tokenizer: regex Split (pattern cl100k) + ByteLevel(add_prefix_space=false)
 *   - merges con rank = ordine nella lista; \p{L}/\p{N}/\s da tok_unicode.h
 *   - added_tokens (speciali e non) trattati come atomici in encode/decode
 * API:
 *   tok_load(&T, "tokenizer.json");
 *   int n = tok_encode(&T, text, len, out_ids, max);
 *   int m = tok_decode(&T, ids, n, out_buf, max);
 *   tok_free(&T);
 */
#ifndef TOK_H
#define TOK_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include "json.h"
#include "tok_unicode.h"
#include "tok_unicode_o200k.h"
#include "tok_unicode_deepseek.h"
/* A tokenizer.json normalizer of type NFC is applied only in an engine that
 * defines TOK_NFC before including this file (olmoe.c, mimo.c): the tables are
 * ~330 KB, and the other tok.h engines' tokenizers declare no NFC. */
#ifdef TOK_NFC
#include "qwen38_nfc.h"     /* q38_nfc_normalize */
#endif

/* ---------- hash map (chiavi binarie con lunghezza) ---------- */
typedef struct { const char *k; int klen; int v; int used; } ment;
typedef struct { ment *e; int cap; } hmap;
static uint64_t tk_fnv(const char *s, int n){ uint64_t h=1469598103934665603ULL;
    for(int i=0;i<n;i++){ h^=(unsigned char)s[i]; h*=1099511628211ULL; } return h; }
static void hm_init(hmap *m, int cap){ m->cap=cap; m->e=(ment*)calloc(cap,sizeof(ment)); }
static void hm_put(hmap *m, const char *k, int klen, int v){
    uint64_t h=tk_fnv(k,klen)&(m->cap-1);
    while(m->e[h].used){ if(m->e[h].klen==klen && !memcmp(m->e[h].k,k,klen)){ m->e[h].v=v; return; } h=(h+1)&(m->cap-1); }
    m->e[h].k=k; m->e[h].klen=klen; m->e[h].v=v; m->e[h].used=1;
}
static int hm_get(hmap *m, const char *k, int klen){
    uint64_t h=tk_fnv(k,klen)&(m->cap-1);
    while(m->e[h].used){ if(m->e[h].klen==klen && !memcmp(m->e[h].k,k,klen)) return m->e[h].v; h=(h+1)&(m->cap-1); }
    return -1;
}

typedef struct { char *str; int len; int id; } Special;
#define TOK_PCACHE_CAP 8192 /* 8192 * 80 B = 640 KiB (<< 16 MiB cap) */
typedef struct {
    uint64_t hash;
    uint8_t klen;   /* 1..32, 0 = empty */
    uint8_t ntok;   /* 0..8 */
    char key[32];
    int ids[8];
} TokPce;
typedef struct {
    hmap vocab;          /* stringa byte-level -> id */
    hmap merges;         /* "left\0right" -> rank */
    char **id2str; int *id_added; int n_ids;   /* id -> stringa; id_added=1 se added-token (output letterale) */
    int *id_special;                            /* 1 = added-token con "special":true nel tokenizer:
                                                 * token di CONTROLLO (<|user|>, <|assistant|>, <sop>, ...),
                                                 * mai contenuto legittimo di una risposta. Distinto da
                                                 * id_added, che copre anche <think>/<tool_call> ("special"
                                                 * false), i quali sono testo vero e vanno renderizzati. */
    Special *sp; int nsp;                       /* added tokens, ordinati per lunghezza decrescente */
    int sp_head[256]; int *sp_next;             /* T->sp indexed by first byte, in the same order */
    TokPce *pcache;                             /* a raw piece's id, cached (at most 640 KiB) */
    jval *json_root;                            /* owns borrowed vocab/special strings */
    uint32_t byte2cp[256]; int byte2cp_len[256]; char byte2str[256][3];
    int16_t cp2byte[1024];
    int o200k;           /* pre_tokenizer regex family: 0 = cl100k (GLM), 1 = o200k (Inkling) */
    int tekken;          /* 1 = Mistral's Tekken (tekken-num3, with o200k): no contractions on the
                          * letter runs, numbers in groups of three counted from their end */
    int kimi;            /* 1 = Kimi (K3) family: o200k rules + a leading \p{Han}-run rule,
                          * Han excluded from the letter classes, no '/' tail in the punct rule */
    int gpt2;            /* 1 = GPT-2 family (OLMoE / GPT-NeoX): a bare ByteLevel pre_tokenizer
                          * with use_regex and no Split, so HF applies the original GPT-2 pattern */
    int deepseek;        /* 1 = DeepSeek V4 / V4.1: three chained Splits (digit groups, CJK
                          * runs, then a regex of its own) -- not cl100k, see
                          * pretok_chunk_deepseek */
    int ndig1;           /* 1 = digits split one at a time: Qwen's \p{N} where cl100k has
                          * \p{N}{1,3}; the rest of the cl100k pretokenizer is the same */
    int rankbpe;         /* 1 = no merges list (tiktoken-derived vocab): merge the adjacent
                          * pair whose CONCATENATION has the lowest vocab id — exactly
                          * tiktoken's byte_pair_encode, no recovered merges to diverge */
    int nfc;             /* 1 = tokenizer.json's normalizer is {"type":"NFC"} (OLMoE, MiMo):
                          * with TOK_NFC, the text between added tokens is composed before
                          * pre-tokenizing */
    int spm;             /* 1 = SentencePiece-style BPE (Ergo): a Replace normalizer turns
                          * spaces into U+2581, no pre_tokenizer (a span between added
                          * tokens is ONE word), merges over UTF-8 characters, bytes the
                          * vocabulary lacks as <0xXX> tokens (byte_fallback); see tok_spm_* */
    int spm_unk;         /* spm without byte_fallback: the id of an unknown character */
    int spm_byte[256];   /* spm: the id of <0xXX>, -1 when absent */
    Special *spn; int nspn;   /* spm: the added tokens with "normalized": true, matched in the
                               * normalized text (the "▁▁" runs, newline and tab runs, tags);
                               * sp then holds only the normalized:false ones, matched raw */
} Tok;

/* ---------- UTF-8 ---------- */
static int u8_next(const unsigned char *s, int len, int i, uint32_t *cp){
    unsigned char c=s[i];
    if(c<0x80){ *cp=c; return 1; }
    if((c>>5)==0x6 && i+1<len){ *cp=((c&0x1F)<<6)|(s[i+1]&0x3F); return 2; }
    if((c>>4)==0xE && i+2<len){ *cp=((c&0x0F)<<12)|((s[i+1]&0x3F)<<6)|(s[i+2]&0x3F); return 3; }
    if((c>>3)==0x1E && i+3<len){ *cp=((c&0x07)<<18)|((s[i+1]&0x3F)<<12)|((s[i+2]&0x3F)<<6)|(s[i+3]&0x3F); return 4; }
    *cp=c; return 1;   /* byte invalido: trattato come singolo */
}
static int u8_put(char *o, uint32_t cp){
    if(cp<0x80){ o[0]=cp; return 1; }
    if(cp<0x800){ o[0]=0xC0|(cp>>6); o[1]=0x80|(cp&0x3F); return 2; }
    if(cp<0x10000){ o[0]=0xE0|(cp>>12); o[1]=0x80|((cp>>6)&0x3F); o[2]=0x80|(cp&0x3F); return 3; }
    o[0]=0xF0|(cp>>18); o[1]=0x80|((cp>>12)&0x3F); o[2]=0x80|((cp>>6)&0x3F); o[3]=0x80|(cp&0x3F); return 4;
}

/* ---------- mappa byte<->unicode di GPT-2/ByteLevel ---------- */
static void tk_build_bytemap(Tok *T){
    for(int i=0;i<1024;i++) T->cp2byte[i]=-1;
    int isdir[256]; memset(isdir,0,sizeof(isdir));
    for(int b=33;b<=126;b++) isdir[b]=1;
    for(int b=161;b<=172;b++) isdir[b]=1;
    for(int b=174;b<=255;b++) isdir[b]=1;
    int n=0;
    for(int b=0;b<256;b++){
        uint32_t cp = isdir[b] ? (uint32_t)b : (uint32_t)(256+n);
        if(!isdir[b]) n++;
        T->byte2cp[b]=cp;
        T->byte2cp_len[b]=u8_put(T->byte2str[b], cp);
        if(cp<1024) T->cp2byte[cp]=b;
    }
}

/* ---------- caricamento tokenizer.json ---------- */
static char *tk_read_file(const char *path, long *out_n){
    FILE *f=fopen(path,"rb"); if(!f){ perror(path); exit(1); }
    if(fseek(f,0,SEEK_END)!=0){ perror(path); exit(1); }
    long n=ftell(f);
    if(n<0){ perror(path); exit(1); }
    if(n>(1L<<30)){ fprintf(stderr,"%s: file too large (%ld bytes)\n",path,n); exit(1); }   /* sanity cap vs a hostile size */
    if(fseek(f,0,SEEK_SET)!=0){ perror(path); exit(1); }
    char *b=malloc((size_t)n+1); if(!b){ fprintf(stderr,"OOM reading %s (%ld bytes)\n",path,n); exit(1); }
    if(fread(b,1,(size_t)n,f)!=(size_t)n){ fprintf(stderr,"%s: short read\n",path); exit(1); }
    b[n]=0; fclose(f); if(out_n)*out_n=n; return b;
}
static int cmp_sp_len(const void *a, const void *b){ return ((const Special*)b)->len - ((const Special*)a)->len; }

static void hm_free(hmap *m, int free_keys){
    if(!m || !m->e) return;
    if(free_keys){
        for(int i=0;i<m->cap;i++)
            if(m->e[i].used) free((void *)m->e[i].k);
    }
    free(m->e);
    m->e=NULL; m->cap=0;
}

static void tok_free(Tok *T){
    if(!T) return;
    hm_free(&T->merges,1);
    hm_free(&T->vocab,0);
    free(T->sp);
    free(T->sp_next);
    free(T->pcache);
    free(T->spn);
    free(T->id2str);
    free(T->id_added);
    free(T->id_special);
    json_free(T->json_root);
    memset(T,0,sizeof(*T));
}

/* COLI_TOK_FAST=0: no piece cache and no fast scan for the added tokens; the same ids. Read once */
static inline int tok_fast_on(void){
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_TOK_FAST"); on = !(e && *e == '0'); }
    return on;
}

/* Validate the JSON number before converting it: casting an infinite or
 * out-of-range double to int is undefined, and fractional ids silently alias
 * a different token. The same bound applies to vocabulary and added tokens. */
static int tk_checked_id(const jval *value){
    if(!value || value->t!=J_NUM || !isfinite(value->num) ||
       value->num<0 || value->num>(1<<21) || value->num!=(double)(int)value->num){
        fprintf(stderr,"tokenizer.json: token id must be an integer between 0 and %d\n",1<<21);
        exit(1);
    }
    return (int)value->num;
}

static void tok_load(Tok *T, const char *path){
    memset(T,0,sizeof(*T));
    for(int i=0;i<256;i++) T->sp_head[i]=-1;
    tk_build_bytemap(T);
    long fn; char *buf=tk_read_file(path,&fn);
    jval *root=memchr(buf,0,(size_t)fn) ? NULL : json_parse_checked(buf);
    free(buf);
    if(!root){ fprintf(stderr,"tokenizer.json: malformed JSON\n"); exit(1); }
    jval *model=json_get(root,"model");
    jval *vocab=json_get(model,"vocab");
    jval *merges=json_get(model,"merges");
    jval *added=json_get(root,"added_tokens");
    if(!vocab || vocab->t!=J_OBJ){ fprintf(stderr,"tokenizer.json: model.vocab must be an object\n"); exit(1); }
    if(merges && merges->t!=J_ARR){ fprintf(stderr,"tokenizer.json: model.merges must be an array\n"); exit(1); }
    if(added && added->t!=J_ARR){ fprintf(stderr,"tokenizer.json: added_tokens must be an array\n"); exit(1); }
    if(!merges||merges->len==0){ T->rankbpe=1; merges=NULL; }

    /* id massimo per dimensionare id2str. Gli id vengono da un tokenizer.json di
     * mirror non fidato: un id NEGATIVO indicizzerebbe id2str[id] SOTTO l'allocazione
     * (OOB write) e un added_token privo di "id"/"content" darebbe NULL-deref. */
    int maxid=0;
    for(int i=0;i<vocab->len;i++){
        int id=tk_checked_id(vocab->kids[i]);
        if(id>maxid)maxid=id; }
    if(added) for(int i=0;i<added->len;i++){
        jval *ji=json_get(added->kids[i],"id");
        int id=tk_checked_id(ji);
        if(id>maxid)maxid=id; }
    /* an id near INT_MAX would overflow n_ids=maxid+1 (UB) and calloc multi-GB */
    if(maxid > (1<<21)){ fprintf(stderr,"tokenizer.json: implausible max vocab id %d\n",maxid); exit(1); }
    T->n_ids=maxid+1;
    T->id2str=calloc(T->n_ids,sizeof(char*));
    T->id_added=calloc(T->n_ids,sizeof(int));
    T->id_special=calloc(T->n_ids,sizeof(int));
    if(!T->id2str||!T->id_added||!T->id_special){ fprintf(stderr,"tokenizer.json: OOM sizing %d ids\n",T->n_ids); exit(1); }

    /* vocab: stringa -> id  (capacita' potenza di 2, ~2-3x) */
    int vc=1; while(vc < vocab->len*2) vc<<=1;
    hm_init(&T->vocab, vc);
    for(int i=0;i<vocab->len;i++){
        const char *k=vocab->keys[i]; int id=(int)vocab->kids[i]->num;
        hm_put(&T->vocab, k, (int)strlen(k), id);
        T->id2str[id]=(char*)k;
    }
    /* merges: pair arrays and "left right" strings both become
     * "left\0right" -> rank=i. */
    int mc=1; while(merges && mc < merges->len*2) mc<<=1;
    hm_init(&T->merges, mc);
    if(merges) for(int i=0;i<merges->len;i++){
        jval *pr=merges->kids[i];
        const char *l=NULL, *r=NULL; int ll=0, rl=0;
        if(pr && pr->t==J_ARR && pr->len==2 && pr->kids[0] && pr->kids[1] &&
           pr->kids[0]->t==J_STR && pr->kids[1]->t==J_STR){
            l=pr->kids[0]->str; r=pr->kids[1]->str;
            ll=(int)strlen(l); rl=(int)strlen(r);
        }else if(pr && pr->t==J_STR && pr->str){
            const char *separator=strchr(pr->str,' ');
            if(!separator || separator==pr->str || !separator[1]){
                fprintf(stderr,"tokenizer.json: malformed merge entry %d\n",i); exit(1); }
            l=pr->str; ll=(int)(separator-l); r=separator+1; rl=(int)strlen(r);
        }else{
            fprintf(stderr,"tokenizer.json: malformed merge entry %d\n",i); exit(1); }
        char *key=malloc(ll+1+rl); memcpy(key,l,ll); key[ll]=0; memcpy(key+ll+1,r,rl);
        hm_put(&T->merges, key, ll+1+rl, i);
    }
    /* added tokens (speciali e non): atomici, output letterale */
    if(added){
        T->nsp=added->len; T->sp=calloc(T->nsp,sizeof(Special));
        for(int i=0;i<added->len;i++){
            jval *a=added->kids[i];
            jval *jc=json_get(a,"content"), *ji=json_get(a,"id");
            if(!jc||jc->t!=J_STR||!jc->str||!ji||ji->t!=J_NUM){ fprintf(stderr,"tokenizer.json: malformed added_token\n"); exit(1); }
            char *content=jc->str; int id=(int)ji->num;
            if(id<0||id>maxid){ fprintf(stderr,"tokenizer.json: added id %d out of range\n",id); exit(1); }
            T->sp[i].str=content; T->sp[i].len=(int)strlen(content); T->sp[i].id=id;
            T->id2str[id]=content; T->id_added[id]=1;
            jval *sf=json_get(a,"special");                 /* "special": true/false */
            if(sf && sf->t==J_BOOL && sf->boolean) T->id_special[id]=1;
        }
        qsort(T->sp,T->nsp,sizeof(Special),cmp_sp_len);   /* match piu' lungo per primo */
    }
    /* pre_tokenizer family: the o200k Split regex is recognizable by its
     * case-category classes (\p{Lu}...) which cl100k does not use */
    jval *pt=json_get(root,"pre_tokenizer");
    if(pt){
        /* No Split at all, just ByteLevel with use_regex (the default): HF runs
         * the original GPT-2 regex, not cl100k. OLMoE's tokenizer.json is this. */
        jval *pty=json_get(pt,"type");
        if(pty && pty->t==J_STR && pty->str && !strcmp(pty->str,"ByteLevel")){
            jval *ur=json_get(pt,"use_regex");
            if(!ur || (ur->t==J_BOOL && ur->boolean)) T->gpt2=1;
        }
        jval *ps=json_get(pt,"pretokenizers");
        if(ps&&ps->t==J_ARR) for(int i=0;i<ps->len;i++){
            jval *pat=json_get(ps->kids[i],"pattern");
            jval *rx=pat?json_get(pat,"Regex"):NULL;
            if(rx&&rx->t==J_STR&&strstr(rx->str,"\\p{Lu}")) T->o200k=1;
            if(rx&&rx->t==J_STR&&strstr(rx->str,"\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))")) T->tekken=1;
            if(rx&&rx->t==J_STR&&strstr(rx->str,"\\p{Han}")) T->kimi=1;
            if(rx&&rx->t==J_STR&&strstr(rx->str,"|\\p{N}|")) T->ndig1=1;
            /* DeepSeek's third Split: ASCII punctuation takes the ASCII letters after
             * it, and marks join letter runs -- no other family writes either */
            if(rx&&rx->t==J_STR&&strstr(rx->str,"][A-Za-z]+|")&&strstr(rx->str,"[\\p{L}\\p{M}]+"))
                T->deepseek=1;
        }
    }
    /* normalizer: HF applies it to the text between added tokens before the
     * pre_tokenizer sees it. NFC alone is what OLMoE and MiMo declare (as laya.c
     * reads it); any other normalizer is left as before. Applied under TOK_NFC. */
    jval *nz=json_get(root,"normalizer");
    if(nz && nz->t==J_OBJ){
        jval *nty=json_get(nz,"type");
        if(nty && nty->t==J_STR && nty->str && !strcmp(nty->str,"NFC")) T->nfc=1;
        /* SentencePiece-style BPE (Ergo, Gemma's family): Replace(" " -> U+2581), no
         * pre_tokenizer, merges over characters, byte_fallback */
        jval *pat=json_get(nz,"pattern"), *cont=json_get(nz,"content");
        jval *pstr=pat?json_get(pat,"String"):NULL;
        if(nty && nty->t==J_STR && !strcmp(nty->str,"Replace") && pstr && pstr->t==J_STR && !strcmp(pstr->str," ") &&
           cont && cont->t==J_STR && !strcmp(cont->str,"\xe2\x96\x81") && (!pt || pt->t==J_NULL) && !T->rankbpe) T->spm=1;
    }
    if(T->spm){
        jval *bf=json_get(model,"byte_fallback");
        int fallback = bf && bf->t==J_BOOL && bf->boolean;
        for(int b=0;b<256;b++){
            char name[8]; snprintf(name,sizeof name,"<0x%02X>",b);
            T->spm_byte[b]=fallback ? hm_get(&T->vocab,name,6) : -1;
        }
        jval *unk=json_get(model,"unk_token");
        T->spm_unk = unk && unk->t==J_STR ? hm_get(&T->vocab,unk->str,(int)strlen(unk->str)) : -1;
        if(T->spm_unk<0 && unk && unk->t==J_STR)
            for(int i=0;i<T->nsp;i++) if(!strcmp(T->sp[i].str,unk->str)) T->spm_unk=T->sp[i].id;
        /* the added tokens split in two: normalized:false matched on the raw text,
         * normalized:true on the text after the normalizer (HF's AddedVocabulary) */
        if(added && T->nsp){
            Special *raw=calloc((size_t)T->nsp,sizeof(Special)), *nrm=calloc((size_t)T->nsp,sizeof(Special));
            int nr=0, nn=0;
            for(int i=0;i<added->len;i++){
                jval *a=added->kids[i], *jn=json_get(a,"normalized");
                const char *content=json_get(a,"content")->str;
                int id=(int)json_get(a,"id")->num;
                Special sp={(char*)content,(int)strlen(content),id};
                if(jn && jn->t==J_BOOL && jn->boolean) nrm[nn++]=sp; else raw[nr++]=sp;
            }
            free(T->sp);
            qsort(raw,nr,sizeof(Special),cmp_sp_len); qsort(nrm,nn,sizeof(Special),cmp_sp_len);
            T->sp=raw; T->nsp=nr; T->spn=nrm; T->nspn=nn;
        }
    }
    /* T->sp indexed by first byte, after spm's split has left T->sp the raw added tokens only */
    if(T->nsp>0){
        T->sp_next=(int*)malloc((size_t)T->nsp*sizeof(int));
        if(!T->sp_next){ fprintf(stderr,"tokenizer.json: OOM sizing sp_next\n"); exit(1); }
        for(int k=T->nsp-1;k>=0;k--){
            if(T->sp[k].len>0){
                unsigned char fb=(unsigned char)T->sp[k].str[0];
                T->sp_next[k]=T->sp_head[fb];
                T->sp_head[fb]=k;
            }else{
                T->sp_next[k]=-1;
            }
        }
    }
    T->json_root=root;
}

/* ---------- BPE su un pezzo: byte grezzi [a,b) -> id appesi a out ---------- */
static void bpe_piece(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a;
    int fast=tok_fast_on();
    TokPce *pc_ent=NULL;
    uint64_t pc_h=0;
    if(fast && nb>=1 && nb<=32){
        if(!T->pcache) T->pcache=(TokPce*)calloc(TOK_PCACHE_CAP,sizeof(TokPce));
        if(T->pcache){
            pc_h=tk_fnv((const char*)(p+a),nb);
            pc_ent=&T->pcache[pc_h&(TOK_PCACHE_CAP-1)];
            if(pc_ent->klen==(uint8_t)nb && pc_ent->hash==pc_h && !memcmp(pc_ent->key,p+a,(size_t)nb)){
                for(int i=0;i<(int)pc_ent->ntok && *no<max;i++) out[(*no)++]=pc_ent->ids[i];
                return;
            }
        }
    }
    /* stringa byte-level (concatenazione di byte2str): <=2 byte per byte di input */
    char s_stk[257];
    char *s=(fast && nb<=128) ? s_stk : (char*)malloc((size_t)(2*nb+1));
    int sl=0;
    for(int i=a;i<b;i++){ int bb=p[i]; memcpy(s+sl,T->byte2str[bb],T->byte2cp_len[bb]); sl+=T->byte2cp_len[bb]; }
    s[sl]=0;
    /* ignore_merges: se l'intero pezzo e' un token, emettilo diretto */
    int whole=hm_get(&T->vocab,s,sl);
    if(whole>=0){
        if(*no<max) out[(*no)++]=whole;
        if(pc_ent){
            pc_ent->hash=pc_h; pc_ent->klen=(uint8_t)nb; pc_ent->ntok=1;
            memcpy(pc_ent->key,p+a,(size_t)nb); pc_ent->ids[0]=whole;
        }
        if(s!=s_stk) free(s);
        return;
    }
    /* simboli iniziali = codepoint della stringa byte-level */
    int soff_stk[257], slen_stk[257];
    char kbuf_stk[514];
    int *soff=(fast && sl<=256) ? soff_stk : (int*)malloc((size_t)(sl+1)*sizeof(int));
    int *slen=(fast && sl<=256) ? slen_stk : (int*)malloc((size_t)(sl+1)*sizeof(int));
    int ns=0;
    for(int i=0;i<sl;){ uint32_t cp; int k=u8_next((const unsigned char*)s,sl,i,&cp);
        soff[ns]=i; slen[ns]=k; ns++; i+=k; }
    char *kbuf=(fast && sl<=256) ? kbuf_stk : (char*)malloc((size_t)(2*sl+2));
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
    int cids[8], nc=0, can_cache=(pc_ent!=NULL);
    for(int i=0;i<ns;i++){
        int id=hm_get(&T->vocab,s+soff[i],slen[i]);
        if(id>=0){
            if(*no<max) out[(*no)++]=id;
            if(can_cache){ if(nc<8) cids[nc++]=id; else can_cache=0; }
        }
    }
    if(can_cache){
        pc_ent->hash=pc_h; pc_ent->klen=(uint8_t)nb; pc_ent->ntok=(uint8_t)nc;
        memcpy(pc_ent->key,p+a,(size_t)nb);
        for(int i=0;i<nc;i++) pc_ent->ids[i]=cids[i];
    }
    if(s!=s_stk) free(s);
    if(soff!=soff_stk) free(soff);
    if(slen!=slen_stk) free(slen);
    if(kbuf!=kbuf_stk) free(kbuf);
}

/* ---------- pre-tokenizer regex (pattern cl100k) su una porzione di testo ----------
 * Decodifica i codepoint, applica le alternative IN ORDINE, e per ogni pezzo chiama bpe_piece. */
static void pretok_chunk(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((nb+1)*sizeof(uint32_t)); int *off=malloc((nb+2)*sizeof(int)); int n=0;
    for(int i=a;i<b;){ uint32_t c; int k=u8_next(p,b,i,&c); off[n]=i; cp[n]=c; n++; i+=k; }
    off[n]=b;
    #define ISNL(c) ((c)=='\r'||(c)=='\n')
    #define LOW(c) (((c)>='A'&&(c)<='Z')?((c)+32):(c))
    int i=0;
    while(i<n){
        int start=i; uint32_t c=cp[i];
        /* 1) (?i:'s|'t|'re|'ve|'m|'ll|'d) */
        if(c=='\'' && i+1<n){
            uint32_t d=LOW(cp[i+1]);
            if(i+2<n){ uint32_t d2=LOW(cp[i+2]);
                if((d=='r'&&d2=='e')||(d=='v'&&d2=='e')||(d=='l'&&d2=='l')){ i+=3; bpe_piece(T,p,off[start],off[i],out,no,max); continue; } }
            if(d=='s'||d=='t'||d=='m'||d=='d'){ i+=2; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        /* 2) [^\r\n\p{L}\p{N}]? \p{L}+ */
        {
            int j=i;
            if(!is_L(c) && !ISNL(c) && !is_N(c)){ if(j+1<n && is_L(cp[j+1])) j++; else j=-1; }
            if(j>=0){
                if(is_L(cp[j])){ while(j<n && is_L(cp[j])) j++; i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
            }
        }
        /* 3) \p{N}{1,3}, or \p{N} alone for Qwen (ndig1) */
        if(is_N(c)){ int j=i,k=0,kmax=T->ndig1?1:3; while(j<n && is_N(cp[j]) && k<kmax){ j++; k++; } i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        /* 4) ' ?[^\s\p{L}\p{N}]+[\r\n]*' */
        {
            int j=i;
            if(c==' ' && j+1<n && !is_S(cp[j+1]) && !is_L(cp[j+1]) && !is_N(cp[j+1])) j++;
            if(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])){
                while(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])) j++;
                while(j<n && ISNL(cp[j])) j++;
                i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        /* 5) \s*[\r\n]+  -> run di whitespace fino all'ultimo newline contiguo */
        {
            int r=i; while(r<n && is_S(cp[r])) r++;
            if(r>i){ int last=-1; for(int j=i;j<r;j++) if(ISNL(cp[j])) last=j;
                if(last>=0){ i=last+1; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
                /* 6) \s+(?!\S): se seguito da non-spazio lascia l'ultimo ws, altrimenti prendi tutto */
                int end = (r<n) ? r-1 : r;
                if(end<=i) end=i+1;                 /* \s+ minimo 1 (fallback alt 7) */
                i=end; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        i++;  /* salvagente: non dovrebbe accadere */
        bpe_piece(T,p,off[start],off[i],out,no,max);
    }
    #undef ISNL
    #undef LOW
    free(cp); free(off);
}

/* ---------- pre-tokenizer o200k (Inkling / GPT-4o family) ----------
 * Split regex:
 *   A: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   B: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   C: \p{N}{1,3}   D: ' ?[^\s\p{L}\p{N}]+[\r\n/]*'   E: \s*[\r\n]+   F: \s+(?!\S)   G: \s+
 * S1 = Lu|Lt|Lm|Lo|M, S2 = Ll|Lm|Lo|M. The letter matcher below replays the
 * regex engine's backtracking order exactly: A with greedy optional prefix and
 * maximally-greedy S1* given back until S2+ can take >=1 char, then B. */
#define O2_S1(c) (is_U(c)||is_X(c))
#define O2_S2(c) (is_X(c)||(is_L(c)&&!is_U(c)))
static uint32_t o2_low(uint32_t c){ return (c>='A'&&c<='Z')?c+32:c; }
static int o2_contraction(const uint32_t *cp, int n, int k){
    if(k<n && cp[k]=='\'' && k+1<n){
        uint32_t d=o2_low(cp[k+1]);
        if(k+2<n){ uint32_t e=o2_low(cp[k+2]);
            if((d=='r'&&e=='e')||(d=='v'&&e=='e')||(d=='l'&&e=='l')) return k+3; }
        if(d=='s'||d=='t'||d=='m'||d=='d') return k+2;
    }
    return k;
}
/* end (cp index) of branch A|B match at i, or -1; contr 0: Tekken's, no contraction suffix */
static int o2_letters_c(const uint32_t *cp, int n, int i, int contr);
static int o2_letters(const uint32_t *cp, int n, int i){ return o2_letters_c(cp,n,i,1); }
static int o2_letters_c(const uint32_t *cp, int n, int i, int contr){
    /* branch A, prefix greedy (taken first), then without prefix */
    for(int pfx=1; pfx>=0; pfx--){
        int j0=i;
        if(pfx){
            uint32_t c=cp[i];
            if(c=='\r'||c=='\n'||is_L(c)||is_N(c)||i+1>=n) continue;
            j0=i+1;
        }
        int m1=j0; while(m1<n && O2_S1(cp[m1])) m1++;
        for(int s=m1; s>=j0; s--){
            if(s<n && O2_S2(cp[s])){
                int k=s+1; while(k<n && O2_S2(cp[k])) k++;
                return contr ? o2_contraction(cp,n,k) : k;
            }
        }
    }
    /* branch B */
    for(int pfx=1; pfx>=0; pfx--){
        int j0=i;
        if(pfx){
            uint32_t c=cp[i];
            if(c=='\r'||c=='\n'||is_L(c)||is_N(c)||i+1>=n) continue;
            j0=i+1;
        }
        int m1=j0; while(m1<n && O2_S1(cp[m1])) m1++;
        if(m1>j0){
            int k=m1; while(k<n && O2_S2(cp[k])) k++;
            return contr ? o2_contraction(cp,n,k) : k;
        }
    }
    return -1;
}

static void pretok_chunk_o200k(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((nb+1)*sizeof(uint32_t)); int *off=malloc((nb+2)*sizeof(int)); int n=0;
    for(int i=a;i<b;){ uint32_t c; int k=u8_next(p,b,i,&c); off[n]=i; cp[n]=c; n++; i+=k; }
    off[n]=b;
    #define ISNL(c) ((c)=='\r'||(c)=='\n')
    int i=0;
    while(i<n){
        int start=i; uint32_t c=cp[i];
        /* A|B: letter runs with case-aware split + optional contraction */
        {
            int e=o2_letters_c(cp,n,i,!T->tekken);
            if(e>i){ i=e; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        /* C: \p{N}{1,3}; Tekken's \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the run's first group takes
         * what a multiple of three leaves, the rest go by three */
        if(is_N(c) && T->tekken){ int r=0; while(i+r<n && is_N(cp[i+r])) r++;
            int k=r%3 ? r%3 : 3; i+=k; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        if(is_N(c)){ int j=i,k=0; while(j<n && is_N(cp[j]) && k<3){ j++; k++; } i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        /* D: ' ?[^\s\p{L}\p{N}]+[\r\n/]*' */
        {
            int j=i;
            if(c==' ' && j+1<n && !is_S(cp[j+1]) && !is_L(cp[j+1]) && !is_N(cp[j+1])) j++;
            if(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])){
                while(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])) j++;
                while(j<n && (ISNL(cp[j]) || cp[j]=='/')) j++;
                i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        /* E: \s*[\r\n]+  F: \s+(?!\S)  G: \s+  (same as cl100k) */
        {
            int r=i; while(r<n && is_S(cp[r])) r++;
            if(r>i){ int last=-1; for(int j=i;j<r;j++) if(ISNL(cp[j])) last=j;
                if(last>=0){ i=last+1; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
                int end = (r<n) ? r-1 : r;
                if(end<=i) end=i+1;
                i=end; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        i++;
        bpe_piece(T,p,off[start],off[i],out,no,max);
    }
    #undef ISNL
    free(cp); free(off);
}

/* ---------- pre-tokenizer Kimi (K3 / tiktoken tokenization_kimi.py) ----------
 * Split regex (fancy-regex, with && class intersection):
 *   H: [\p{Han}]+
 *   A: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   B: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   C: \p{N}{1,3}   D: ' ?[^\s\p{L}\p{N}]+[\r\n]*'   E: \s*[\r\n]+   F: \s+(?!\S)   G: \s+
 * Identical to o200k except: Han runs are their own chunks, Han never joins a
 * letter run (it is \p{Lo}, so it must be masked out of S1/S2), and rule D has
 * no '/' in its newline tail. A Han codepoint can ONLY match rule H: it is
 * \p{L}, so it is excluded from the optional prefix, from rule D's
 * [^\s\p{L}\p{N}]+ and from \p{N} — on Han-free text this family therefore
 * tokenizes exactly like o200k minus the '/' tail. */
static int is_han(uint32_t c){
    /* Script=Han ranges (Unicode 15) */
    static const uint32_t r[][2]={
        {0x2E80,0x2E99},{0x2E9B,0x2EF3},{0x2F00,0x2FD5},{0x3005,0x3005},
        {0x3007,0x3007},{0x3021,0x3029},{0x3038,0x303B},{0x3400,0x4DBF},
        {0x4E00,0x9FFF},{0xF900,0xFA6D},{0xFA70,0xFAD9},{0x16FE2,0x16FE3},
        {0x16FF0,0x16FF1},{0x20000,0x2A6DF},{0x2A700,0x2B739},{0x2B740,0x2B81D},
        {0x2B820,0x2CEA1},{0x2CEB0,0x2EBE0},{0x2EBF0,0x2EE5D},{0x2F800,0x2FA1D},
        {0x30000,0x3134A},{0x31350,0x323AF}};
    if(c<0x2E80) return 0;
    int lo=0, hi=(int)(sizeof(r)/sizeof(r[0]))-1;
    while(lo<=hi){ int mid=(lo+hi)/2;
        if(c<r[mid][0]) hi=mid-1; else if(c>r[mid][1]) lo=mid+1; else return 1; }
    return 0;
}
#define KM_S1(c) ((is_U(c)||is_X(c)) && !is_han(c))
#define KM_S2(c) ((is_X(c)||(is_L(c)&&!is_U(c))) && !is_han(c))
/* end (cp index) of branch A|B match at i, or -1 — o2_letters with Han-masked classes */
static int km_letters(const uint32_t *cp, int n, int i){
    for(int pfx=1; pfx>=0; pfx--){
        int j0=i;
        if(pfx){
            uint32_t c=cp[i];
            if(c=='\r'||c=='\n'||is_L(c)||is_N(c)||i+1>=n) continue;
            j0=i+1;
        }
        int m1=j0; while(m1<n && KM_S1(cp[m1])) m1++;
        for(int s=m1; s>=j0; s--){
            if(s<n && KM_S2(cp[s])){
                int k=s+1; while(k<n && KM_S2(cp[k])) k++;
                return o2_contraction(cp,n,k);
            }
        }
    }
    for(int pfx=1; pfx>=0; pfx--){
        int j0=i;
        if(pfx){
            uint32_t c=cp[i];
            if(c=='\r'||c=='\n'||is_L(c)||is_N(c)||i+1>=n) continue;
            j0=i+1;
        }
        int m1=j0; while(m1<n && KM_S1(cp[m1])) m1++;
        if(m1>j0){
            int k=m1; while(k<n && KM_S2(cp[k])) k++;
            return o2_contraction(cp,n,k);
        }
    }
    return -1;
}

static void pretok_chunk_kimi(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((nb+1)*sizeof(uint32_t)); int *off=malloc((nb+2)*sizeof(int)); int n=0;
    for(int i=a;i<b;){ uint32_t c; int k=u8_next(p,b,i,&c); off[n]=i; cp[n]=c; n++; i+=k; }
    off[n]=b;
    #define ISNL(c) ((c)=='\r'||(c)=='\n')
    int i=0;
    while(i<n){
        int start=i; uint32_t c=cp[i];
        /* H: [\p{Han}]+ */
        if(is_han(c)){ int j=i; while(j<n && is_han(cp[j])) j++; i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        /* A|B: letter runs, Han excluded */
        {
            int e=km_letters(cp,n,i);
            if(e>i){ i=e; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        /* C: \p{N}{1,3} */
        if(is_N(c)){ int j=i,k=0; while(j<n && is_N(cp[j]) && k<3){ j++; k++; } i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        /* D: ' ?[^\s\p{L}\p{N}]+[\r\n]*'  (no '/' tail, unlike o200k) */
        {
            int j=i;
            if(c==' ' && j+1<n && !is_S(cp[j+1]) && !is_L(cp[j+1]) && !is_N(cp[j+1])) j++;
            if(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])){
                while(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])) j++;
                while(j<n && ISNL(cp[j])) j++;
                i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        /* E: \s*[\r\n]+  F: \s+(?!\S)  G: \s+ */
        {
            int r=i; while(r<n && is_S(cp[r])) r++;
            if(r>i){ int last=-1; for(int j=i;j<r;j++) if(ISNL(cp[j])) last=j;
                if(last>=0){ i=last+1; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
                int end = (r<n) ? r-1 : r;
                if(end<=i) end=i+1;
                i=end; bpe_piece(T,p,off[start],off[i],out,no,max); continue;
            }
        }
        i++;
        bpe_piece(T,p,off[start],off[i],out,no,max);
    }
    #undef ISNL
    free(cp); free(off);
}

/* ---------- pre-tokenizer GPT-2 (bare ByteLevel with use_regex: OLMoE, GPT-NeoX) ----------
 * The original GPT-2 pattern, which HF applies when the pre_tokenizer is a
 * ByteLevel with use_regex=true and no Split in front of it:
 *   's|'t|'re|'ve|'m|'ll|'d | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
 * It differs from cl100k in every rule: the contractions are case-sensitive,
 * letters and digits take ONE optional leading space (not any non-letter),
 * digit runs are unbounded, the punctuation run has no newline tail, and
 * there is no \s*[\r\n]+ rule. Measured on OLMoE against `tokenizers`:
 * 1560/1708 cases identical under the cl100k rules, every miss a " 4" /
 * " 20"-style number or a non-space prefix glued to a word. */
static void pretok_chunk_gpt2(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((nb+1)*sizeof(uint32_t)); int *off=malloc((nb+2)*sizeof(int)); int n=0;
    for(int i=a;i<b;){ uint32_t c; int k=u8_next(p,b,i,&c); off[n]=i; cp[n]=c; n++; i+=k; }
    off[n]=b;
    int i=0;
    while(i<n){
        int start=i; uint32_t c=cp[i];
        /* 1) 's|'t|'re|'ve|'m|'ll|'d  -- case-sensitive, unlike cl100k's (?i:) */
        if(c=='\'' && i+1<n){
            uint32_t d=cp[i+1];
            if(i+2<n){ uint32_t d2=cp[i+2];
                if((d=='r'&&d2=='e')||(d=='v'&&d2=='e')||(d=='l'&&d2=='l')){ i+=3; bpe_piece(T,p,off[start],off[i],out,no,max); continue; } }
            if(d=='s'||d=='t'||d=='m'||d=='d'){ i+=2; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        /* 2) ' ?\p{L}+'  3) ' ?\p{N}+'  4) ' ?[^\s\p{L}\p{N}]+' : one optional space, then a run of one class */
        {
            int j=i; if(c==' ' && j+1<n) j++;
            uint32_t d=cp[j];
            if(is_L(d)){ while(j<n && is_L(cp[j])) j++; i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
            if(is_N(d)){ while(j<n && is_N(cp[j])) j++; i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
            if(!is_S(d)){ while(j<n && !is_S(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])) j++; i=j; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        /* 5) \s+(?!\S): a run followed by a non-space keeps its last char for the
         * next piece (which takes it as its optional space); at the end of the
         * input the whole run. 6) \s+: a single whitespace before a non-space. */
        {
            int r=i; while(r<n && is_S(cp[r])) r++;
            if(r>i){ int end=(r<n)? r-1 : r; if(end<=i) end=i+1; i=end; bpe_piece(T,p,off[start],off[i],out,no,max); continue; }
        }
        i++;  /* unreachable: every codepoint is a letter, a digit, whitespace or none of them */
        bpe_piece(T,p,off[start],off[i],out,no,max);
    }
    free(cp); free(off);
}

/* ---------- pre-tokenizer DeepSeek V4 / V4.1 ----------
 * tokenizer.json chains three Splits, all "Isolated", each one applied to every piece the
 * one before produced, then a ByteLevel without its own regex:
 *   1. \p{N}{1,3}
 *   2. [一-龥぀-ゟ゠-ヿ]+
 *   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
 *      | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *      |  ?[\p{P}\p{S}]+[\r\n]*
 *      | \s*[\r\n]+ | \s+(?!\S) | \s+
 * Isolated keeps whatever a Split does not match as a piece of its own, so a digit group
 * never joins a letter and a CJK run never takes the space before it.
 * It is not cl100k, which this tokenizer used to be read as. There are no English
 * contractions: the apostrophe takes the ASCII letters after it, so "1956'da" is 195|6|'da
 * where cl100k made it 195|6|'d|a -- every Turkish suffix after an apostrophe that starts
 * with d, s, t or m came out as a split the model never saw (#1772). Marks join letter
 * runs, and the punctuation rule is \p{P}\p{S} instead of "neither space, letter nor
 * number". */
static int ds_ascii_punct(uint32_t c){
    return (c>=0x21&&c<=0x2F)||(c>=0x3A&&c<=0x40)||(c>=0x5B&&c<=0x60)||(c>=0x7B&&c<=0x7E);
}
static int ds_ascii_alpha(uint32_t c){ return (c>='A'&&c<='Z')||(c>='a'&&c<='z'); }
static int ds_cjk(uint32_t c){
    return (c>=0x4E00&&c<=0x9FA5)||(c>=0x3040&&c<=0x309F)||(c>=0x30A0&&c<=0x30FF);
}
static int ds_lm(uint32_t c){ return is_L(c)||is_Mk(c); }
static int ds_ps(uint32_t c){ return is_Pu(c)||is_Sy(c); }

/* The third Split at position i of the piece [i, e): the end of the match, -1 if none of
 * the alternatives matches here. Alternatives in order, as the regex engine tries them. */
static int ds_match(const uint32_t *cp, int i, int e){
    uint32_t c=cp[i];
    /* [ASCII punctuation][A-Za-z]+ */
    if(ds_ascii_punct(c) && i+1<e && ds_ascii_alpha(cp[i+1])){
        int j=i+1; while(j<e && ds_ascii_alpha(cp[j])) j++; return j;
    }
    /* [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ -- the optional prefix first, then without */
    if(c!='\r' && c!='\n' && !is_L(c) && !ds_ps(c) && i+1<e && ds_lm(cp[i+1])){
        int j=i+1; while(j<e && ds_lm(cp[j])) j++; return j;
    }
    if(ds_lm(c)){ int j=i; while(j<e && ds_lm(cp[j])) j++; return j; }
    /*  ?[\p{P}\p{S}]+[\r\n]* */
    {
        int j=-1;
        if(c==' ' && i+1<e && ds_ps(cp[i+1])) j=i+1;
        else if(ds_ps(c)) j=i;
        if(j>=0){
            while(j<e && ds_ps(cp[j])) j++;
            while(j<e && (cp[j]=='\r'||cp[j]=='\n')) j++;
            return j;
        }
    }
    /* \s*[\r\n]+ reaches the last newline of the whitespace run; \s+(?!\S) stops one short
     * of a following non-space, unless that leaves nothing; \s+ takes the run */
    {
        int r=i; while(r<e && is_S(cp[r])) r++;
        if(r>i){
            int last=-1;
            for(int j=i;j<r;j++) if(cp[j]=='\r'||cp[j]=='\n') last=j;
            if(last>=0) return last+1;
            return (r<e && r-1>i) ? r-1 : r;
        }
    }
    return -1;
}

/* The third Split over one piece: every match is a piece, and so is every run between
 * matches (Isolated). */
static void ds_split3(Tok *T, const unsigned char *p, const uint32_t *cp, const int *off,
                      int s, int e, int *out, int *no, int max){
    int i=s, pending=s;
    while(i<e){
        int j=ds_match(cp,i,e);
        if(j<0){ i++; continue; }
        if(pending<i) bpe_piece(T,p,off[pending],off[i],out,no,max);
        bpe_piece(T,p,off[i],off[j],out,no,max);
        i=pending=j;
    }
    if(pending<e) bpe_piece(T,p,off[pending],off[e],out,no,max);
}

/* The second Split: CJK runs apart from the rest, and both through the third. */
static void ds_split2(Tok *T, const unsigned char *p, const uint32_t *cp, const int *off,
                      int s, int e, int *out, int *no, int max){
    int i=s;
    while(i<e){
        int j=i, cjk=ds_cjk(cp[i]);
        while(j<e && ds_cjk(cp[j])==cjk) j++;
        ds_split3(T,p,cp,off,i,j,out,no,max);
        i=j;
    }
}

static void pretok_chunk_deepseek(Tok *T, const unsigned char *p, int a, int b, int *out, int *no, int max){
    int nb=b-a; if(nb<=0) return;
    uint32_t *cp=malloc((nb+1)*sizeof(uint32_t)); int *off=malloc((nb+2)*sizeof(int)); int n=0;
    for(int i=a;i<b;){ uint32_t c; int k=u8_next(p,b,i,&c); off[n]=i; cp[n]=c; n++; i+=k; }
    off[n]=b;
    /* the first Split: groups of up to three numbers, left to right, each its own piece */
    int i=0;
    while(i<n){
        int j=i;
        if(is_N(cp[i])){ while(j<n && is_N(cp[j]) && j-i<3) j++; }
        else { while(j<n && !is_N(cp[j])) j++; }
        ds_split2(T,p,cp,off,i,j,out,no,max);
        i=j;
    }
    free(cp); free(off);
}

/* ---------- SentencePiece-style BPE (T->spm): one normalized span, merges by a heap ----------
 * HF's BPE on a word: symbols are the characters (a character the vocabulary lacks becomes its
 * bytes' <0xXX> tokens, which never merge), and the pair of lowest rank merges first, the
 * leftmost on a tie, until no pair has a merge. With no pre_tokenizer the word is the whole span
 * between two added tokens, a long prompt's paragraph at once: a heap of candidate pairs with
 * lazy deletion keeps it O(n log n) where bpe_piece's rescan is O(n^2). */
typedef struct { int rank, left, right, len; } SpmCand;
static void spm_push(SpmCand *h, int *n, SpmCand c){
    int i=(*n)++; h[i]=c;
    while(i>0){ int p=(i-1)/2;
        if(h[p].rank<h[i].rank || (h[p].rank==h[i].rank && h[p].left<=h[i].left)) break;
        SpmCand t=h[p]; h[p]=h[i]; h[i]=t; i=p; }
}
static SpmCand spm_pop(SpmCand *h, int *n){
    SpmCand top=h[0]; h[0]=h[--(*n)]; int i=0;
    for(;;){ int l=2*i+1, r=l+1, m=i;
        if(l<*n && (h[l].rank<h[m].rank || (h[l].rank==h[m].rank && h[l].left<h[m].left))) m=l;
        if(r<*n && (h[r].rank<h[m].rank || (h[r].rank==h[m].rank && h[r].left<h[m].left))) m=r;
        if(m==i) break; SpmCand t=h[m]; h[m]=h[i]; h[i]=t; i=m; }
    return top;
}
static void spm_word(Tok *T, const char *s, int n, int *out, int *no, int max){
    if(n<=0) return;
    int whole=hm_get(&T->vocab,s,n);   /* the whole span a token: HF looks it up first (its cache) */
    if(whole>=0){ if(*no<max) out[(*no)++]=whole; return; }
    int *off=malloc((size_t)(n+1)*sizeof(int)), *len=malloc((size_t)(n+1)*sizeof(int));
    int *nx=malloc((size_t)(n+1)*sizeof(int)), *pv=malloc((size_t)(n+1)*sizeof(int)), *bid=malloc((size_t)(n+1)*sizeof(int));
    SpmCand *h=malloc((size_t)(n+1)*2*sizeof(SpmCand)*2); int nh=0, ns=0;
    char *kb=malloc((size_t)n+2);
    if(!off||!len||!nx||!pv||!bid||!h||!kb){ fprintf(stderr,"tok: OOM in spm_word\n"); exit(1); }
    for(int i=0;i<n;){
        uint32_t cp; int k=u8_next((const unsigned char*)s,n,i,&cp);
        if(hm_get(&T->vocab,s+i,k)>=0){ off[ns]=i; len[ns]=k; bid[ns]=-1; ns++; }
        else {   /* byte fallback: one symbol a byte, never merged */
            int all=1; for(int b=0;b<k;b++) all &= T->spm_byte[(unsigned char)s[i+b]]>=0;
            if(all) for(int b=0;b<k;b++){ off[ns]=i+b; len[ns]=1; bid[ns]=T->spm_byte[(unsigned char)s[i+b]]; ns++; }
            else { off[ns]=i; len[ns]=k; bid[ns]=T->spm_unk>=0 ? T->spm_unk : -2; ns++; }
        }
        i+=k;
    }
    for(int i=0;i<ns;i++){ nx[i]=i+1<ns?i+1:-1; pv[i]=i-1; }
    #define SPM_RANK(a,b) (bid[a]!=-1||bid[b]!=-1 ? -1 : \
        (memcpy(kb,s+off[a],(size_t)len[a]), kb[len[a]]=0, memcpy(kb+len[a]+1,s+off[b],(size_t)len[b]), \
         hm_get(&T->merges,kb,len[a]+1+len[b])))
    for(int i=0;i+1<ns;i++){ int r=SPM_RANK(i,i+1); if(r>=0) spm_push(h,&nh,(SpmCand){r,i,i+1,len[i]+len[i+1]}); }
    while(nh>0){
        SpmCand c=spm_pop(h,&nh);
        if(len[c.left]<=0 || nx[c.left]!=c.right || len[c.left]+len[c.right]!=c.len) continue;   /* stale */
        len[c.left]+=len[c.right]; len[c.right]=0;
        nx[c.left]=nx[c.right]; if(nx[c.right]>=0) pv[nx[c.right]]=c.left;
        int a=pv[c.left], b=nx[c.left];
        if(a>=0){ int r=SPM_RANK(a,c.left); if(r>=0) spm_push(h,&nh,(SpmCand){r,a,c.left,len[a]+len[c.left]}); }
        if(b>=0){ int r=SPM_RANK(c.left,b); if(r>=0) spm_push(h,&nh,(SpmCand){r,c.left,b,len[c.left]+len[b]}); }
    }
    #undef SPM_RANK
    for(int i=0;i>=0 && i<ns;i=nx[i]){
        int id = bid[i]==-1 ? hm_get(&T->vocab,s+off[i],len[i]) : bid[i];
        if(id>=0 && *no<max) out[(*no)++]=id;
    }
    free(off); free(len); free(nx); free(pv); free(bid); free(h); free(kb);
}
/* a span between two raw added tokens: spaces to U+2581, then the normalized added tokens
 * (leftmost, longest) and the words between them */
static void spm_span(Tok *T, const char *text, int a, int b, int *out, int *no, int max){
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

/* ---------- encode: testo -> id (split sugli added token, poi pretok+BPE) ---------- */
static int tok_encode(Tok *T, const char *text, int len, int *out, int max){
    const unsigned char *p=(const unsigned char*)text; int no=0; int i=0;
    int fast=tok_fast_on();
    while(i<len){
        /* prossima occorrenza di un added-token a partire da >= i (match piu' lungo) */
        int hitpos=-1, hitlen=0, hitid=-1;
        if(fast && T->nsp>0){
            for(int j=i;j<len && hitpos<0;j++){
                for(int k=T->sp_head[p[j]];k>=0;k=T->sp_next[k]){
                    int sl=T->sp[k].len;
                    if(j+sl<=len && !memcmp(p+j,T->sp[k].str,sl)){ hitpos=j; hitlen=sl; hitid=T->sp[k].id; break; }
                }
            }
        }else if(!fast){
            for(int j=i;j<len && hitpos<0;j++){
                for(int k=0;k<T->nsp;k++){
                    int sl=T->sp[k].len;
                    if(sl>0 && j+sl<=len && !memcmp(p+j,T->sp[k].str,sl)){ hitpos=j; hitlen=sl; hitid=T->sp[k].id; break; }
                }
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
            if(T->spm)        spm_span(T,(const char*)s,a,b,out,&no,max);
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

/* id di un added-token dato il suo contenuto (es. "<|endoftext|>"); -1 se assente */
static int tok_id_of(Tok *T, const char *content){
    for(int i=0;i<T->nsp;i++) if(!strcmp(T->sp[i].str,content)) return T->sp[i].id;
    for(int i=0;i<T->nspn;i++) if(!strcmp(T->spn[i].str,content)) return T->spn[i].id;
    return -1;
}

/* ---------- decode: id -> testo (byte-level inverso; added token letterali) ---------- */
static int tok_decode(Tok *T, const int *ids, int n, char *out, int max){
    int o=0;
    for(int i=0;i<n;i++){
        int id=ids[i]; if(id<0||id>=T->n_ids||!T->id2str[id]) continue;
        const char *s=T->id2str[id];
        if(T->spm){   /* the decoder chain: U+2581 back to a space, <0xXX> to its byte, fused */
            int l=(int)strlen(s), hex=-1;
            if(l==6 && s[0]=='<' && s[1]=='0' && s[2]=='x' && s[5]=='>'){
                char *e; long v=strtol(s+3,&e,16); if(e==s+5) hex=(int)v; }
            if(hex>=0){ if(o<max) out[o++]=(char)hex; continue; }
            for(int j=0;j<l && o<max;){
                if(j+2<l && (unsigned char)s[j]==0xE2 && (unsigned char)s[j+1]==0x96 && (unsigned char)s[j+2]==0x81){ out[o++]=' '; j+=3; }
                else out[o++]=s[j++];
            }
            continue;
        }
        if(T->id_added[id]){ int l=(int)strlen(s); for(int j=0;j<l && o<max;j++) out[o++]=s[j]; continue; }
        int sl=(int)strlen(s);
        for(int j=0;j<sl;){ uint32_t c; int k=u8_next((const unsigned char*)s,sl,j,&c); j+=k;
            if(c<1024 && T->cp2byte[c]>=0 && o<max) out[o++]=(char)(unsigned char)T->cp2byte[c]; }
    }
    if(o<max) out[o]=0;
    return o;
}

#endif
