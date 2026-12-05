/* qwen38's trunk on the CPU as int8 rows met by an int8 activation in the
 * integer kernel (idot.h), and the vector FP8 kernel for the routed experts.
 *
 * Pinned, with no model:
 *  - the int8 trunk is the default; Q38_TRUNK_CPU_INT8=0 is the only way off;
 *  - a BF16 matrix quantized as the loader does answers q38_weight_matmul from
 *    its int8 rows within what an int8 row and an int8 activation allow, for one
 *    row (decode) and for a batch (prefill), and keeps answering after the BF16
 *    copy is released, with the same bytes;
 *  - the vector FP8 kernel agrees with quant.h's table kernel to float
 *    summation order on a matrix with a partial last block and an odd number of
 *    rows, for one row and for a batch, and Q38_FP8_KERNEL=scalar routes the
 *    dispatch to the table kernel byte for byte. */
#define _GNU_SOURCE
#define QWEN38_NO_MAIN
#include "../qwen38.c"
#include "../compat.h"   /* setenv/unsetenv: MinGW has neither */

static int fails;
static void ck(int ok,const char *what){ if(ok){printf("  ok   %s\n",what);return;} printf("  FAIL %s\n",what); fails++; }

static unsigned g_seed=777;
static float rnd(void){ g_seed=g_seed*1103515245u+12345u; return ((g_seed>>8)&0xFFFF)/32768.f-1.f; }
static double rel_gap(const float *a,const float *b,int n){
    double worst=0,scale=1e-6;
    for(int i=0;i<n;i++){ double d=fabs((double)a[i]-b[i]); if(d>worst)worst=d; if(fabs((double)b[i])>scale)scale=fabs((double)b[i]); }
    return worst/scale;
}
static uint16_t f32_to_bf16(float f){ uint32_t u; memcpy(&u,&f,4); return (uint16_t)(u>>16); }

int main(void){
    printf("the flag\n");
    unsetenv("Q38_TRUNK_CPU_INT8");
    ck(q38_trunk_cpu_int8_wanted()==1,"int8 trunk on by default");
    setenv("Q38_TRUNK_CPU_INT8","0",1);
    ck(q38_trunk_cpu_int8_wanted()==0,"Q38_TRUNK_CPU_INT8=0 keeps BF16");
    setenv("Q38_TRUNK_CPU_INT8","1",1);
    ck(q38_trunk_cpu_int8_wanted()==1,"=1 still means on");
    unsetenv("Q38_TRUNK_CPU_INT8");

    printf("the int8 trunk\n");
    {
        enum { I=320, O=96, S=5 };
        Q38Weight w={0}; q38_weight_reserve(&w,Q38_WEIGHT_BF16,O,I);
        uint16_t *wb=(uint16_t*)w.data;
        for(int64_t k=0;k<(int64_t)O*I;k++)wb[k]=f32_to_bf16(rnd());
        float *x=malloc((size_t)S*I*sizeof(float)),*ref=malloc((size_t)S*O*sizeof(float));
        float *y=malloc((size_t)S*O*sizeof(float)),*y2=malloc((size_t)S*O*sizeof(float));
        for(int64_t k=0;k<(int64_t)S*I;k++)x[k]=rnd()*2.f;
        q38_matmul_bf16(ref,x,wb,S,I,O);
        q38_weight_matmul(y,x,&w,S,I,O);
        ck(!memcmp(y,ref,(size_t)S*O*sizeof(float)),"without int8 rows the BF16 kernel answers, byte for byte");
        q38_trunk_quantize(&w,&w.q8,&w.q8sc);
        q38_weight_matmul(y,x,&w,S,I,O);
        ck(rel_gap(y,ref,S*O)<3e-2,"int8 rows x int8 activation within 3% of the BF16 reference, 5 rows");
        q38_weight_matmul(y2,x,&w,1,I,O);
        ck(rel_gap(y2,ref,O)<3e-2,"same for one row");
        /* the loader releases the BF16 copy once the rows exist */
        free(w.data); w.data=NULL; w.owns_data=0;
        q38_weight_matmul(y2,x,&w,S,I,O);
        ck(!memcmp(y,y2,(size_t)S*O*sizeof(float)),"after the BF16 copy is released the int8 rows answer with the same bytes");
#ifdef IDOT_R16
        {   /* the rows interleaved by 16 (the CPU-only default): the plain rows' bytes, decode and prompt */
            float *yp=malloc((size_t)S*O*sizeof(float)),*yr=malloc((size_t)S*O*sizeof(float));
            int8_t *packed=malloc((size_t)O*I),*plain=w.q8; int d=0;
            i8r16_pack(packed,plain,O,I);
            for(int s=1;s<=S;s++){
                w.q8=plain; w.q8r16=0; q38_weight_matmul(yp,x,&w,s,I,O);
                w.q8=packed; w.q8r16=1; q38_weight_matmul(yr,x,&w,s,I,O);
                d+=memcmp(yp,yr,(size_t)s*O*sizeof(float))!=0;
            }
            ck(d==0,"interleaved rows: the plain rows' bytes for 1 to 5 activation rows");
            w.q8=plain; w.q8r16=0; free(packed); free(yp); free(yr);
        }
#endif
        free(w.q8); free(w.q8sc); free(x); free(ref); free(y); free(y2);
    }

    printf("the int8 dot at each ISA level\n");
    {   /* integer sums: vpdpbusd (AVX-512 VNNI, AVX-VNNI) gives the AVX2 path's bytes, rows and groups */
        enum { I=328, O=96, S=5 };     /* I % 64 != 0: the scalar tails */
        int8_t *q=malloc((size_t)O*I),*xq=malloc((size_t)S*I),*packed=malloc((size_t)O*I);
        float *sc=malloc(O*sizeof(float)),*sx=malloc(S*sizeof(float));
        float *y0=malloc((size_t)S*O*sizeof(float)),*y1=malloc((size_t)S*O*sizeof(float));
        int32_t xsum[S];
        for(int64_t k=0;k<(int64_t)O*I;k++)q[k]=(int8_t)(rnd()*127.f);
        for(int64_t k=0;k<(int64_t)S*I;k++)xq[k]=(int8_t)(rnd()*127.f);
        for(int k=0;k<O;k++)sc[k]=0.01f+0.001f*k;
        for(int s=0;s<S;s++){ sx[s]=0.02f+0.003f*s; int32_t t=0; for(int i=0;i<I;i++)t+=xq[(int64_t)s*I+i]; xsum[s]=t; }
        static const char *const names[]={"","AVX2","AVX-VNNI","AVX-512 VNNI"};
        for(int isa=Q38_ISA_AVX2;isa<=Q38_ISA_AVX512;isa++){
            if(!q38_isa_has(isa)){ printf("  skip %s: not on this CPU\n",names[isa]); continue; }
            char what[96]; int d=0;
            for(int s=1;s<=S;s++){
                Q38QMM a={y0,xq,sx,NULL,q,sc,s,I,O,Q38_ISA_AVX2},b=a; b.y=y1; b.isa=isa;
                q38_idot_rows(&a,0,O); q38_idot_rows(&b,0,O);
                d+=memcmp(y0,y1,(size_t)s*O*sizeof(float))!=0;
            }
            snprintf(what,sizeof what,"%s rows: the AVX2 rows' bytes for 1 to 5 activation rows",names[isa]); ck(d==0,what);
#ifdef IDOT_R16
            i8r16_pack(packed,q,O,I); d=0;
            for(int s=1;s<=S;s++){
                Q38QMM a={y0,xq,sx,NULL,q,sc,s,I,O,Q38_ISA_AVX2},b={y1,xq,sx,xsum,packed,sc,s,I,O,isa};
                q38_idot_rows(&a,0,O); q38_r16_groups(&b,0,O/16);
                d+=memcmp(y0,y1,(size_t)s*O*sizeof(float))!=0;
            }
            snprintf(what,sizeof what,"%s interleaved groups: the AVX2 rows' bytes",names[isa]); ck(d==0,what);
#endif
        }
        free(q); free(xq); free(packed); free(sc); free(sx); free(y0); free(y1);
    }

    printf("the vector FP8 kernel\n");
    {
        enum { I=200, O=7, S=5 };          /* a partial last block, an odd row count */
        int nbo=(O+127)/128, nbi=(I+127)/128;
        uint8_t *q=malloc((size_t)O*I); float *sc=malloc((size_t)nbo*nbi*sizeof(float));
        for(int64_t k=0;k<(int64_t)O*I;k++){ unsigned b=(unsigned)((rnd()+1.f)*127.99f); if((b&0x7F)==0x7F)b&=0x7E; q[k]=(uint8_t)b; }
        for(int k=0;k<nbo*nbi;k++)sc[k]=0.5f+(rnd()+1.f)*0.75f;
        float *x=malloc((size_t)S*I*sizeof(float)),*ref=malloc((size_t)S*O*sizeof(float)),*y=malloc((size_t)S*O*sizeof(float));
        for(int64_t k=0;k<(int64_t)S*I;k++)x[k]=rnd();
        matmul_fp8(ref,x,q,sc,S,I,O);
        setenv("Q38_FP8_KERNEL","scalar",1);
        q38_matmul_fp8(y,x,q,sc,S,I,O);
        ck(!memcmp(y,ref,(size_t)S*O*sizeof(float)),"Q38_FP8_KERNEL=scalar: the table kernel, byte for byte");
#ifdef __AVX2__
        q38_matmul_fp8_vec(y,x,q,sc,S,I,O);
        ck(rel_gap(y,ref,S*O)<1e-5,"vector kernel within float summation order of the table kernel, 5 rows");
        q38_matmul_fp8_vec(y,x,q,sc,1,I,O);
        ck(rel_gap(y,ref,O)<1e-5,"same for one row (the fused decode-and-multiply path)");
        float one[O]; memcpy(one,y,sizeof one);
        q38_matmul_fp8_vec(y,x,q,sc,2,I,O);
        ck(!memcmp(one,y,sizeof one),"the first of two rows equals the one-row result to the byte");
#else
        printf("  skip vector kernel: not an AVX2 build\n");
#endif
        free(q); free(sc); free(x); free(ref); free(y);
    }
#ifdef __AVX2__
    printf("a row's bits whatever S is (an MTP verify replays decode steps)\n");
    {   /* odd widths (the scalar tails) and a 2048-wide expert row, two output blocks */
        static const int Is[]={7,131,2048};
        for(int t=0;t<3;t++){
            int I=Is[t],O=129,S=9,nbo=(O+127)/128,nbi=(I+127)/128,d=0;
            uint8_t *q=malloc((size_t)O*I); float *sc=malloc((size_t)nbo*nbi*sizeof(float));
            float *x=malloc((size_t)S*I*sizeof(float)),*yS=malloc((size_t)S*O*sizeof(float)),*y1=malloc((size_t)O*sizeof(float));
            for(int64_t k=0;k<(int64_t)O*I;k++){ unsigned b=(unsigned)((rnd()+1.f)*127.99f); if((b&0x7F)==0x7F)b&=0x7E; q[k]=(uint8_t)b; }
            for(int k=0;k<nbo*nbi;k++)sc[k]=0.5f+(rnd()+1.f)*0.75f;
            for(int64_t k=0;k<(int64_t)S*I;k++)x[k]=rnd();
            q38_matmul_fp8_vec(yS,x,q,sc,S,I,O);
            for(int r=0;r<S;r++){ q38_matmul_fp8_vec(y1,x+(int64_t)r*I,q,sc,1,I,O); d+=memcmp(y1,yS+(int64_t)r*O,(size_t)O*sizeof(float))!=0; }
            char what[96]; snprintf(what,sizeof what,"AVX2 FP8 kernel, I=%d: S=%d and S=1 give each row the same bytes",I,S);
            ck(d==0,what);
#ifdef Q38_FP8_512
            __builtin_cpu_init();   /* not q38_fp8_512_on: the scalar check above cached it off */
            if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512bw")&&
               __builtin_cpu_supports("avx512vl")&&__builtin_cpu_supports("avx512dq")){
                float *ref=malloc((size_t)S*O*sizeof(float));
                matmul_fp8(ref,x,q,sc,S,I,O);
                q38_matmul_fp8_512(yS,x,q,sc,S,I,O); d=0;
                snprintf(what,sizeof what,"AVX-512 FP8 kernel, I=%d: within float summation order of the table kernel",I);
                ck(rel_gap(yS,ref,S*O)<1e-5,what);
                for(int r=0;r<S;r++){ q38_matmul_fp8_512(y1,x+(int64_t)r*I,q,sc,1,I,O); d+=memcmp(y1,yS+(int64_t)r*O,(size_t)O*sizeof(float))!=0; }
                snprintf(what,sizeof what,"AVX-512 FP8 kernel, I=%d: S=%d and S=1 give each row the same bytes",I,S);
                ck(d==0,what);
                free(ref);
            } else printf("  skip AVX-512 FP8 kernel: not on this CPU\n");
#endif
            free(q); free(sc); free(x); free(yS); free(y1);
        }
        /* the F16C decode gives e4m3_decode8's float for every byte but the two NaNs,
         * which q38_fp8_nan_free sends to e4m3_decode8 */
        uint8_t all[256],nn[16]; int bad=0,nf=0;
        for(int k=0;k<256;k++)all[k]=(uint8_t)k;
        for(int k=0;k<256;k+=16){
            __m256 lo,hi; float a[16],b[16]; q38_e4m3_f16c16(all+k,&lo,&hi);
            _mm256_storeu_ps(a,lo); _mm256_storeu_ps(a+8,hi);
            _mm256_storeu_ps(b,e4m3_decode8(all+k)); _mm256_storeu_ps(b+8,e4m3_decode8(all+k+8));
            for(int j=0;j<16;j++)if(((k+j)&0x7F)!=0x7F)bad+=memcmp(a+j,b+j,4)!=0;
            nf+=q38_fp8_nan_free(all+k,16);
        }
        memset(nn,0x7E,16); nn[9]=0xFF;
        ck(bad==0&&nf==14&&!q38_fp8_nan_free(nn,16)&&q38_fp8_nan_free(nn,9),
           "F16C e4m3 decode: the table's float for all 254 non-NaN bytes, NaN blocks found");
        {   /* a NaN byte in a block: the kernels still give the table kernel's NaN rows */
            enum { I=256, O=2 };
            uint8_t q[O*I]; float sc[2]={1.f,1.f},x[I],ya[O],yb[O];
            for(int k=0;k<O*I;k++)q[k]=0x38; for(int k=0;k<I;k++)x[k]=1.f;
            q[5]=0x7F;   /* row 0, block 0: NaN; row 1 all finite */
            q38_matmul_fp8_vec(ya,x,q,sc,1,I,O); matmul_fp8(yb,x,q,sc,1,I,O);
            ck(isnan(ya[0])&&isnan(yb[0])&&ya[1]==yb[1],"a block holding an e4m3 NaN still gives NaN, the others the table's value");
        }
    }
#endif
    printf("the MXFP4 experts on the team\n");
    {   /* q38_matmul_mxfp4 (the team, I % 32 == 0) gives matmul_mxfp4's bytes; I=48 takes matmul_mxfp4 */
        static const int Is[]={64,48};
        for(int t=0;t<2;t++){
            int I=Is[t],O=33,S=3,ng=(I+31)/32,d=0;
            uint8_t *q=malloc((size_t)O*((I+1)/2)),*e8=malloc((size_t)O*ng);
            float *x=malloc((size_t)S*I*sizeof(float)),*ya=malloc((size_t)S*O*sizeof(float)),*yb=malloc((size_t)S*O*sizeof(float));
            for(int k=0;k<O*((I+1)/2);k++)q[k]=(uint8_t)((rnd()+1.f)*127.99f);
            for(int k=0;k<O*ng;k++)e8[k]=(uint8_t)(120+(int)((rnd()+1.f)*3.f));
            for(int k=0;k<S*I;k++)x[k]=rnd();
            for(int s=1;s<=S;s++){ matmul_mxfp4(ya,x,q,e8,s,I,O); q38_matmul_mxfp4(yb,x,q,e8,s,I,O); d+=memcmp(ya,yb,(size_t)s*O*sizeof(float))!=0; }
            char what[96]; snprintf(what,sizeof what,"I=%d: matmul_mxfp4's bytes for 1 to 3 activation rows",I);
            ck(d==0,what);
            free(q); free(e8); free(x); free(ya); free(yb);
        }
    }
    if(fails){ printf("test_qwen38_idot: %d failure(s)\n",fails); return 1; }
    printf("OK test_qwen38_idot: int8 trunk and vector FP8 kernel\n");
    return 0;
}
