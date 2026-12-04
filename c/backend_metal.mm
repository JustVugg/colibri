// Apple-GPU (Metal) backend for colibrì. Runtime-compiled shader (no Xcode needed),
// zero-copy over unified memory. See backend_metal.h and docs/plans/2026-07-10-*.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "backend_metal.h"
#include "c30e_e1_iq2_result.h"
#include "ggml_grids.h"
#include <cstring>
#include <vector>
#include <mutex>
#include <shared_mutex>
#include <condition_variable>
#include <memory>
#include <chrono>
#include <unordered_map>

// ---- shader: general quantized GEMV, one threadgroup per output element (o,si) ----
// y[si,o] = (sum_i dequant(W[o,i]) * x[si,i]) * scale[o]. fmt: 0=f32 1=i8 2=i4 3=i2.
// fmt=4 (grouped int4, dev e9b3614 matmul_i4_grouped, #298/#451 CUDA twin): same packed
// nibble layout as fmt=2, but scale is PER-GROUP (gsz elements of I), buffer(1) holds
// [O, ceil(I/gsz)] floats indexed scale[o*ng+g] -- so unlike fmt 1-3, the group scale is
// folded into the accumulation itself (see the fmt==4 branch), not applied once at the end.
// fmt=8 (native FP8-e4m3 passthrough -- see colibri.c): raw byte
// layout identical to fmt=1 (one e4m3 byte per element, no packing), but the scale is
// per-128x128 BLOCK of [O,I] -- buffer(1) holds [ceil(O/128),ceil(I/128)] floats indexed
// scale[(o/128)*nblkI+i/128]. Folded into acc like fmt=4's per-group scale, for the
// same reason: it is not constant across one output row. e4m3->float is bit manipulation
// in-kernel (sign/exp/mantissa, OCP E4M3-FN: exp==0 subnormal, exp==0xF&&mant==0x7 is the
// only NaN code) -- BW-bound kernel, decode ALU is free, no LUT texture. Must byte-match
// quant.h's E4M3_LUT/e4m3_decode (the CPU reference) including the NaN policy, which is
// why the metal-test suite runs all 256 byte codes through this exact kernel path (not
// just spot values) -- see run_fp8_lut().
static const char *SHADER = R"METAL(
#include <metal_stdlib>
using namespace metal;

// fmt=6 E8/IQ3 magnitude grid — generated from quant.h e8_grid (must stay identical;
// the metal-test oracle compares against the CPU decoder, so drift fails the build).
constant uchar4 E8G[256] = {
  uchar4(4,4,4,4),uchar4(20,4,4,4),uchar4(36,4,4,4),uchar4(12,12,4,4),uchar4(28,12,4,4),uchar4(62,12,4,4),uchar4(4,20,4,4),uchar4(20,20,4,4),
  uchar4(12,28,4,4),uchar4(20,36,4,4),uchar4(28,62,4,4),uchar4(44,62,4,4),uchar4(12,4,12,4),uchar4(28,4,12,4),uchar4(4,12,12,4),uchar4(20,12,12,4),
  uchar4(12,20,12,4),uchar4(44,20,12,4),uchar4(4,28,12,4),uchar4(20,28,12,4),uchar4(12,36,12,4),uchar4(36,44,12,4),uchar4(4,62,12,4),uchar4(4,4,20,4),
  uchar4(20,4,20,4),uchar4(36,4,20,4),uchar4(12,12,20,4),uchar4(4,20,20,4),uchar4(20,20,20,4),uchar4(12,28,20,4),uchar4(28,28,20,4),uchar4(62,28,20,4),
  uchar4(12,44,20,4),uchar4(62,44,20,4),uchar4(44,62,20,4),uchar4(12,4,28,4),uchar4(62,4,28,4),uchar4(4,12,28,4),uchar4(20,12,28,4),uchar4(44,20,28,4),
  uchar4(4,62,28,4),uchar4(28,12,36,4),uchar4(62,28,36,4),uchar4(36,36,36,4),uchar4(62,44,36,4),uchar4(28,62,36,4),uchar4(44,62,36,4),uchar4(12,4,44,4),
  uchar4(62,4,44,4),uchar4(20,28,44,4),uchar4(20,44,44,4),uchar4(44,28,52,4),uchar4(36,52,52,4),uchar4(4,12,62,4),uchar4(36,12,62,4),uchar4(52,12,62,4),
  uchar4(28,36,62,4),uchar4(12,52,62,4),uchar4(12,4,4,12),uchar4(28,4,4,12),uchar4(4,12,4,12),uchar4(20,12,4,12),uchar4(12,20,4,12),uchar4(28,20,4,12),
  uchar4(4,28,4,12),uchar4(20,28,4,12),uchar4(36,28,4,12),uchar4(62,36,4,12),uchar4(4,44,4,12),uchar4(4,4,12,12),uchar4(20,4,12,12),uchar4(12,12,12,12),
  uchar4(4,20,12,12),uchar4(20,20,12,12),uchar4(12,4,20,12),uchar4(28,4,20,12),uchar4(4,12,20,12),uchar4(20,12,20,12),uchar4(12,20,20,12),uchar4(4,28,20,12),
  uchar4(20,62,20,12),uchar4(4,4,28,12),uchar4(20,4,28,12),uchar4(4,20,28,12),uchar4(12,28,28,12),uchar4(52,36,28,12),uchar4(52,52,28,12),uchar4(12,4,36,12),
  uchar4(44,4,36,12),uchar4(4,44,36,12),uchar4(4,20,44,12),uchar4(36,20,44,12),uchar4(52,36,44,12),uchar4(12,62,44,12),uchar4(44,4,52,12),uchar4(20,20,62,12),
  uchar4(4,36,62,12),uchar4(4,4,4,20),uchar4(20,4,4,20),uchar4(12,12,4,20),uchar4(28,12,4,20),uchar4(4,20,4,20),uchar4(20,20,4,20),uchar4(52,20,4,20),
  uchar4(12,28,4,20),uchar4(20,36,4,20),uchar4(12,4,12,20),uchar4(28,4,12,20),uchar4(44,4,12,20),uchar4(4,12,12,20),uchar4(20,12,12,20),uchar4(12,20,12,20),
  uchar4(4,28,12,20),uchar4(28,52,12,20),uchar4(62,52,12,20),uchar4(4,62,12,20),uchar4(4,4,20,20),uchar4(20,4,20,20),uchar4(12,12,20,20),uchar4(62,12,20,20),
  uchar4(4,20,20,20),uchar4(20,20,20,20),uchar4(62,28,20,20),uchar4(4,36,20,20),uchar4(44,44,20,20),uchar4(12,4,28,20),uchar4(4,12,28,20),uchar4(36,12,28,20),
  uchar4(4,62,28,20),uchar4(36,62,28,20),uchar4(44,28,36,20),uchar4(28,44,36,20),uchar4(28,4,44,20),uchar4(62,20,44,20),uchar4(12,36,44,20),uchar4(36,62,44,20),
  uchar4(12,4,62,20),uchar4(28,4,62,20),uchar4(52,12,62,20),uchar4(44,36,62,20),uchar4(12,4,4,28),uchar4(4,12,4,28),uchar4(20,12,4,28),uchar4(12,20,4,28),
  uchar4(28,20,4,28),uchar4(4,44,4,28),uchar4(44,52,4,28),uchar4(20,62,4,28),uchar4(4,4,12,28),uchar4(20,4,12,28),uchar4(4,20,12,28),uchar4(12,28,12,28),
  uchar4(36,36,12,28),uchar4(52,36,12,28),uchar4(12,4,20,28),uchar4(28,4,20,28),uchar4(4,12,20,28),uchar4(44,20,20,28),uchar4(20,44,20,28),uchar4(20,62,20,28),
  uchar4(12,12,28,28),uchar4(28,28,28,28),uchar4(4,28,36,28),uchar4(62,36,36,28),uchar4(20,62,36,28),uchar4(4,4,44,28),uchar4(52,4,44,28),uchar4(20,20,44,28),
  uchar4(44,44,44,28),uchar4(36,12,52,28),uchar4(52,28,52,28),uchar4(28,52,52,28),uchar4(28,28,62,28),uchar4(4,52,62,28),uchar4(36,4,4,36),uchar4(62,12,4,36),
  uchar4(44,28,4,36),uchar4(62,28,4,36),uchar4(28,44,4,36),uchar4(62,44,4,36),uchar4(36,62,12,36),uchar4(4,20,20,36),uchar4(62,28,20,36),uchar4(4,36,20,36),
  uchar4(4,52,20,36),uchar4(52,52,20,36),uchar4(62,4,28,36),uchar4(44,36,28,36),uchar4(36,4,36,36),uchar4(12,44,36,36),uchar4(36,52,36,36),uchar4(44,20,44,36),
  uchar4(28,36,44,36),uchar4(4,62,44,36),uchar4(44,4,62,36),uchar4(4,12,62,36),uchar4(20,12,62,36),uchar4(4,28,62,36),uchar4(20,12,4,44),uchar4(12,36,4,44),
  uchar4(4,62,4,44),uchar4(4,4,12,44),uchar4(52,4,12,44),uchar4(52,20,12,44),uchar4(44,44,12,44),uchar4(36,12,20,44),uchar4(20,28,20,44),uchar4(20,62,20,44),
  uchar4(20,4,28,44),uchar4(28,44,28,44),uchar4(4,12,36,44),uchar4(28,20,36,44),uchar4(62,20,36,44),uchar4(20,62,36,44),uchar4(20,4,44,44),uchar4(12,28,44,44),
  uchar4(4,44,52,44),uchar4(36,20,62,44),uchar4(20,36,62,44),uchar4(36,20,4,52),uchar4(36,36,4,52),uchar4(52,36,4,52),uchar4(36,52,4,52),uchar4(12,20,12,52),
  uchar4(12,52,12,52),uchar4(62,12,20,52),uchar4(36,52,20,52),uchar4(4,28,28,52),uchar4(52,28,28,52),uchar4(36,36,36,52),uchar4(44,4,44,52),uchar4(20,44,44,52),
  uchar4(28,28,52,52),uchar4(28,4,62,52),uchar4(12,20,62,52),uchar4(28,4,4,62),uchar4(44,4,4,62),uchar4(62,4,4,62),uchar4(4,12,4,62),uchar4(20,28,4,62),
  uchar4(20,44,4,62),uchar4(52,20,12,62),uchar4(4,36,12,62),uchar4(20,12,20,62),uchar4(44,36,20,62),uchar4(20,44,20,62),uchar4(4,4,28,62),uchar4(44,12,28,62),
  uchar4(28,28,28,62),uchar4(4,52,28,62),uchar4(12,20,36,62),uchar4(12,36,36,62),uchar4(4,4,44,62),uchar4(20,4,44,62),uchar4(36,20,44,62),uchar4(4,28,52,62)
};

kernel void mm_gemv(device const uchar* w      [[buffer(0)]],   // raw weight bytes
                    device const float* scale  [[buffer(1)]],   // [O] (fmt<4) or [O,ceil(I/gsz)] (fmt==4)
                    device const float* x      [[buffer(2)]],   // [S,I]
                    device float*       y      [[buffer(3)]],   // [S,O]
                    constant int& S [[buffer(4)]], constant int& I [[buffer(5)]],
                    constant int& O [[buffer(6)]], constant int& fmt [[buffer(7)]],
                    constant int& NT [[buffer(8)]],
                    constant int& gsz [[buffer(9)]],             // fmt==4 group size (ignored otherwise)
                    uint tg [[threadgroup_position_in_grid]],
                    uint slane [[thread_index_in_simdgroup]],
                    uint sgid [[simdgroup_index_in_threadgroup]]) {
  // one SIMDGROUP per output element, 4 per threadgroup, 8-value loads (see moe_gemv)
  long row = (long)tg*4 + sgid; if (row >= NT) return;
  int o = row % O, si = row / O;
  device const float* xr = x + (long)si * I;
  device const float4* x4 = (device const float4*)xr;
  int I8 = (I & 7) ? 0 : (I/8);
  float acc = 0.0f;
  if (fmt == 1) {                                   // int8
    device const char* wr = (device const char*)(w) + (long)o * I;
    device const char4* w4 = (device const char4*)wr;
    for (int c = slane; c < I8; c += 32) acc += dot(float4(w4[2*c]),x4[2*c]) + dot(float4(w4[2*c+1]),x4[2*c+1]);
    for (int i = I8*8 + slane; i < I; i += 32) acc += float(wr[i]) * xr[i];
  } else if (fmt == 2) {                            // int4 packed, rb=(I+1)/2
    int rb = (I+1)/2;
    device const uchar* wr = w + (long)o * rb;
    device const uchar4* w4 = (device const uchar4*)wr;
    for (int c = slane; c < I8; c += 32) { uchar4 b = w4[c];
      float4 w0 = float4(float(int(b.x&0xF)-8), float(int(b.x>>4)-8), float(int(b.y&0xF)-8), float(int(b.y>>4)-8));
      float4 w1 = float4(float(int(b.z&0xF)-8), float(int(b.z>>4)-8), float(int(b.w&0xF)-8), float(int(b.w>>4)-8));
      acc += dot(w0,x4[2*c]) + dot(w1,x4[2*c+1]);
    }
    for (int i = I8*8 + slane; i < I; i += 32) {
      uchar b = wr[i>>1]; int v = (i&1) ? (b>>4) : (b&0xF); acc += float(v-8) * xr[i];
    }
  } else if (fmt == 3) {                            // int2 packed, rb=(I+3)/4
    int rb = (I+3)/4;
    device const uchar* wr = w + (long)o * rb;
    for (int i = slane; i < I; i += 32) {
      uchar b = wr[i>>2]; int v = (b >> (2*(i&3))) & 0x3; acc += float(v-2) * xr[i];
    }
  } else if (fmt == 4) {                            // int4 GROUPED: same nibble packing as fmt=2,
                                                     // one f32 scale per gsz-element group along I.
                                                     // Each lane owns one packed byte (2 elements) per
                                                     // 64-lane stride -> memory access stays coalesced,
                                                     // and a group never splits a byte (gsz is even).
    int rb = (I+1)/2; int ng = (I+gsz-1)/gsz;
    device const uchar* wr = w + (long)o * rb;
    device const float* scl = scale + (long)o * ng;
    for (int i = slane*2; i < I; i += 64) {
      uchar b = wr[i>>1];
      int g0 = i / gsz; float sc0 = scl[g0];
      acc += float(int(b&0xF)-8) * xr[i] * sc0;
      if (i+1 < I) {
        int g1 = (i+1) / gsz; float sc1 = (g1==g0) ? sc0 : scl[g1];
        acc += float(int(b>>4)-8) * xr[i+1] * sc1;
      }
    }
  } else if (fmt == 8) {                            // fp8 e4m3 passthrough: one raw byte per
                                                     // element (like fmt=1), scale per 128x128
                                                     // block folded into acc (like a grouped fmt).
    int nblkI = (I + 127) / 128;
    device const uchar* wr = w + (long)o * I;
    device const float* scl = scale + (long)(o/128) * nblkI;
    for (int i = slane; i < I; i += 32) {
      uchar b = wr[i];
      uint sign = b >> 7, exp = (b >> 3) & 0xF, mant = b & 0x7;
      float wv;
      if (exp == 0xF && mant == 0x7) {
        wv = as_type<float>(0x7fc00000u);           // qNaN -- matches quant.h's e4m3_decode
      } else {
        float mag = (exp == 0) ? (float(mant) * 0.001953125f)                 // subnormal: mant*2^-9
                                : (1.0f + float(mant)*0.125f) * as_type<float>((uint(exp) + 120u) << 23);
        wv = sign ? -mag : mag;
      }
      acc += wv * xr[i] * scl[i/128];
    }
  } else {                                          // f32
    device const float* wr = (device const float*)(w) + (long)o * I;
    device const float4* w4 = (device const float4*)wr;
    for (int c = slane; c < I8; c += 32) acc += dot(w4[2*c],x4[2*c]) + dot(w4[2*c+1],x4[2*c+1]);
    for (int i = I8*8 + slane; i < I; i += 32) acc += wr[i] * xr[i];
  }
  acc = simd_sum(acc);
  // fmt==4 (per-group) and fmt==8 (per-block) already folded their scale into acc
  // above -- do not scale again. fmt==0 is raw f32 and has NO scale array (see
  // fmt_scale_bytes): its `scale` binding is a nil buffer, so reading scale[o] here
  // yielded 0 and zeroed the whole result. Only fmt 1/2/3 carry a per-row scale.
  if (slane == 0) y[row] = (fmt == 0 || fmt == 4 || fmt == 8) ? acc : acc * scale[o];
}

inline uint iq2_load_u32(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}
kernel void mm_iq2_xxs_gemv(device const uchar *w [[buffer(0)]],
                            device const char *xq [[buffer(1)]],
                            device const float *dx [[buffer(2)]],
                            device const uchar *grid [[buffer(3)]],
                            device const uchar *signs [[buffer(4)]],
                            device float *y [[buffer(5)]],
                            constant uint& I [[buffer(6)]],
                            constant uint& O [[buffer(7)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint row=tg*4u+sgid;
  if(row>=O) return;
  uint row_bytes=(I/256u)*66u;
  float acc=0.0f;
  for(uint ib=lane;ib<I/32u;ib+=32u) {
    device const uchar *block=w+ulong(row)*row_bytes+ulong(ib>>3)*66u;
    ushort dh=ushort(block[0]) | (ushort(block[1])<<8);
    uint a0=iq2_load_u32(block+2u+(ib&7u)*8u);
    uint a1=iq2_load_u32(block+6u+(ib&7u)*8u);
    float db=float(as_type<half>(dh))*(0.5f+float(a1>>28u))*0.25f;
    int dot0=0,dot1=0;
    for(uint l=0;l<4u;l++) {
      uint index=(a0>>(8u*l))&0xffu;
      uchar sign=signs[(a1>>(7u*l))&0x7fu];
      for(uint j=0;j<8u;j++) {
        int value=int(grid[index*8u+j]);
        if((sign>>j)&1u) value=-value;
        int product=value*int(xq[ib*32u+l*8u+j]);
        if(l<2u) dot0+=product; else dot1+=product;
      }
    }
    float scale=db*dx[ib];
    acc+=float(dot0)*scale;
    acc+=float(dot1)*scale;
  }
  acc=simd_sum(acc);
  if(lane==0) y[row]=acc;
}

// C30e D2: identical arithmetic to mm_iq2_xxs_gemv, but tg.y selects the row of
// a batch. Each batch row has its own xq codes, dx scales and y output; the
// weight matrix w is shared. With B==1 and b==0 the body is the same operation
// order as the 1-row kernel, so output must be bit-identical.
kernel void mm_iq2_xxs_gemm(device const uchar *w [[buffer(0)]],
                            device const char *xq [[buffer(1)]],
                            device const float *dx [[buffer(2)]],
                            device const uchar *grid [[buffer(3)]],
                            device const uchar *signs [[buffer(4)]],
                            device float *y [[buffer(5)]],
                            constant uint& I [[buffer(6)]],
                            constant uint& O [[buffer(7)]],
                            constant uint& B [[buffer(8)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sgid [[simdgroup_index_in_threadgroup]]) {
  uint row=tg.x*4u+sgid;
  uint b=tg.y;
  if(row>=O || b>=B) return;
  device const char *xb=xq+ulong(b)*ulong(I);
  device const float *db=dx+ulong(b)*ulong(I/32u);
  uint row_bytes=(I/256u)*66u;
  float acc=0.0f;
  for(uint ib=lane;ib<I/32u;ib+=32u) {
    device const uchar *block=w+ulong(row)*row_bytes+ulong(ib>>3)*66u;
    ushort dh=ushort(block[0]) | (ushort(block[1])<<8);
    uint a0=iq2_load_u32(block+2u+(ib&7u)*8u);
    uint a1=iq2_load_u32(block+6u+(ib&7u)*8u);
    float d=float(as_type<half>(dh))*(0.5f+float(a1>>28u))*0.25f;
    int dot0=0,dot1=0;
    for(uint l=0;l<4u;l++) {
      uint index=(a0>>(8u*l))&0xffu;
      uchar sign=signs[(a1>>(7u*l))&0x7fu];
      for(uint j=0;j<8u;j++) {
        int value=int(grid[index*8u+j]);
        if((sign>>j)&1u) value=-value;
        int product=value*int(xb[ib*32u+l*8u+j]);
        if(l<2u) dot0+=product; else dot1+=product;
      }
    }
    float scale=d*db[ib];
    acc+=float(dot0)*scale;
    acc+=float(dot1)*scale;
  }
  acc=simd_sum(acc);
  if(lane==0) y[ulong(b)*ulong(O)+row]=acc;
}

// MLX affine packed GEMV, adapted from Swiftlet's gemv_affine_fast Q4/Q8
// kernels (Apache-2.0, commit b3a04676748c7597800c5bcc8b80a32508f9f43d).
// Modified here for Colibri's batched standalone API and checked descriptor.
// This is a separate representation from mm_gemv fmt=4: q is unsigned and
// every group reconstructs weights as scale*q + bias.
struct AffineGemvParams {
  uint output_dim;
  uint input_dim;
  uint group_size;
  uint scalar_format;       // ColiAffineScalarFormat: 0=f32, 1=f16, 2=bf16
  uint batch;
};

inline uint affine_load_u32(device const uchar *p, ulong offset) {
  return uint(p[offset]) | (uint(p[offset+1]) << 8) |
         (uint(p[offset+2]) << 16) | (uint(p[offset+3]) << 24);
}

inline float affine_load_scalar(device const uchar *p, uint index, uint format) {
  if (format == 0) return as_type<float>(affine_load_u32(p, ulong(index)*4));
  ulong offset = ulong(index)*2;
  ushort value = ushort(p[offset]) | (ushort(p[offset+1]) << 8);
  if (format == 1) return float(as_type<half>(value));
  return as_type<float>(uint(value) << 16);
}

kernel void mm_affine_q4(device const float *x [[buffer(0)]],
                         device const uchar *weights [[buffer(1)]],
                         device const uchar *scales [[buffer(2)]],
                         device const uchar *biases [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant AffineGemvParams &p [[buffer(5)]],
                         uint2 position [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint flat_row=position.y, total=p.batch*p.output_dim;
  if (flat_row >= total) return;
  uint sample=flat_row/p.output_dim, row=flat_row%p.output_dim;
  uint packed_cols=p.input_dim/8, groups=p.input_dim/p.group_size;
  uint words_per_group=p.group_size/8;
  device const uint *wr=(device const uint*)(weights + ulong(row)*packed_cols*4);
  float acc=0.f;
  for (uint group=lane; group<groups; group+=32) {
    float qdot=0.f, xsum=0.f;
    uint word_base=group*words_per_group;
    uint xbase=sample*p.input_dim + group*p.group_size;
    for (uint wi=0; wi<words_per_group; wi++) {
      uint word=wr[word_base+wi], xo=xbase+wi*8;
      qdot += float(word & 0xFu)*x[xo]
            + float((word >> 4) & 0xFu)*x[xo+1]
            + float((word >> 8) & 0xFu)*x[xo+2]
            + float((word >> 12) & 0xFu)*x[xo+3]
            + float((word >> 16) & 0xFu)*x[xo+4]
            + float((word >> 20) & 0xFu)*x[xo+5]
            + float((word >> 24) & 0xFu)*x[xo+6]
            + float((word >> 28) & 0xFu)*x[xo+7];
      xsum += x[xo]+x[xo+1]+x[xo+2]+x[xo+3]
            + x[xo+4]+x[xo+5]+x[xo+6]+x[xo+7];
    }
    uint scalar_index=row*groups+group;
    acc += affine_load_scalar(scales,scalar_index,p.scalar_format)*qdot
         + affine_load_scalar(biases,scalar_index,p.scalar_format)*xsum;
  }
  acc=simd_sum(acc);
  if (lane == 0) y[flat_row]=acc;
}

kernel void mm_affine_q8(device const float *x [[buffer(0)]],
                         device const uchar *weights [[buffer(1)]],
                         device const uchar *scales [[buffer(2)]],
                         device const uchar *biases [[buffer(3)]],
                         device float *y [[buffer(4)]],
                         constant AffineGemvParams &p [[buffer(5)]],
                         uint2 position [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint flat_row=position.y, total=p.batch*p.output_dim;
  if (flat_row >= total) return;
  uint sample=flat_row/p.output_dim, row=flat_row%p.output_dim;
  uint packed_cols=p.input_dim/4, groups=p.input_dim/p.group_size;
  uint words_per_group=p.group_size/4;
  device const uint *wr=(device const uint*)(weights + ulong(row)*packed_cols*4);
  float acc=0.f;
  for (uint group=lane; group<groups; group+=32) {
    float qdot=0.f, xsum=0.f;
    uint word_base=group*words_per_group;
    uint xbase=sample*p.input_dim + group*p.group_size;
    for (uint wi=0; wi<words_per_group; wi++) {
      uint word=wr[word_base+wi], xo=xbase+wi*4;
      qdot += float(word & 0xFFu)*x[xo]
            + float((word >> 8) & 0xFFu)*x[xo+1]
            + float((word >> 16) & 0xFFu)*x[xo+2]
            + float((word >> 24) & 0xFFu)*x[xo+3];
      xsum += x[xo]+x[xo+1]+x[xo+2]+x[xo+3];
    }
    uint scalar_index=row*groups+group;
    acc += affine_load_scalar(scales,scalar_index,p.scalar_format)*qdot
         + affine_load_scalar(biases,scalar_index,p.scalar_format)*xsum;
  }
  acc=simd_sum(acc);
  if (lane == 0) y[flat_row]=acc;
}

// Batched bindless expert GEMV: each row gr belongs to expert erow[gr], whose weight and
// scale live at gpuAddresses waddr[e]/saddr[e] (zero-copy in the RAM slab). fmt 1=i8, 2=i4
// per-row, 4=i4 grouped (scale layout [O][ng], ng=ceil(K/qgs) -- same convention as mm_gemv
// fmt=4 above, but folded into the vectorized uchar4/float4 dot-product loop this kernel's
// fmt=2 branch already uses, since moe_gemv has no scalar strided branch to reuse).
// One SIMDGROUP per output row, 4 rows/threadgroup, 8-value loads: measured 1.5-2.1x over
// one-threadgroup-per-row with uchar2 loads (358-389 GB/s on engine-like block shapes).
kernel void moe_gemv(device const ulong* waddr [[buffer(0)]], device const ulong* saddr [[buffer(1)]],
                     device const int* erow [[buffer(2)]], device const float* xin [[buffer(3)]],
                     device float* yout [[buffer(4)]],
                     constant int& O [[buffer(5)]], constant int& K [[buffer(6)]],
                     constant int& Kin [[buffer(7)]], constant int& fmt [[buffer(8)]],
                     constant int& NT [[buffer(9)]], constant int& qgs [[buffer(10)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint slane [[thread_index_in_simdgroup]],
                     uint sgid [[simdgroup_index_in_threadgroup]]) {
  long row = (long)tg*4 + sgid; if (row >= NT) return;
  int gr = row / O, o = row % O; int e = erow[gr]; int K8 = (K & 7) ? 0 : (K/8);
  device const float* xr = xin + (long)gr * Kin;
  device const float* sc = (device const float*)(saddr[e]);
  device const float4* x4 = (device const float4*)xr;
  float acc = 0.0f;
  if (fmt == 2) { int rb=(K+1)/2; device const uchar* w=(device const uchar*)(waddr[e])+(long)o*rb;
    device const uchar4* w4=(device const uchar4*)w;
    for(int c=slane;c<K8;c+=32){ uchar4 b=w4[c];
      float4 w0=float4(float(int(b.x&0xF)-8),float(int(b.x>>4)-8),float(int(b.y&0xF)-8),float(int(b.y>>4)-8));
      float4 w1=float4(float(int(b.z&0xF)-8),float(int(b.z>>4)-8),float(int(b.w&0xF)-8),float(int(b.w>>4)-8));
      acc+=dot(w0,x4[2*c])+dot(w1,x4[2*c+1]); }
    for(int i=K8*8+slane;i<K;i+=32){ uchar b=w[i>>1]; int v=(i&1)?(b>>4):(b&0xF); acc+=float(v-8)*xr[i]; }
  } else if (fmt == 6) {                            // E8/IQ3: 98B per 256 weights, scales in-block
    long rb=((long)(K+255)/256)*98;                 // host guards K%256==0 (GLM dims are)
    device const uchar* w=(device const uchar*)(waddr[e])+(long)o*rb;
    int nsub=K/32;                                  // one 32-weight sub-block per lane step
    for(int s6=slane;s6<nsub;s6+=32){
      int b=s6>>3, ib=s6&7; device const uchar* blk=w+(long)b*98;
      uint word = uint(blk[64+ib*4]) | (uint(blk[65+ib*4])<<8)
                | (uint(blk[66+ib*4])<<16) | (uint(blk[67+ib*4])<<24);
      ushort dh = ushort(blk[96]) | (ushort(blk[97])<<8);
      float db = float(as_type<half>(dh)) * (0.5f + float((word>>28)&0xFu)) * 0.5f;
      device const uchar* idx = blk + ib*8;
      device const float4* xs = (device const float4*)(xr + s6*32);
      for(int l=0;l<4;l++){
        uint sv=(word>>(7*l))&0x7Fu;
        float4 m0=float4(E8G[idx[l*2+0]]), m1=float4(E8G[idx[l*2+1]]);
        float4 sA=float4((sv&1u)?-1.0f:1.0f,(sv&2u)?-1.0f:1.0f,(sv&4u)?-1.0f:1.0f,(sv&8u)?-1.0f:1.0f);
        float4 sB=float4((sv&16u)?-1.0f:1.0f,(sv&32u)?-1.0f:1.0f,(sv&64u)?-1.0f:1.0f,
                         (popcount(sv)&1u)?-1.0f:1.0f);   // j=7 closes by odd parity
        acc += (dot(m0*sA,xs[l*2]) + dot(m1*sB,xs[l*2+1])) * (0.5f*db);
      }
    }
  } else if (fmt == 5) {                            // bf16 raw rows: no scales, upper half of f32
    device const ushort* w=(device const ushort*)(waddr[e])+(long)o*K;
    device const ushort4* w4=(device const ushort4*)w;
    for(int c=slane;c<K8;c+=32){ ushort4 a=w4[2*c], b=w4[2*c+1];
      float4 w0=float4(as_type<float>(uint(a.x)<<16), as_type<float>(uint(a.y)<<16),
                       as_type<float>(uint(a.z)<<16), as_type<float>(uint(a.w)<<16));
      float4 w1=float4(as_type<float>(uint(b.x)<<16), as_type<float>(uint(b.y)<<16),
                       as_type<float>(uint(b.z)<<16), as_type<float>(uint(b.w)<<16));
      acc+=dot(w0,x4[2*c])+dot(w1,x4[2*c+1]); }
    for(int i=K8*8+slane;i<K;i+=32) acc += as_type<float>(uint(w[i])<<16)*xr[i];
  } else if (fmt == 4) {                            // grouped int4: per-expert scale [O][ng]
    int rb=(K+1)/2, ng=(K+qgs-1)/qgs; device const uchar* w=(device const uchar*)(waddr[e])+(long)o*rb;
    device const float* sr=sc+(long)o*ng;           // grouped scales for this output row
    device const uchar4* w4=(device const uchar4*)w;
    for(int c=slane;c<K8;c+=32){ uchar4 b=w4[c];
      float4 w0=float4(float(int(b.x&0xF)-8),float(int(b.x>>4)-8),float(int(b.y&0xF)-8),float(int(b.y>>4)-8));
      float4 w1=float4(float(int(b.z&0xF)-8),float(int(b.z>>4)-8),float(int(b.w&0xF)-8),float(int(b.w>>4)-8));
      int g0=(8*c+0)/qgs,g1=(8*c+1)/qgs,g2=(8*c+2)/qgs,g3=(8*c+3)/qgs;
      int g4=(8*c+4)/qgs,g5=(8*c+5)/qgs,g6=(8*c+6)/qgs,g7=(8*c+7)/qgs;
      acc+=dot(w0*float4(sr[g0],sr[g1],sr[g2],sr[g3]),x4[2*c])
          +dot(w1*float4(sr[g4],sr[g5],sr[g6],sr[g7]),x4[2*c+1]); }
    for(int i=K8*8+slane;i<K;i+=32){ uchar b=w[i>>1]; int v=(i&1)?(b>>4):(b&0xF); acc+=float(v-8)*xr[i]*sr[i/qgs]; }
  } else { device const char* w=(device const char*)(waddr[e])+(long)o*K;
    device const char4* w4=(device const char4*)w;
    for(int c=slane;c<K8;c+=32) acc+=dot(float4(w4[2*c]),x4[2*c])+dot(float4(w4[2*c+1]),x4[2*c+1]);
    for(int i=K8*8+slane;i<K;i+=32) acc+=float(w[i])*xr[i];
  }
  acc=simd_sum(acc);
  if(slane==0) yout[row] = (fmt==4 || fmt==5 || fmt==6) ? acc : acc*sc[o];   // fmt4 grouped / fmt6 in-block scales folded; fmt5 none
}

// fmt=6 activation rotation for the GPU-resident down-projection input: one FWHT
// tile per dispatch (block-diagonal tiling and sign stream match quant.h e8_rot_rows;
// signs are regenerated host-side with e8_signs and passed in). One threadgroup per
// row; tile fits threadgroup memory (n <= 4096).
kernel void moe_fwht(device float* v [[buffer(0)]], device const uchar* signs [[buffer(1)]],
                     constant int& dim [[buffer(2)]], constant int& off [[buffer(3)]],
                     constant int& n [[buffer(4)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint t [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
  threadgroup float sh[4096];
  device float* row = v + (long)tg*dim + off;
  for (int i=int(t);i<n;i+=int(nt)){ float x=row[i]; if((signs[i>>3]>>(i&7))&1u) x=-x; sh[i]=x; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int len=1;len<n;len<<=1){
    for (int j=int(t);j<n/2;j+=int(nt)){
      int blk=j/len, k=j%len, i0=blk*(len<<1)+k;
      float a=sh[i0], b=sh[i0+len]; sh[i0]=a+b; sh[i0+len]=a-b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float s=rsqrt(float(n));
  for (int i=int(t);i<n;i+=int(nt)) row[i]=sh[i]*s;
}
kernel void moe_silu(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) { float v=g[i]; g[i]=(v/(1.0f+exp(-v)))*u[i]; }
kernel void moe_silu_clamped(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                             constant float& limit [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
  float v=min(g[i], limit);
  float uv=clamp(u[i], -limit, limit);
  g[i]=(v/(1.0f+exp(-v)))*uv;
}

// ===== Fused decode attention (GLM-5.2 dims, S=1) =====
constant int A_HID=6144, A_H=64, A_QLORA=2048, A_KVL=512, A_NOPE=192, A_ROPE=64, A_VH=256;
constant int A_QH=256 /*nope+rope*/, A_ROWSH=448 /*nope+vh*/;
// per-row in-place RMSNorm: row = threadgroup index, x[row*n + i]. grid = nrows threadgroups.
kernel void a_rmsnorm(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                      constant int& n [[buffer(2)]], constant float& eps [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]]) {
  device float* xr=x+(long)row*n; threadgroup float red[256];
  float s=0; for(int i=lid;i<n;i+=tgsz) s+=xr[i]*xr[i];
  red[lid]=s; threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint k=tgsz/2;k>0;k>>=1){ if(lid<k) red[lid]+=red[lid+k]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  float r=rsqrt(red[0]/n+eps); threadgroup_barrier(mem_flags::mem_threadgroup);
  for(int i=lid;i<n;i+=tgsz) xr[i]=xr[i]*r*w[i];
}
// interleaved partial RoPE. vv = v + base + s*rowstride + h*headstride, pos = PB+s. grid = S*nheads*(ROPE/2).
kernel void a_rope(device float* v [[buffer(0)]], constant int& base [[buffer(1)]],
                   constant int& rowstride [[buffer(2)]], constant int& headstride [[buffer(3)]],
                   constant int& nheads [[buffer(4)]], constant int& PB [[buffer(5)]],
                   constant float& theta [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  int hlf=A_ROPE/2; int idx=gid/hlf, j=gid%hlf; int s=idx/nheads, h=idx%nheads; int pos=PB+s;
  device float* vv=v+(long)base+(long)s*rowstride+(long)h*headstride;
  float inv=pow(theta, -2.0f*j/A_ROPE); float ang=pos*inv, cs=cos(ang), sn=sin(ang);
  float a=vv[2*j], b=vv[2*j+1]; vv[j]=a*cs-b*sn; vv[hlf+j]=b*cs+a*sn;
}
// per-row copy: dst[s*dststride + i] = src[s*srcstride + off + i]. grid = S*n.
kernel void a_copy(device const float* src [[buffer(0)]], constant int& off [[buffer(1)]], constant int& srcstride [[buffer(2)]],
                   device float* dst [[buffer(3)]], constant int& dststride [[buffer(4)]], constant int& n [[buffer(5)]],
                   uint gid [[thread_position_in_grid]]) { int s=gid/n, i=gid%n; dst[(long)s*dststride+i]=src[(long)s*srcstride+off+i]; }
// ---- absorption core (S query rows, per-row causal). q:[S,H*QH]; qabs/clat:[S*H,KVL];
//      sc:[S*H,T]; ctx:[S*H,VH]. Query row s (abs pos PB+s) attends keys [0, PB+s]. ----
constant int A_QHH=A_H*A_QH;
// kv_b inline dequant of column i of output row `row`. fmt=2 -> one scale per row;
// fmt=4 -> grouped int4, one scale per gs-wide group along the A_KVL input dim
// (scale layout [O][ng], ng=ceil(A_KVL/gs)), matching QT fmt=4 / mm_gemv above.
inline float a_deqrow(device const uchar* base, int row, int i, device const float* sc, int fmt, int gs){
  device const uchar* w=base+(long)row*((A_KVL+1)/2); uchar b=w[i>>1]; int val=(i&1)?(b>>4):(b&0xF);
  float s = (fmt==4) ? sc[(long)row*((A_KVL+gs-1)/gs) + i/gs] : sc[row];
  return float(val-8)*s; }
kernel void a_qabs(device const uchar* kvb [[buffer(0)]], device const float* sc [[buffer(1)]],
                   device const float* q [[buffer(2)]], device float* qabs [[buffer(3)]],
                   constant int& fmt [[buffer(4)]], constant int& gs [[buffer(5)]],
                   uint gid [[thread_position_in_grid]]) {
  int s=gid/(A_H*A_KVL), r=gid%(A_H*A_KVL), h=r/A_KVL, i=r%A_KVL; int rbase=h*A_ROWSH;
  device const float* qp=q+(long)s*A_QHH+(long)h*A_QH;
  float a=0; for(int d=0;d<A_NOPE;d++) a+=qp[d]*a_deqrow(kvb,rbase+d,i,sc,fmt,gs); qabs[(long)(s*A_H+h)*A_KVL+i]=a;
}
kernel void a_score(device const float* qabs [[buffer(0)]], device const float* Lc [[buffer(1)]],
                    device const float* Rc [[buffer(2)]], device const float* q [[buffer(3)]],
                    device float* sc [[buffer(4)]], constant int& T [[buffer(5)]], constant float& ascale [[buffer(6)]],
                    constant int& PB [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
  int s=gid/(A_H*T), r=gid%(A_H*T), h=r/T, t=r%T; long o=(long)(s*A_H+h)*T+t;
  if(t > PB+s){ sc[o]=-1e30f; return; }                                 // causal mask
  device const float* qa=qabs+(long)(s*A_H+h)*A_KVL; device const float* Lt=Lc+(long)t*A_KVL;
  device const float* qr=q+(long)s*A_QHH+(long)h*A_QH+A_NOPE; device const float* Rt=Rc+(long)t*A_ROPE;
  float a=0; for(int i=0;i<A_KVL;i++) a+=qa[i]*Lt[i]; for(int d=0;d<A_ROPE;d++) a+=qr[d]*Rt[d]; sc[o]=a*ascale;
}
kernel void a_smax(device float* sc [[buffer(0)]], constant int& T [[buffer(1)]],
                   uint sh [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], uint tgsz [[threads_per_threadgroup]]) {
  device float* s=sc+(long)sh*T; threadgroup float red[256];
  float m=-1e30f; for(int t=lid;t<T;t+=tgsz) m=max(m,s[t]); red[lid]=m; threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint k=tgsz/2;k>0;k>>=1){ if(lid<k) red[lid]=max(red[lid],red[lid+k]); threadgroup_barrier(mem_flags::mem_threadgroup);}
  float mx=red[0]; threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum=0; for(int t=lid;t<T;t+=tgsz){ float e=exp(s[t]-mx); s[t]=e; sum+=e; } red[lid]=sum; threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint k=tgsz/2;k>0;k>>=1){ if(lid<k) red[lid]+=red[lid+k]; threadgroup_barrier(mem_flags::mem_threadgroup);}
  float tot=red[0]; threadgroup_barrier(mem_flags::mem_threadgroup); for(int t=lid;t<T;t+=tgsz) s[t]/=tot;
}
kernel void a_clat(device const float* sc [[buffer(0)]], device const float* Lc [[buffer(1)]],
                   device float* clat [[buffer(2)]], constant int& T [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  int sh=gid/A_KVL, i=gid%A_KVL; device const float* s=sc+(long)sh*T; float a=0;
  for(int t=0;t<T;t++) a+=s[t]*Lc[(long)t*A_KVL+i]; clat[(long)sh*A_KVL+i]=a;
}
kernel void a_ctx(device const uchar* kvb [[buffer(0)]], device const float* sc [[buffer(1)]],
                  device const float* clat [[buffer(2)]], device float* ctx [[buffer(3)]],
                  constant int& fmt [[buffer(4)]], constant int& gs [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]) {
  int sh=gid/A_VH, j=gid%A_VH, h=sh%A_H; int row=h*A_ROWSH+A_NOPE+j; device const float* cl=clat+(long)sh*A_KVL;
  float a=0; for(int i=0;i<A_KVL;i++) a+=cl[i]*a_deqrow(kvb,row,i,sc,fmt,gs); ctx[(long)sh*A_VH+j]=a;
}

// ===== full-layer tail kernels =====
// y[i] += a[i]  (residual add), grid = n
kernel void a_add(device float* y [[buffer(0)]], device const float* a [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { y[i] += a[i]; }
// router: logit[s][e] = x[s].w_e (f32 rows [E,D]) -> sig=1/(1+exp(-logit)). One simdgroup/row.
kernel void r_router(device const float* rw [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* sig [[buffer(2)]], constant int& E [[buffer(3)]],
                     constant int& D [[buffer(4)]], constant int& NT [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint slane [[thread_index_in_simdgroup]], uint sgid [[simdgroup_index_in_threadgroup]]) {
  long row=(long)tg*4+sgid; if(row>=NT) return;
  int e=row%E, s=row/E;
  device const float4* w4=(device const float4*)(rw+(long)e*D);
  device const float4* x4=(device const float4*)(x+(long)s*D);
  float acc=0; int D4=D/4;
  for(int c=slane;c<D4;c+=32) acc+=dot(w4[c],x4[c]);
  acc=simd_sum(acc);
  if(slane==0) sig[row]=1.0f/(1.0f+exp(-acc));
}
// exact replica of glm.c phase-A selection per row s (serial, deterministic ties):
// choice=sig+bias; greedy top-Ksel by choice; w=sig[best]; optional topp truncation
// (insertion-sort desc + cumulative); optional norm_topk; * routed_scale.
kernel void r_top8(device const float* sig [[buffer(0)]], device const float* bias [[buffer(1)]],
                   device int* idx [[buffer(2)]], device float* w [[buffer(3)]],
                   device int* keff [[buffer(4)]], constant int& E [[buffer(5)]],
                   constant int& K [[buffer(6)]], constant int& Ksel [[buffer(7)]],
                   constant float& topp [[buffer(8)]], constant int& normk [[buffer(9)]],
                   constant float& rscale [[buffer(10)]],
                   uint s [[thread_position_in_grid]]) {
  device const float* sg=sig+(long)s*E;
  device int* id_=idx+(long)s*K; device float* ww=w+(long)s*K;
  for(int kk=0;kk<Ksel;kk++){ int best=-1; float bv=-1e30f;
    for(int e=0;e<E;e++){ bool tk=false; for(int j=0;j<kk;j++) if(id_[j]==e){tk=true;break;}
      float ch=sg[e]+bias[e];
      if(!tk && ch>bv){bv=ch;best=e;} }
    id_[kk]=best; ww[kk]=sg[best];
  }
  int Ke=Ksel;
  if(topp>0.0f && topp<1.0f){
    for(int a=1;a<Ksel;a++){ int ii=id_[a]; float wv=ww[a]; int b=a-1;
      while(b>=0 && ww[b]<wv){ ww[b+1]=ww[b]; id_[b+1]=id_[b]; b--; } ww[b+1]=wv; id_[b+1]=ii; }
    float tot=1e-20f; for(int kk=0;kk<Ksel;kk++) tot+=ww[kk];
    float cum=0; for(int kk=0;kk<Ksel;kk++){ cum+=ww[kk]; if(cum>=topp*tot){ Ke=kk+1; break; } }
  }
  keff[s]=Ke;
  if(normk){ float sm=0; for(int kk=0;kk<Ke;kk++) sm+=ww[kk]; sm+=1e-20f; for(int kk=0;kk<Ke;kk++) ww[kk]/=sm; }
  for(int kk=0;kk<Ke;kk++) ww[kk]*=rscale;
}
// parallel replica of r_top8's selection on ONE SIMDGROUP per row instead of one serial
// thread (bench/kernels @ 27bfe83: serial r_top8 measured 0.465 ms/layer, ~55% of the
// layer CB; this replica ~93x faster with exactly matching output). EXACT-MATCH is the
// contract: each lane owns ceil(E/32) contiguous experts (blocked) and keeps a taken
// bitmask; per selection step: lane-local strict-'>' ascending max (lowest index wins
// within a lane, matching the serial ascending scan), then a shuffle-down argmax
// reduction where ties prefer the LOWER index — together exactly the serial kernel's
// first-max-wins order. The topp/normk/rscale tail is the serial code verbatim on lane 0
// (same ops, same order => bitwise-identical results; metal-test enforces this with
// memcmp). Contract: E<=256 (ch[8]/taken mask sizing: ceil(E/32)<=8) — the defensive
// return below makes an out-of-contract dispatch a visible no-op (idx/w/keff untouched),
// never an OOB write; both call sites (coli_metal_layer_decode's dispatch and the
// standalone coli_metal_rtop8 runner) additionally gate on E<=256 in host code before
// selecting this pipeline at all, so the return here is defense-in-depth, not the only
// guard. Sentinel-per-lane design (ch[j]=-1e30f for e>=E) makes non-multiple-of-32 E
// and small E correct without special-casing — validated for E=24, E=168 (REAP
// expert-pruned packages, see the upstream feature-request thread) and E=256 by metal-test.
// ASSUMES SIMD width 32 (shuffle offsets 16..1, 32-thread threadgroup per row): enforced
// at init — coli_metal_init clears g_rtop8_width_ok (and therefore both call sites' use
// of this pipeline) if threadExecutionWidth != 32.
kernel void r_top8_par(device const float* sig [[buffer(0)]], device const float* bias [[buffer(1)]],
                       device int* idx [[buffer(2)]], device float* w [[buffer(3)]],
                       device int* keff [[buffer(4)]], constant int& E [[buffer(5)]],
                       constant int& K [[buffer(6)]], constant int& Ksel [[buffer(7)]],
                       constant float& topp [[buffer(8)]], constant int& normk [[buffer(9)]],
                       constant float& rscale [[buffer(10)]],
                       uint s [[threadgroup_position_in_grid]],
                       uint slane [[thread_index_in_simdgroup]]) {
  if(E>256) return;
  device const float* sg=sig+(long)s*E;
  device int* id_=idx+(long)s*K; device float* ww=w+(long)s*K;
  int per=(E+31)/32, base=(int)slane*per;
  float ch[8]; uint taken=0u;
  for(int j=0;j<per;j++){ int e=base+j; ch[j]=(e<E)?sg[e]+bias[e]:-1e30f; }
  for(int kk=0;kk<Ksel;kk++){
    float bv=-1e30f; int bi=0x7FFFFFFF;
    for(int j=0;j<per;j++) if(!(taken&(1u<<j)) && ch[j]>bv){ bv=ch[j]; bi=base+j; }
    for(uint off=16;off>0;off>>=1){
      float ov=simd_shuffle_down(bv,off); int oi=simd_shuffle_down(bi,off);
      if(ov>bv || (ov==bv && oi<bi)){ bv=ov; bi=oi; }
    }
    bv=simd_broadcast(bv,0); bi=simd_broadcast(bi,0);
    if(bi>=base && bi<base+per) taken|=1u<<(bi-base);
    if(slane==0){ id_[kk]=bi; ww[kk]=sg[bi]; }
  }
  if(slane!=0) return;
  int Ke=Ksel;
  if(topp>0.0f && topp<1.0f){
    for(int a=1;a<Ksel;a++){ int ii=id_[a]; float wv=ww[a]; int b=a-1;
      while(b>=0 && ww[b]<wv){ ww[b+1]=ww[b]; id_[b+1]=id_[b]; b--; } ww[b+1]=wv; id_[b+1]=ii; }
    float tot=1e-20f; for(int kk=0;kk<Ksel;kk++) tot+=ww[kk];
    float cum=0; for(int kk=0;kk<Ksel;kk++){ cum+=ww[kk]; if(cum>=topp*tot){ Ke=kk+1; break; } }
  }
  keff[s]=Ke;
  if(normk){ float sm=0; for(int kk=0;kk<Ke;kk++) sm+=ww[kk]; sm+=1e-20f; for(int kk=0;kk<Ke;kk++) ww[kk]/=sm; }
  for(int kk=0;kk<Ke;kk++) ww[kk]*=rscale;
}

// ===== KV cache kernels =====
// per-row rope_interleave on a single qk_rope vector (no heads). grid = S*(qk_rope/2).
kernel void kv_rope(device float* R [[buffer(0)]], constant int& pos_base [[buffer(1)]],
                    constant int& qk_rope [[buffer(2)]], constant float& theta [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
  int S=gid/(qk_rope/2); int j=gid%(qk_rope/2); int s=S; int hl=qk_rope/2;
  int pos=pos_base+s;
  device float* rv=R+(long)s*qk_rope;
  float inv=pow(theta, -2.0f*j/(float)qk_rope); float ang=pos*inv, cs=cos(ang), sn=sin(ang);
  // Read original pair BEFORE any write (threadgroup-local copy to avoid hazard)
  thread float a=rv[2*j], b=rv[2*j+1];
  // Write to both halves — may read from positions we'll also write, but we already have a/b
  rv[j]     = a*cs - b*sn;
  rv[hl+j]  = b*cs + a*sn;
}
// clear range: zero rows [from, to) [from,to) of Lc/Rc. grid = 2*nrows*maxD.
kernel void kv_clear(device float* Lc [[buffer(0)]], device float* Rc [[buffer(1)]],
                     constant int& from [[buffer(2)]], constant int& to [[buffer(3)]],
                     constant int& kv_lora [[buffer(4)]], constant int& qk_rope [[buffer(5)]],
                     uint gid [[thread_position_in_grid]]) {
  int nr=to-from; int sel=gid%(2*nr), row=gid/(2*nr);
   int s= row; if(s>=nr) return;
   if(sel < nr){ Lc[(long)(from+s)*kv_lora+gid%(kv_lora)]=0.f; }
   else        { Rc[(long)(from+s)*qk_rope+gid%(qk_rope)]=0.f; }
}

// ===== KDA Conv1d + SiLU kernel =====
// Each thread (0..P-1) handles one dimension of one projection (q, k, or v).
//  conv_win[d*K]   — stateful shift register [P*K], oldest first, newest at K-1
//  vec[d]          — raw projected value (saved to window[K-1], overwritten with SiLU result)
//  taps[d*K]       — constant convolution taps [P*K]
kernel void kda_conv_silu(
    device float* conv_win  [[buffer(0)]],
    device float* vec       [[buffer(1)]],
    device const float* taps [[buffer(2)]],
    constant int& P         [[buffer(3)]],
    constant int& K         [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  int d = (int)gid;
  if (d >= P) return;
  long base = (long)d * K;

  // Shift window left by 1 and store new value at position K-1
  for (int j = 0; j < K - 1; j++) {
    conv_win[base + j] = conv_win[base + j + 1];
  }
  conv_win[base + K - 1] = vec[d];

  // Compute dot product of taps and window
  float acc = 0.f;
  for (int j = 0; j < K; j++) {
    acc += taps[base + j] * conv_win[base + j];
  }

  // Apply SiLU: x / (1 + exp(-x))
  vec[d] = acc / (1.f + exp(-acc));
}

// ===== KDA L2 normalization kernel =====
// Each thread (0..H-1) normalizes one head of Q and K in-place.
//  q[h*hd:(h+1)*hd] *= 1/sqrt(sum(q^2) + eps) * qscale
//  k[h*hd:(h+1)*hd] *= 1/sqrt(sum(k^2) + eps)
kernel void kda_l2_norm(
    device float* q       [[buffer(0)]],
    device float* k       [[buffer(1)]],
    constant int& H       [[buffer(2)]],
    constant int& hd      [[buffer(3)]],
    constant float& qscale [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  int h = (int)gid;
  if (h >= H) return;

  long base = (long)h * hd;
  float sq = 0.f, sk = 0.f;
  for (int i = 0; i < hd; i++) {
    sq += q[base + i] * q[base + i];
    sk += k[base + i] * k[base + i];
  }
  sq = 1.f / sqrt(sq + 1e-6f);
  sk = 1.f / sqrt(sk + 1e-6f);
  float qs = sq * qscale;
  for (int i = 0; i < hd; i++) {
    q[base + i] *= qs;
    k[base + i] *= sk;
  }
}

// ===== KDA state recurrence kernel =====
// Each thread handles one (h, i) element of output space [H, hd].
// Two-pass sweep: (1) decay S by alpha, accumulate kS = S^T * kn,
//   then vt = (vh - kS) * beta; (2) expand S += kn[kk]*vt[vv],
//   merge oh[i] += qn[kk] * S[kk][i].
kernel void kda_state(
    device float* S      [[buffer(0)]],     // [H, hd, hd] in-place state
    device const float* qn     [[buffer(1)]],   // [H, hd] L2-normalized, gated Q
    device const float* kn     [[buffer(2)]],   // [H, hd] L2-normalized K
    device const float* vh     [[buffer(3)]],   // [H, hd] gated V
    device const float* alpha  [[buffer(4)]],   // [H, hd] per-head decay factors
    device const float* beta   [[buffer(5)]],   // [H] mixing factor
    device float* oh     [[buffer(6)]],     // [H, hd] output accumulator
    constant int& H      [[buffer(7)]],
    constant int& hd     [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
  int th = gid / hd;
  int i = gid % hd;
  if (th >= H) return;
  long hS = (long)th * hd * hd;
  long hq = (long)th * hd;
  const device float* qn_h = qn + hq;
  const device float* kn_h = kn + hq;
  const device float* vh_h = vh + hq;
  const device float* alpha_h = alpha + hq;
  // Pass 1: decay + kS accumulate for this output column
  float kiS = 0.f;
  for (int kk = 0; kk < hd; kk++) {
    long row = hS + (long)kk * hd;
    float al = alpha_h[kk];
    S[row + i] *= al;
    kiS += kn_h[kk] * S[row + i];
  }
  float vi = (vh_h[i] - kiS) * beta[th];
  // Pass 2: expand + merge
  float oi = 0.f;
  for (int kk = 0; kk < hd; kk++) {
    long row = hS + (long)kk * hd;
    float kv = kn_h[kk];
    S[row + i] += kv * vi;
    oi += qn_h[kk] * S[row + i];
  }
  oh[hq + i] = oi;
}

// ---- training kernels (QLoRA, M6): correctness-first, unfused ----
// t_tmul: dx[s,i] += sum_o dequant(W[o,i])*scale[o]*dy[s,o] — the frozen-base
// transpose multiply of backward. One thread per (s,i): adjacent threads read
// adjacent weight bytes for each o (coalesced); never materializes dequant(W).
kernel void t_tmul(device const uchar* w      [[buffer(0)]],
                   device const float* scale  [[buffer(1)]],
                   device const float* dy     [[buffer(2)]],   // [S,O]
                   device float*       dx     [[buffer(3)]],   // [S,I] accumulate
                   constant int& S [[buffer(4)]], constant int& I [[buffer(5)]],
                   constant int& O [[buffer(6)]], constant int& fmt [[buffer(7)]],
                   constant int& gs [[buffer(8)]],             // fmt=4 group size
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= (uint)(S*I)) return;
  int i = gid % I, s = gid / I;
  device const float* dyr = dy + (long)s*O;
  float acc = 0.0f;
  if (fmt == 1) {                                   // int8
    device const char* wc = (device const char*)w;
    for (int o = 0; o < O; o++) acc += float(wc[(long)o*I + i]) * scale[o] * dyr[o];
  } else if (fmt == 2) {                            // int4 packed, rb=(I+1)/2
    int rb = (I+1)/2, sh = (i&1)*4;
    for (int o = 0; o < O; o++) {
      int v = (w[(long)o*rb + (i>>1)] >> sh) & 0xF;
      acc += float(v-8) * scale[o] * dyr[o];
    }
  } else if (fmt == 4) {                            // grouped int4: scale[o*ng + i/gs]
    int rb = (I+1)/2, sh = (i&1)*4, ng = (I+gs-1)/gs, gi = i/gs;
    for (int o = 0; o < O; o++) {
      int v = (w[(long)o*rb + (i>>1)] >> sh) & 0xF;
      acc += float(v-8) * scale[(long)o*ng + gi] * dyr[o];
    }
  } else {                                          // f32 (no scale)
    device const float* wf = (device const float*)w;
    for (int o = 0; o < O; o++) acc += wf[(long)o*I + i] * dyr[o];
  }
  dx[gid] += acc;
}

// t_xwt: C[s,o] = beta*C[s,o] + alpha * sum_k W[o,k] X[s,k]   (X @ W^T, f32)
kernel void t_xwt(device const float* W [[buffer(0)]], device const float* X [[buffer(1)]],
                  device float* C [[buffer(2)]],
                  constant int& S [[buffer(3)]], constant int& K [[buffer(4)]],
                  constant int& O [[buffer(5)]], constant float& alpha [[buffer(6)]],
                  constant float& beta [[buffer(7)]],
                  uint gid [[thread_position_in_grid]]) {
  if (gid >= (uint)(S*O)) return;
  int o = gid % O, s = gid / O;
  device const float* xr = X + (long)s*K; device const float* wr = W + (long)o*K;
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += wr[k]*xr[k];
  C[gid] = beta*C[gid] + alpha*acc;
}

// t_xw: C[s,j] = beta*C[s,j] + alpha * sum_k X[s,k] W[k,j]    (X @ W, f32)
kernel void t_xw(device const float* W [[buffer(0)]], device const float* X [[buffer(1)]],
                 device float* C [[buffer(2)]],
                 constant int& S [[buffer(3)]], constant int& K [[buffer(4)]],
                 constant int& J [[buffer(5)]], constant float& alpha [[buffer(6)]],
                 constant float& beta [[buffer(7)]],
                 uint gid [[thread_position_in_grid]]) {
  if (gid >= (uint)(S*J)) return;
  int j = gid % J, s = gid / J;
  device const float* xr = X + (long)s*K;
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += xr[k]*W[(long)k*J + j];
  C[gid] = beta*C[gid] + alpha*acc;
}

// t_outer: C[j,k] += alpha * sum_s P[s,j] Q[s,k]   (P^T @ Q, f32 accumulate)
kernel void t_outer(device const float* P [[buffer(0)]], device const float* Q [[buffer(1)]],
                    device float* C [[buffer(2)]],
                    constant int& S [[buffer(3)]], constant int& J [[buffer(4)]],
                    constant int& K [[buffer(5)]], constant float& alpha [[buffer(6)]],
                    uint gid [[thread_position_in_grid]]) {
  if (gid >= (uint)(J*K)) return;
  int k = gid % K, j = gid / K;
  float acc = 0.0f;
  for (int s = 0; s < S; s++) acc += P[(long)s*J + j] * Q[(long)s*K + k];
  C[gid] += alpha*acc;
}
)METAL";

struct ColiMetalTensor {
  id<MTLBuffer> w;      // weights (wrapped, zero-copy when page-aligned)
  id<MTLBuffer> s;      // scales
  id<MTLBuffer> b;      // affine bias (nil for existing QT formats)
  int fmt, scalar_fmt, affine;
  size_t I, O, group_size, wbytes, resident_bytes;
  const void *host_w, *host_s, *host_b;
  uint64_t meta_gen;   /* generation stamped by tensor_meta_add */
};

static void tensor_destroy(ColiMetalTensor *t) {
  if (!t) return;
  t->w=nil; t->s=nil; t->b=nil;
  delete t;
}

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_queue;
static void metal_wait_idle(void) {
  if (!g_queue) return;
  id<MTLCommandBuffer> cb=[g_queue commandBuffer];
  if (cb) { [cb commit]; [cb waitUntilCompleted]; }
}
static id<MTLComputePipelineState> g_gemv, g_iq2_xxs, g_iq2_gemm, g_moe_gemv, g_moe_silu, g_moe_silu_clamped, g_moe_fwht;
static id<MTLBuffer> g_iq2_grid, g_iq2_signs;
static bool g_iq2_width_ok;
static id<MTLBuffer> g_iq2_xq, g_iq2_dx, g_iq2_y;
static size_t g_iq2_xq_cap, g_iq2_dx_cap, g_iq2_y_cap;
// D3: one scratch output for every dispatch in a single command buffer. Grown
// on demand; this is the multi-dispatch path's only extra residency.
static id<MTLBuffer> g_iq2_ymulti;
static size_t g_iq2_ymulti_cap;
static std::mutex g_iq2_mtx;
static id<MTLComputePipelineState> g_affine_q4, g_affine_q8;
static int g_affine_width_ok;

// fmt=6: sign-bit buffers for the GPU FWHT, one per tile size, cached forever (a
// handful of sizes). The xorshift64* draw replicates quant.h e8_signs exactly —
// the metal-test fmt=6 oracle compares end-to-end against quant.h, so any drift
// between the two copies fails the build.
static void e8_signs_local(uint8_t *bits, int n) {
  uint64_t s = 417u + (uint64_t)n;
  for (int i = 0; i < (n+7)/8; i++) {
    s ^= s>>12; s ^= s<<25; s ^= s>>27;
    bits[i] = (uint8_t)((s*2685821657736338717ULL)>>56);
  }
}
static id<MTLBuffer> fwht_signs(int n) {
  static std::mutex mtx; static std::vector<std::pair<int, id<MTLBuffer>>> cache;
  std::lock_guard<std::mutex> lk(mtx);
  for (auto &p : cache) if (p.first == n) return p.second;
  std::vector<uint8_t> bits((n+7)/8);
  e8_signs_local(bits.data(), n);
  id<MTLBuffer> b = [g_dev newBufferWithBytes:bits.data() length:bits.size()
                                      options:MTLResourceStorageModeShared];
  cache.push_back({n, b});
  return b;
}
static id<MTLComputePipelineState> g_a_rms, g_a_rope, g_a_copy, g_a_qabs, g_a_score, g_a_smax, g_a_clat, g_a_ctx;
static id<MTLComputePipelineState> g_a_add, g_r_router, g_r_top8, g_r_top8p;
static id<MTLComputePipelineState> g_kv_rope, g_kv_clear;
static id<MTLComputePipelineState> g_kda_state;
static id<MTLComputePipelineState> g_kda_conv_silu, g_kda_l2_norm;
static int g_rtop8_par = 1;      // COLI_RTOP8 (default ON); COLI_RTOP8=0 opts out to the
                                  // serial kernel — see coli_metal_init.
static int g_rtop8_width_ok = 1; // hardware fact, independent of the policy gate above:
                                  // false if this device's threadExecutionWidth != 32.
                                  // Consulted by BOTH the engine dispatch site and the
                                  // standalone coli_metal_rtop8 runner, so no caller can
                                  // reach r_top8_par's 32-lane reduction on an unsafe
                                  // device even by explicitly requesting par=1.
static id<MTLComputePipelineState> g_t_tmul, g_t_xwt, g_t_xw, g_t_outer;   /* training (M6) */

/* C30e E1: one small metadata domain owns the paired count/byte snapshot.
 * Every add/remove/reset/read holds this lock for the pair only -- never across
 * encode, wait, host copies, owner drain, admission or another stats domain.
 * A generation is stamped on each counted handle so a free/unregister that runs
 * after a shutdown reset cannot subtract from the new (unsigned) totals. */
static std::mutex g_tensor_meta_mtx;
static size_t g_tensor_count, g_tensor_bytes;
static uint64_t g_tensor_gen = 1;
static unsigned g_tensor_meta_invalid;   /* current-generation underflow; test-visible */
static void tensor_meta_add(size_t bytes, uint64_t *stamp) {
  std::lock_guard<std::mutex> lk(g_tensor_meta_mtx);
  if (g_tensor_count == SIZE_MAX || g_tensor_bytes > SIZE_MAX - bytes) {
    ++g_tensor_meta_invalid;
    abort(); /* never publish a wrapped count/byte charge */
  }
  ++g_tensor_count; g_tensor_bytes += bytes;
  if (stamp) *stamp = g_tensor_gen;
}
static int tensor_meta_remove(size_t bytes, uint64_t stamp) {
  std::lock_guard<std::mutex> lk(g_tensor_meta_mtx);
  if (stamp != g_tensor_gen) return 0;          /* retired generation: reset owns it */
  if (!g_tensor_count || g_tensor_bytes < bytes) { ++g_tensor_meta_invalid; return 0; }
  --g_tensor_count; g_tensor_bytes -= bytes;
  return 1;
}
static void tensor_meta_snapshot(size_t *count, size_t *bytes) {
  std::lock_guard<std::mutex> lk(g_tensor_meta_mtx);
  if (count) *count = g_tensor_count;
  if (bytes) *bytes = g_tensor_bytes;
}
static void tensor_meta_reset(void) {
  std::lock_guard<std::mutex> lk(g_tensor_meta_mtx);
  if (g_tensor_gen == UINT64_MAX) { ++g_tensor_meta_invalid; abort(); }
  ++g_tensor_gen; g_tensor_count = 0; g_tensor_bytes = 0;
}
#ifdef COLI_METAL_LIFETIME_TEST
extern "C" unsigned coli_metal_test_tensor_meta_invalid(void) {
  std::lock_guard<std::mutex> lk(g_tensor_meta_mtx);
  return g_tensor_meta_invalid;
}
#endif
static uint64_t g_moe_ok, g_moe_fb, g_moe_experts;   // GPU blocks / CPU-fallback blocks / experts on GPU
static double g_t_setup, g_t_gpu, g_t_scatter, g_t_kernel;       // per-block time breakdown (seconds)
static const int TG = 128;
static MTLResourceOptions g_res_opts = MTLResourceStorageModeShared;   // COLI_METAL_UNTRACKED=1 adds HazardTrackingModeUntracked
#include <mach/mach_time.h>
static double mnow(){ static const auto tb=[] { mach_timebase_info_data_t info;
    mach_timebase_info(&info); return info; }();
  return (double)mach_absolute_time()*tb.numer/tb.denom/1e9; }

static std::mutex g_moe_stats_mtx;
extern "C" void coli_metal_moe_counts(uint64_t *ok, uint64_t *fb, uint64_t *ex) {
  std::lock_guard<std::mutex> lock(g_moe_stats_mtx);
  if(ok)*ok=g_moe_ok; if(fb)*fb=g_moe_fb; if(ex)*ex=g_moe_experts;
}
extern "C" void coli_metal_moe_times(double *setup, double *gpu, double *scatter) {
  std::lock_guard<std::mutex> lock(g_moe_stats_mtx);
  if(setup)*setup=g_t_setup; if(gpu)*gpu=g_t_gpu; if(scatter)*scatter=g_t_scatter;
}
extern "C" double coli_metal_moe_kernel_time(void){
  std::lock_guard<std::mutex> lock(g_moe_stats_mtx);
  return g_t_kernel;
}
/* C30e E1: keep attn timing/count adds and reads in one narrow domain.
 * Each getter still reads only its own fields; separate getter calls do not
 * represent one instant. */
static std::mutex g_attn_stats_mtx;
static uint64_t g_attn_ok; static double g_attn_wall, g_attn_kernel, g_attn_sched, g_attn_ksched;
static void attn_stats_add(double wall, double kernel, double sched, double ksched) {
  std::lock_guard<std::mutex> lk(g_attn_stats_mtx);
  ++g_attn_ok; g_attn_wall+=wall; g_attn_kernel+=kernel;
  g_attn_sched+=sched; g_attn_ksched+=ksched;
}
extern "C" void coli_metal_attn_counts(uint64_t *ok, double *wall, double *kernel){
  std::lock_guard<std::mutex> lk(g_attn_stats_mtx);
  if(ok)*ok=g_attn_ok; if(wall)*wall=g_attn_wall; if(kernel)*kernel=g_attn_kernel; }
extern "C" void coli_metal_attn_lat(double *ksched, double *gsched){
  std::lock_guard<std::mutex> lk(g_attn_stats_mtx);
  if(ksched)*ksched=g_attn_ksched; if(gsched)*gsched=g_attn_sched; }

// Registry of page-aligned host slabs wrapped zero-copy for the batched MoE path.
//
// An MTLBuffer retain is deliberately NOT the lifetime guarantee here: its bytes
// are caller-owned mmap/slot storage.  A resolve therefore acquires a lease on
// one exact registration while g_slab_mtx still says it is active.  Retirement
// leaves a retiring tombstone in the registry while waiting for just its
// leases (never while holding g_slab_mtx).  Command-buffer completion owns the
// final release, including the async MoE path.
enum class SlabState { Active, Retiring, Drained };
struct SlabRegistration {
  void *base; size_t len; id<MTLBuffer> buf; uint64_t generation;
  SlabState state = SlabState::Active;
  size_t leases = 0;
  std::mutex mtx;
  std::condition_variable drained;
};
struct Slab { std::shared_ptr<SlabRegistration> reg; };
static std::vector<Slab> g_slabs;
static std::mutex g_slab_mtx;   // expert_load registers slabs from parallel OpenMP threads
static uint64_t g_slab_generation;
// Serializes init, shutdown and registration, not dispatch. Shutdown closes the
// registry before draining; dispatch lifetime outside registered slabs remains a
// separate, unresolved backend-wide requirement.
static std::mutex g_registry_lifecycle_mtx;
static bool g_registry_closed = true; // guarded by g_slab_mtx
static size_t g_guarded_calls;
static std::condition_variable g_guarded_calls_drained;
static std::shared_mutex g_teardown_admission_mtx;
static bool g_shutdown_teardown_active=false;
static std::mutex g_shutdown_teardown_mtx;
static std::condition_variable g_shutdown_teardown_done;
// A guarded public call retains backend state through host output consumption,
// not merely until the GPU completion handler releases the mapping lease.
// Not all public backend operations are guarded yet.
struct BackendCallGuard {
  bool active = false;
  std::shared_lock<std::shared_mutex> admission;
  BackendCallGuard() {
    admission=std::shared_lock<std::shared_mutex>(g_teardown_admission_mtx);
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    if (!g_registry_closed) { ++g_guarded_calls; active=true; }
  }
  BackendCallGuard(const BackendCallGuard &) = delete;
  BackendCallGuard &operator=(const BackendCallGuard &) = delete;
  void detach_admission() {
    if (!active) return;
    // Keep g_guarded_calls unchanged: ownership transfers to the async handle.
    active=false;
  }
  ~BackendCallGuard() {
    if (!active) return;
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    if (--g_guarded_calls==0) g_guarded_calls_drained.notify_all();
  }
};

#ifdef COLI_METAL_LIFETIME_TEST
static std::mutex g_iq2_terminal_test_mtx;
static std::condition_variable g_iq2_terminal_test_cv;
static ColiMetalIq2TerminalTest g_iq2_terminal_test;
static unsigned g_iq2_terminal_test_after;
static bool g_iq2_terminal_test_resume;
#endif

struct SlabLease {
  std::shared_ptr<SlabRegistration> reg;
  id<MTLBuffer> buffer = nil;
  uintptr_t base = 0;
#ifdef COLI_METAL_LIFETIME_TEST
  bool watch_terminal_release = false; // armed only after the bag is moved to the command
#endif
  SlabLease() = default;
  SlabLease(const SlabLease &) = delete;
  SlabLease &operator=(const SlabLease &) = delete;
  SlabLease(SlabLease &&o) noexcept : reg(std::move(o.reg)), buffer(o.buffer), base(o.base) { o.buffer=nil; o.base=0; }
  SlabLease &operator=(SlabLease &&o) noexcept {
    if (this != &o) { release(); reg=std::move(o.reg); buffer=o.buffer; base=o.base; o.buffer=nil; o.base=0; }
    return *this;
  }
  ~SlabLease() { release(); }
  void release() {
    if (!reg) return;
    { std::lock_guard<std::mutex> lk(reg->mtx); if (--reg->leases == 0) reg->drained.notify_all(); }
#ifdef COLI_METAL_LIFETIME_TEST
    if (watch_terminal_release) {
      std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
      ++g_iq2_terminal_test.releases;
    }
#endif
    buffer=nil; base=0; reg.reset();
  }
};
struct SlabLeaseBag { std::vector<SlabLease> leases; };
static thread_local SlabLeaseBag *g_resolve_leases;
// A caller-held owner lease pins one exact registration across a composite
// operation (Metal attempt plus CPU fallback on the same mapping). It uses the
// same lease counter as GPU work, so unregister cannot drain and hand free
// permission to the owner until the caller releases it.
struct ColiMetalOwnerHold { SlabLease lease; };

// resolve() is only legal under a public dispatch scope.  It keeps the legacy
// buffer/offset call sites compact while making every such resolve contribute a
// lease that is transferred to the submitted command buffer.
struct SlabLeaseScope {
  SlabLeaseBag bag;
  SlabLeaseBag *prior;
  SlabLeaseScope() : prior(g_resolve_leases) { g_resolve_leases=&bag; }
  ~SlabLeaseScope() { g_resolve_leases=prior; }
};
static void lease_bag_submit(id<MTLCommandBuffer> cb, SlabLeaseBag *bag
#ifdef COLI_METAL_LIFETIME_TEST
                             , bool watch_terminal = false
#endif
                             ) {
  if (!cb || !bag || bag->leases.empty()) return;
  SlabLeaseBag *owned = new SlabLeaseBag();
  owned->leases.swap(bag->leases);
  [cb addCompletedHandler:^(id<MTLCommandBuffer> finished) {
#ifdef COLI_METAL_LIFETIME_TEST
    if (watch_terminal) {
      std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
      g_iq2_terminal_test.completed += finished.status == MTLCommandBufferStatusCompleted;
      g_iq2_terminal_test.device_errors += finished.status == MTLCommandBufferStatusError;
      for (auto &lease : owned->leases) lease.watch_terminal_release = true;
    }
#endif
    delete owned;
  }];
}

#ifdef COLI_METAL_LIFETIME_TEST
extern "C" void coli_metal_test_iq2_terminal_arm(unsigned nth) {
  std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
  g_iq2_terminal_test = {};
  g_iq2_terminal_test_after = nth;
  g_iq2_terminal_test_resume = false;
}
extern "C" int coli_metal_test_iq2_terminal_wait_pending(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_iq2_terminal_test_mtx);
  return g_iq2_terminal_test_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
      [] { return g_iq2_terminal_test.submitted_pending != 0; });
}
extern "C" void coli_metal_test_iq2_terminal_resume(void) {
  std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
  g_iq2_terminal_test_resume = true;
  g_iq2_terminal_test_cv.notify_all();
}
extern "C" ColiMetalIq2TerminalTest coli_metal_test_iq2_terminal_result(void) {
  std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
  return g_iq2_terminal_test;
}
static id<MTLSharedEvent> iq2_terminal_test_gate(id<MTLCommandBuffer> cb) {
  std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
  if (!cb || !g_iq2_terminal_test_after || --g_iq2_terminal_test_after) return nil;
  id<MTLSharedEvent> gate = [g_dev newSharedEvent];
  if (!gate) abort(); // fixture cannot exercise this interleaving
  [cb encodeWaitForEvent:gate value:1];
  return gate;
}
static void iq2_terminal_test_wait(id<MTLCommandBuffer> cb, id<MTLSharedEvent> gate) {
  if (!gate) return;
  {
    std::unique_lock<std::mutex> lk(g_iq2_terminal_test_mtx);
    MTLCommandBufferStatus status = cb.status;
    g_iq2_terminal_test.submitted_pending =
        status >= MTLCommandBufferStatusCommitted && status < MTLCommandBufferStatusCompleted;
    g_iq2_terminal_test_cv.notify_all();
    if (!g_iq2_terminal_test_cv.wait_for(lk, std::chrono::seconds(10),
        [] { return g_iq2_terminal_test_resume; })) abort();
  }
  gate.signaledValue = 1;
}
static MTLCommandBufferStatus iq2_terminal_test_status(id<MTLCommandBuffer> cb,
                                                      id<MTLSharedEvent> gate) {
  MTLCommandBufferStatus status = cb.status;
  if (!gate || status != MTLCommandBufferStatusCompleted) return status;
  std::lock_guard<std::mutex> lk(g_iq2_terminal_test_mtx);
  ++g_iq2_terminal_test.simulated;
  fprintf(stderr, "[metal test] IQ2 real Completed; injecting caller-visible Error\n");
  return MTLCommandBufferStatusError;
}
static MTLCommandBufferStatus iq2_terminal_test_submit(id<MTLCommandBuffer> cb,
                                                       SlabLeaseBag *bag, id<MTLSharedEvent> gate,
                                                       ColiIq2Result *result) {
  lease_bag_submit(cb, bag, gate != nil);
  [cb commit];
  result->submission = COLI_IQ2_SUBMITTED;
  iq2_terminal_test_wait(cb, gate);
  [cb waitUntilCompleted];
  return iq2_terminal_test_status(cb, gate);
}
#endif

static ColiIq2Terminal iq2_terminal_classify(MTLCommandBufferStatus status) {
  if (status == MTLCommandBufferStatusCompleted) return COLI_IQ2_TERMINAL_COMPLETED;
  if (status == MTLCommandBufferStatusError) return COLI_IQ2_TERMINAL_ERROR;
  return COLI_IQ2_TERMINAL_OTHER;
}
static void iq2_result_terminal(ColiIq2Result *r, MTLCommandBufferStatus actual,
                                 MTLCommandBufferStatus effective) {
  r->observed_terminal = iq2_terminal_classify(actual);
  r->effective_terminal = iq2_terminal_classify(effective);
  r->injected = actual == MTLCommandBufferStatusCompleted &&
                effective == MTLCommandBufferStatusError;
  r->publication = COLI_IQ2_NOT_PUBLISHED; /* no copy has started */
}

/* Deterministic race hook for the focused lifetime test.  It is deliberately
 * one-shot so an unrelated registration can prove forward progress while A is
 * paused.  No production path calls the enable entry point. */
static std::mutex g_test_hook_mtx;
static std::condition_variable g_test_hook_cv;
static bool g_test_hook_armed, g_test_hook_paused, g_test_hook_retired, g_test_hook_resume, g_test_hook_joiner, g_test_hook_closed;
#ifdef COLI_METAL_LIFETIME_TEST
static void *g_test_drain_base;
static size_t g_test_drain_leases;
static unsigned g_test_fail_iq2_after;
static unsigned g_test_fail_iq2_multi_after;
static int g_test_iq2_dispatch_failures;
static void *g_test_overlap_base, *g_test_overlap_existing;
static bool g_test_overlap_seen;
extern "C" void coli_metal_test_watch_registration_overlap(void *base, void *existing) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  g_test_overlap_base=base; g_test_overlap_existing=existing; g_test_overlap_seen=false;
}
extern "C" int coli_metal_test_registration_overlap_seen(void) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  return g_test_overlap_seen ? 1 : 0;
}
extern "C" void coli_metal_test_fail_next_iq2_dispatch(void) {
  coli_metal_test_fail_iq2_dispatch_after(1);
}
extern "C" void coli_metal_test_fail_iq2_dispatch_after(unsigned nth) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  g_test_fail_iq2_after=nth; g_test_iq2_dispatch_failures=0;
}
extern "C" void coli_metal_test_fail_iq2_multi_after(unsigned nth) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  g_test_fail_iq2_multi_after=nth; g_test_iq2_dispatch_failures=0;
}
extern "C" int coli_metal_test_iq2_dispatch_failures(void) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  return g_test_iq2_dispatch_failures;
}
extern "C" void coli_metal_test_watch_drain(void *base) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  g_test_drain_base=base; g_test_drain_leases=0;
}
extern "C" int coli_metal_test_wait_drain_leases(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  return g_test_hook_cv.wait_for(lk,std::chrono::milliseconds(timeout_ms),
                               [] { return g_test_drain_leases>0; }) ? 1 : 0;
}
#endif
static bool g_test_inject_moe_fault;   // harness-only; forces the end/fault terminal path
extern "C" void coli_metal_test_pause_before_commit(int enable) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx);
  g_test_hook_armed=enable!=0; g_test_hook_paused=false; g_test_hook_retired=false; g_test_hook_joiner=false; g_test_hook_closed=false; g_test_hook_resume=!enable;
  g_test_hook_cv.notify_all();
}
extern "C" int coli_metal_test_wait_paused(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  return g_test_hook_cv.wait_for(lk,std::chrono::milliseconds(timeout_ms),[] { return g_test_hook_paused; }) ? 1 : 0;
}
extern "C" int coli_metal_test_wait_retired(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  return g_test_hook_cv.wait_for(lk,std::chrono::milliseconds(timeout_ms),[] { return g_test_hook_retired; }) ? 1 : 0;
}
extern "C" int coli_metal_test_wait_retirement_joiner(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  return g_test_hook_cv.wait_for(lk,std::chrono::milliseconds(timeout_ms),[] { return g_test_hook_joiner; }) ? 1 : 0;
}
extern "C" int coli_metal_test_wait_registry_closed(unsigned timeout_ms) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  return g_test_hook_cv.wait_for(lk,std::chrono::milliseconds(timeout_ms),[] { return g_test_hook_closed; }) ? 1 : 0;
}
extern "C" void coli_metal_test_resume_before_commit(void) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx); g_test_hook_resume=true; g_test_hook_cv.notify_all();
}
extern "C" void coli_metal_test_inject_moe_fault(int enable) {
  std::lock_guard<std::mutex> lk(g_test_hook_mtx); g_test_inject_moe_fault = enable!=0;
}
static void test_pause_before_commit(void) {
  std::unique_lock<std::mutex> lk(g_test_hook_mtx);
  if (!g_test_hook_armed) return;
  g_test_hook_armed=false; g_test_hook_paused=true; g_test_hook_cv.notify_all();
  g_test_hook_cv.wait(lk,[] { return g_test_hook_resume; });
}

// ---- E5 experiment: COLI_METAL_RESSET=1 -- one persistent MTLResidencySet attached to
// g_queue (macOS 15+) replaces moe_submit's per-command-buffer useResource: loop over
// resolved expert weight/scale slabs. Allocation is untouched (same newBufferWithBytesNoCopy
// wrap as stock); only residency bookkeeping moves off the dispatch hot path -- see
// docs/experiments/e5-metal-residency-set.md for why skipping useResource: there is safe (read-only, indirectly-referenced
// buffers only; residency sets don't do hazard tracking, but nothing here relied on it).
// g_resset_obj is a bare `id` (holds id<MTLResidencySet>) so the global's declared type
// carries no availability annotation -- the protocol name only appears inside
// @available(macOS 15.0, *) guards below, keeping -Wunguarded-availability clean.
// @available is a runtime guard only: the compiler still resolves MTLResidencySet and its
// selectors against the SDK headers, which don't declare them before macOS 15 (#596).
// COLI_HAS_RESSET is the compile-time floor (helpers become no-ops below it); the @available
// guards stay on top so a macOS 15 SDK build still runs right on macOS 14. -DCOLI_HAS_RESSET=0
// forces the fallback branch on a modern SDK.
#ifndef COLI_HAS_RESSET
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#define COLI_HAS_RESSET 1
#else
#define COLI_HAS_RESSET 0
#endif
#endif
static id g_resset_obj;
static bool g_resset_enabled;   // COLI_METAL_RESSET=1, macOS 15 SDK+OS, and creation succeeded
static bool g_resset_dirty;     // addAllocation: calls pending commit; g_resset_mtx-guarded
// Set mutations + dirty flag get their OWN mutex. Registration takes the slab
// lock before this mutex to publish only after the residency add. No residency
// operation takes the slab lock while holding the residency mutex. Previously no
// live Metal call ran under the slab lock the parallel OMP loader threads contend on
// (E4's audit round 2 found exactly that shape -- mutex over a live Metal call -- as the
// leading suspect for its +12s expert-disk regression). g_slab_mtx keeps guarding g_slabs
// bookkeeping only, exactly as on stock.
static std::mutex g_resset_mtx;
static double g_t_resset_flush;   // sec committing pending adds in moe_submit (gate on only)

// Add a just-wrapped buffer to the set; commit deferred (an OMP loader burst batches into
// one commit at the next moe_submit instead of one per slab). Called by coli_metal_register
// before publishing under g_slab_mtx -- and the engine cannot dispatch an
// expert before the load that registers its slab returns, so any slab a given moe_submit
// can resolve() was added (and marked dirty) under g_resset_mtx strictly before that
// moe_submit's resset_flush() acquired the same mutex: the flush covers it. The slab-table
// ordering itself (register-before-resolve) is unchanged and stays under g_slab_mtx.
// Cost lands in the caller's existing expert-load accounting (t_ewait window in colibri.c);
// no separate counter for the add/remove side.
static void resset_add(id<MTLBuffer> b) {
  if (!g_resset_enabled) return;
#if COLI_HAS_RESSET
  std::lock_guard<std::mutex> lk(g_resset_mtx);
  if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_resset_obj addAllocation:b]; g_resset_dirty = true; }
#else
  (void)b;
#endif
}
// Remove + commit immediately, NOT deferred: the caller frees the underlying host memory
// right after coli_metal_unregister returns, so the removal must be applied before that --
// an uncommitted-but-still-resident allocation pointing at freed memory is a use-after-free
// risk the GPU could act on. Also runs outside g_slab_mtx (see g_resset_mtx above).
static void resset_remove(id<MTLBuffer> b) {
  if (!g_resset_enabled) return;
#if COLI_HAS_RESSET
  std::lock_guard<std::mutex> lk(g_resset_mtx);
  if (@available(macOS 15.0, *)) {
    id<MTLResidencySet> rs = (id<MTLResidencySet>)g_resset_obj;
    [rs removeAllocation:b]; [rs commit];
  }
  g_resset_dirty = false;   // commit above also flushes any pending adds
#else
  (void)b;
#endif
}
// Flush pending adds before moe_submit relies on the set alone for residency -- the only
// caller that skips per-buffer useResource: (see moe_submit below). Takes g_resset_mtx
// only, never g_slab_mtx; the happens-before argument lives at resset_add above.
static void resset_flush() {
  if (!g_resset_enabled) return;
#if COLI_HAS_RESSET
  std::lock_guard<std::mutex> lk(g_resset_mtx);
  if (!g_resset_dirty) return;
  if (@available(macOS 15.0, *)) { [(id<MTLResidencySet>)g_resset_obj commit]; }
  g_resset_dirty = false;
#endif
}
// Harness visibility for the flush cost, which sits OUTSIDE the moe_times setup/gpu
// breakdown (timed around resset_flush in moe_submit, before ts_start). Returns whether
// the set is active so colibri.c prints the METAL-RESSET line only when the gate is on --
// stock output stays byte-identical.
extern "C" int coli_metal_resset_stats(double *flush_s) {
  BackendCallGuard call;
  if (!call.active) { if (flush_s) *flush_s = 0; return 0; }
  std::lock_guard<std::mutex> lk(g_resset_mtx);
  if (flush_s) *flush_s = g_t_resset_flush;
  return g_resset_enabled ? 1 : 0;
}

// Persistent scratch buffers (grow-only) for the MoE pipeline.
static id<MTLBuffer> g_gg, g_uu, g_hh, g_xg; static size_t g_gg_cap, g_uu_cap, g_hh_cap, g_xg_cap;
static id<MTLBuffer> ensure(id<MTLBuffer> b, size_t *cap, size_t need) {
  if (b && *cap >= need) return b;
  *cap = need; return [g_dev newBufferWithLength:need options:g_res_opts];
}

static size_t fmt_bytes(int fmt, int I, int O) {
  if (fmt == 1) return (size_t)O * I;
  if (fmt == 2) return (size_t)O * ((I+1)/2);
  if (fmt == 3) return (size_t)O * ((I+3)/4);
  if (fmt == 4) return (size_t)O * ((I+1)/2);   // grouped int4: identical packed-nibble layout to fmt=2
  if (fmt == 8) return (size_t)O * I;           // fp8 e4m3: one raw byte/element, same as fmt=1
  return (size_t)O * I * sizeof(float);
}
// Grouped-int4 (fmt=4) scale-array size: one f32 per gsz-element group, per row -> O*ceil(I/gsz).
// fp8 (fmt=8) scale-array size: one f32 per 128x128 BLOCK -> ceil(O/128)*ceil(I/128) (2D,
// not per-row -- quant.h isn't included here, so the ceil-div is inlined rather than sharing
// colibri.c's qt_scale_bytes/fp8_format.h's fp8_nblk). The block is a fixed 128x128, so gs is
// ignored for fmt==8. f32 is this build's implemented scale
// ENCODING for fmt=8 (see quant.h/colibri.c) -- this file has no reason to know that a
// UE8M0 encoding exists at all: qt_resolve_fmt refuses it on the CPU read path before any
// tensor in that encoding could ever reach this Metal-side sizing helper.
static size_t fmt_scale_bytes(int fmt, int I, int O, int gs) {
  // fmt=0 is RAW f32: the weights are already in their final units, so there is no
  // scale array at all and callers legitimately pass scales == NULL (kimi_k3.c's
  // k3_matmul_f32 does, for the KDA fa/fb/bp projections). Returning the per-row
  // size below for fmt=0 made coli_metal_matmul wrap a NULL pointer, which segfaulted
  // inside newBufferWithBytes' memmove whenever O*4 was not a page multiple, and
  // silently produced a nil buffer (-> all-zero output) when it was. Must stay 0, and
  // mm_gemv must correspondingly not apply a scale for fmt=0.
  if (fmt == 0) return 0;
  if (fmt == 4) return (size_t)O * ((I + gs - 1) / gs) * sizeof(float);
  if (fmt == 6) return (size_t)O * ((I + gs - 1) / gs) * 2; // e8: 2-byte group scales
  if (fmt == 8) return (size_t)((O + 127) / 128) * (size_t)((I + 127) / 128) * sizeof(float); // fp8 block scales
  return (size_t)O * sizeof(float); // per-row scale, fmt 1/2/3 (dev catch-all; #790 rebase must keep this)
}

// Wrap host memory zero-copy if page-aligned, else copy into a shared buffer.
static id<MTLBuffer> wrap(const void *p, size_t n) {
  size_t pg = 16384; // Apple Silicon page
  if (((uintptr_t)p % pg) == 0 && (n % pg) == 0)
    return [g_dev newBufferWithBytesNoCopy:(void*)p length:n options:MTLResourceStorageModeShared deallocator:nil];
  return [g_dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared];
}

// Wrap-once cache for host buffers that live for the whole model (KDA state, conv windows,
// conv taps). These are re-used every token, so wrapping them on each call churns thousands
// of MTLBuffer objects. Keyed by host pointer, which is safe ONLY because these allocations
// are never freed or resized during inference. Do NOT use for per-forward transient buffers
// (qt/kt/tv/alpha/beta/oh) — their pointers get freed and reused.
static std::unordered_map<const void*, id<MTLBuffer>> g_wrap_cache;
static std::mutex g_wrap_cache_mu;
static id<MTLBuffer> wrap_persistent(const void *p, size_t n) {
  std::lock_guard<std::mutex> lk(g_wrap_cache_mu);
  auto it = g_wrap_cache.find(p);
  if (it != g_wrap_cache.end()) return it->second;
  id<MTLBuffer> b = wrap(p, n);
  if (b) g_wrap_cache[p] = b;
  return b;
}

extern "C" int coli_metal_init(void) {
  std::lock_guard<std::mutex> lifecycle(g_registry_lifecycle_mtx);
  if (g_dev) return 1;
  if (getenv("COLI_METAL_UNTRACKED") && atoi(getenv("COLI_METAL_UNTRACKED")))
    g_res_opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
  { const char *e = getenv("COLI_RTOP8");           // default ON; COLI_RTOP8=0 opts out
    if (e && atoi(e) == 0) g_rtop8_par = 0; }
  @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    // MTLCreateSystemDefaultDevice() resolves the *display* device, so it is nil with no
    // window-server session (ssh, CI, a launchd job) and on Intel Macs whose GPU is not the
    // system default -- the card is still there and MTLCopyAllDevices() enumerates it. Prefer
    // a non-low-power device, the same discrete>integrated ranking backend_vulkan.c applies,
    // so a dual-GPU Mac does not land on the iGPU.
    if (!g_dev) {
      NSArray<id<MTLDevice>> *all = MTLCopyAllDevices();     // NS_RETURNS_RETAINED, ARC releases
      for (id<MTLDevice> d in all) if (![d isLowPower]) { g_dev = d; break; }
      if (!g_dev && [all count]) g_dev = [all objectAtIndex:0];
    }
    if (!g_dev) return 0;
    g_queue = [g_dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:SHADER]
                                             options:nil error:&err];
    if (!lib) { fprintf(stderr, "[metal] shader compile failed: %s\n",
                        err ? [[err localizedDescription] UTF8String] : "?"); g_dev = nil; return 0; }
    g_gemv     = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mm_gemv"]   error:&err];
    g_moe_gemv = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_gemv"] error:&err];
    g_moe_silu = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_silu"] error:&err];
    g_moe_fwht = [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_fwht"] error:&err];
    auto P=[&](const char*n){ return [g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&err]; };
    g_iq2_xxs=P("mm_iq2_xxs_gemv");
    g_iq2_gemm=P("mm_iq2_xxs_gemm");
    g_moe_silu_clamped=P("moe_silu_clamped");
    g_affine_q4=P("mm_affine_q4"); g_affine_q8=P("mm_affine_q8");
    g_a_rms=P("a_rmsnorm"); g_a_rope=P("a_rope"); g_a_copy=P("a_copy");
    g_a_qabs=P("a_qabs"); g_a_score=P("a_score"); g_a_smax=P("a_smax"); g_a_clat=P("a_clat"); g_a_ctx=P("a_ctx");
    g_a_add=P("a_add"); g_r_router=P("r_router"); g_r_top8=P("r_top8"); g_r_top8p=P("r_top8_par");
    g_kv_rope=P("kv_rope"); g_kv_clear=P("kv_clear");
    g_kda_state=P("kda_state");
    g_kda_conv_silu=P("kda_conv_silu"); g_kda_l2_norm=P("kda_l2_norm");
    if(!g_a_add||!g_r_router||!g_r_top8||!g_r_top8p||!g_kv_rope||!g_kv_clear||!g_kda_state||!g_kda_conv_silu||!g_kda_l2_norm){ fprintf(stderr,"[metal] tail pipelines failed\n"); g_dev=nil; return 0; }
    if (!g_affine_q4 || !g_affine_q8) {
      fprintf(stderr,"[metal] MLX affine GEMV disabled: pipeline creation failed\n");
      g_affine_width_ok = 0;
    } else {
      g_affine_width_ok = [g_affine_q4 threadExecutionWidth] == 32 &&
                          [g_affine_q8 threadExecutionWidth] == 32;
      if (!g_affine_width_ok)
        fprintf(stderr,"[metal] MLX affine GEMV disabled: simd width Q4=%lu Q8=%lu, expected 32\n",
                (unsigned long)[g_affine_q4 threadExecutionWidth],
                (unsigned long)[g_affine_q8 threadExecutionWidth]);
    }
    // r_top8_par's reduction hardcodes SIMD width 32 (shuffle-down offsets 16..1, one
    // 32-thread threadgroup per row). True on all Apple Silicon shipped to date, but a
    // non-32-width device would reduce wrongly AND race multiple lane-0 writers, so this
    // is a hard safety fact (g_rtop8_width_ok), not just a policy default: it gates BOTH
    // the engine dispatch site and the standalone coli_metal_rtop8 runner (degrade-to-safe,
    // same pattern as the pool/ring fallbacks elsewhere) — no caller can opt back into an
    // unsafe reduction on such a device, even by explicitly requesting par=1.
    if ([g_r_top8p threadExecutionWidth] != 32) {
      g_rtop8_width_ok = 0;
      if (g_rtop8_par)
        fprintf(stderr, "[metal] COLI_RTOP8 parallel top-8 disabled: threadExecutionWidth=%lu "
                        "!= 32 (r_top8_par's reduction assumes 32-lane simdgroups) — serial "
                        "r_top8 in use\n", (unsigned long)[g_r_top8p threadExecutionWidth]);
      g_rtop8_par = 0;
    }
    g_t_tmul=P("t_tmul"); g_t_xwt=P("t_xwt"); g_t_xw=P("t_xw"); g_t_outer=P("t_outer");
    if(!g_t_tmul||!g_t_xwt||!g_t_xw||!g_t_outer){ fprintf(stderr,"[metal] training pipelines failed\n"); g_dev=nil; return 0; }
    if (!g_gemv || !g_moe_gemv || !g_moe_silu || !g_moe_silu_clamped || !g_moe_fwht || !g_a_rms || !g_a_rope || !g_a_copy ||
        !g_a_qabs || !g_a_score || !g_a_smax || !g_a_clat || !g_a_ctx) {
      fprintf(stderr, "[metal] pipeline failed\n"); g_dev = nil; return 0; }
    if (g_iq2_xxs) {
      g_iq2_width_ok=[g_iq2_xxs threadExecutionWidth]==32;
      g_iq2_grid=[g_dev newBufferWithBytes:GGML_IQ2XXS_GRID length:sizeof GGML_IQ2XXS_GRID options:g_res_opts];
      g_iq2_signs=[g_dev newBufferWithBytes:GGML_KSIGNS_IQ2XS length:sizeof GGML_KSIGNS_IQ2XS options:g_res_opts];
      if (!g_iq2_width_ok || !g_iq2_grid || !g_iq2_signs) {
        fprintf(stderr,"[metal] native IQ2_XXS GEMV unavailable: table buffers or SIMD width unsupported\n");
        g_iq2_xxs=nil; g_iq2_grid=nil; g_iq2_signs=nil;
      }
      if (!g_iq2_gemm)
        fprintf(stderr,"[metal] native IQ2_XXS batched GEMV unavailable: pipeline creation failed\n");
      else if ([g_iq2_gemm threadExecutionWidth] != 32) {
        fprintf(stderr,"[metal] native IQ2_XXS batched GEMV unavailable: SIMD width %lu != 32\n",
                (unsigned long)[g_iq2_gemm threadExecutionWidth]);
        g_iq2_gemm=nil;
      }
    } else {
      fprintf(stderr,"[metal] native IQ2_XXS GEMV unavailable: pipeline creation failed\n");
      g_iq2_gemm=nil;
    }
    // E5 experiment: COLI_METAL_RESSET=1 -- see g_resset_obj comment above.
    if (getenv("COLI_METAL_RESSET") && atoi(getenv("COLI_METAL_RESSET"))) {
#if COLI_HAS_RESSET
      if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 4096;   // hint only (internal array presize), not a hard limit
        NSError *rerr = nil;
        id<MTLResidencySet> rs = [g_dev newResidencySetWithDescriptor:rd error:&rerr];
        if (rs) {
          [g_queue addResidencySet:rs];
          g_resset_obj = rs; g_resset_enabled = true;
          fprintf(stderr, "[METAL] residency-set: on (macOS 15+, moe_submit skips per-buffer useResource:)\n");
        } else {
          fprintf(stderr, "[METAL] residency-set create failed: %s -- stock per-CB residency path\n",
                  rerr ? [[rerr localizedDescription] UTF8String] : "?");
        }
      } else {
        fprintf(stderr, "[METAL] COLI_METAL_RESSET=1 requested but OS < macOS 15 -- stock per-CB residency path\n");
      }
#else
      fprintf(stderr, "[METAL] COLI_METAL_RESSET=1 requested but this binary was built against a "
                      "macOS SDK < 15 (MTLResidencySet unavailable) -- stock per-CB residency path\n");
#endif
    }
  }
  { std::lock_guard<std::mutex> lk(g_slab_mtx); g_registry_closed=false; }
  return 1;
}

extern "C" size_t coli_metal_max_buffer_length(void) {
  BackendCallGuard call;
  return call.active ? (size_t)[g_dev maxBufferLength] : 0;
}

static bool stage_registration(void *base, size_t len, std::vector<Slab> &pending) {
  const size_t pg=16384;
  if (!g_dev || !base || !len || ((uintptr_t)base%pg)!=0 || (len%pg)!=0 ||
      len>UINTPTR_MAX-(uintptr_t)base) return 0;
  // Metal refuses a buffer longer than maxBufferLength; bounded callers must
  // split before reaching here. Checked rather than assumed so a caller can
  // fail closed with a precise reason instead of falling back silently.
  if (len > (size_t)[g_dev maxBufferLength]) return 0;
  const uintptr_t lo=(uintptr_t)base, hi=lo+len;
  for (const auto *table : {&g_slabs, &pending}) {
    for (const auto &s : *table) {
      const auto &r=s.reg; const uintptr_t rlo=(uintptr_t)r->base, rhi=rlo+r->len;
      /* Exact duplicate is idempotent. Replacement and partial overlap are
       * refused: either can invalidate an old caller-owned mapping. */
      if (lo==rlo && len==r->len)
        return r->state==SlabState::Active ? 1 : 0;
      if (lo < rhi && rlo < hi) {
#ifdef COLI_METAL_LIFETIME_TEST
        { std::lock_guard<std::mutex> test(g_test_hook_mtx);
          if (base==g_test_overlap_base && r->base==g_test_overlap_existing &&
              !pending.empty()) g_test_overlap_seen=true;
        }
#endif
        return 0;
      }
    }
  }
  id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:base length:len
                              options:g_res_opts deallocator:nil];
  if (!b) return false;
  auto r=std::make_shared<SlabRegistration>();
  r->base=base; r->len=len; r->buf=b; r->generation=++g_slab_generation;
  pending.push_back({std::move(r)});
  return true;
}
extern "C" int coli_metal_register_ranges(const ColiMetalRange *ranges, size_t count) {
  std::lock_guard<std::mutex> lifecycle(g_registry_lifecycle_mtx);
  std::lock_guard<std::mutex> lk(g_slab_mtx);
  if (g_registry_closed || !ranges || !count) return 0;
  std::vector<Slab> pending;
  try {
    for (size_t i=0; i<count; ++i)
      if (!stage_registration(ranges[i].base,ranges[i].len,pending)) return 0;
    if (pending.size()>g_slabs.max_size()-g_slabs.size()) return 0;
    size_t needed = g_slabs.size()+pending.size();
    if (needed > g_slabs.capacity()) {
      size_t growth = std::min(g_slabs.capacity(),g_slabs.max_size()-g_slabs.capacity());
      g_slabs.reserve(std::max(needed,g_slabs.capacity()+growth));
    }
  } catch (const std::bad_alloc &) { return 0; }
  for (auto &slab : pending) {
    resset_add(slab.reg->buf);
    g_slabs.push_back(std::move(slab));
  }
  return 1;
}
extern "C" int coli_metal_register_checked(void *base, size_t len) {
  ColiMetalRange range={base,len};
  return coli_metal_register_ranges(&range,1);
}
extern "C" void coli_metal_register(void *base, size_t len) {
  (void)coli_metal_register_checked(base,len);
}
extern "C" void coli_metal_unregister(void *base) {
  std::shared_ptr<SlabRegistration> r;
  bool retire_owner=false;
  {
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    for (size_t i=0;i<g_slabs.size();i++) if (g_slabs[i].reg->base==base) {
      r=g_slabs[i].reg;
      std::lock_guard<std::mutex> owner(r->mtx);
      if (r->state==SlabState::Active) {
        r->state=SlabState::Retiring; /* linearizes rejection of future leases */
        retire_owner=true;
        { std::lock_guard<std::mutex> test(g_test_hook_mtx); g_test_hook_retired=true; g_test_hook_cv.notify_all(); }
      }
      break; }
  }
  if (!r) return;
  if (!retire_owner) {
    { std::lock_guard<std::mutex> test(g_test_hook_mtx); g_test_hook_joiner=true; g_test_hook_cv.notify_all(); }
    std::unique_lock<std::mutex> owner(r->mtx);
    r->drained.wait(owner,[&]{ return r->state==SlabState::Drained; });
    return;
  }
  id<MTLBuffer> b=nil;
  { std::unique_lock<std::mutex> owner(r->mtx);
#ifdef COLI_METAL_LIFETIME_TEST
    { std::lock_guard<std::mutex> test(g_test_hook_mtx);
      if (g_test_drain_base==base) {
        g_test_drain_leases=r->leases;
        g_test_hook_cv.notify_all();
      }
    }
#endif
    r->drained.wait(owner,[&]{ return r->leases==0; });
    b=r->buf; r->buf=nil;
  }
  /* Completion released every GPU lease before return; owner may now free. */
  if (b) resset_remove(b);
  {
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    std::lock_guard<std::mutex> owner(r->mtx);
    r->state=SlabState::Drained;
    for (auto it=g_slabs.begin(); it!=g_slabs.end(); ++it)
      if (it->reg==r) { g_slabs.erase(it); break; }
    r->drained.notify_all();
  }
}
// Acquire one lease on the exact active registration containing [p,p+span).
// Shared by GPU resolve and caller owner holds so both count against the same
// unregister drain. Subtraction checks avoid host/GPU address overflow.
static SlabLease lease_range(const void *p, size_t span) {
  SlabLease lease;
  if (!p || !span) return lease;
  const uintptr_t u=(uintptr_t)p;
  std::lock_guard<std::mutex> lk(g_slab_mtx);
  if (g_registry_closed) return lease;
  for (auto &s : g_slabs) {
    const auto &r=s.reg; const uintptr_t b=(uintptr_t)r->base;
    if (r->len<=UINTPTR_MAX-b && u>=b && u-b<=r->len && span<=r->len-(u-b)) {
      std::lock_guard<std::mutex> owner(r->mtx);
      if (r->state!=SlabState::Active || !r->buf) return lease;
      ++r->leases; lease.reg=r; lease.buffer=r->buf; lease.base=b; break;
    }
  }
  return lease;
}
// Resolve a complete host range inside a registered slab to (buffer, gpuAddress).
static id<MTLBuffer> resolve(const void *p, size_t span, uint64_t *addr) {
  if (!p || !span || !addr || !g_resolve_leases) return nil;
  const uintptr_t u=(uintptr_t)p;
  SlabLease lease = lease_range(p, span);
  if (!lease.buffer) return nil;
  const uint64_t gpu_base=(uint64_t)[lease.buffer gpuAddress], offset=(uint64_t)(u-lease.base);
  const uint64_t buffer_len=(uint64_t)[lease.buffer length];
  if (offset>buffer_len || span>buffer_len-offset || offset>UINT64_MAX-gpu_base) return nil;
  const uint64_t resolved=gpu_base+offset;
  if ((uint64_t)(span-1)>UINT64_MAX-resolved) return nil;
  *addr=resolved;
  id<MTLBuffer> buffer=lease.buffer;
  g_resolve_leases->leases.push_back(std::move(lease));
  return buffer;
}
// Caller-facing owner lease. Returns NULL when the range is unresolved or
// admission is closed; the caller must release exactly once with
// coli_metal_owner_release. The mapping may not be freed before release.
extern "C" ColiMetalOwnerHold *coli_metal_owner_hold(void *base, size_t len) {
  SlabLease l = lease_range(base, len);
  if (!l.reg) return nullptr;
  ColiMetalOwnerHold *h = new ColiMetalOwnerHold();
  h->lease = std::move(l);
  return h;
}
extern "C" void coli_metal_owner_release(ColiMetalOwnerHold *h) { delete h; }

// Keep-alive spinner (COLI_METAL_SPIN=1): keeps trivial GPU work in flight so the GPU
// doesn't ramp its clock down between the engine's short per-layer bursts. Experiment to
// quantify how much of the observed submit latency is clock ramp-down.
#include <thread>
#include <atomic>
static std::atomic<bool> g_spin_run{false};
static std::atomic<bool> g_spin_active{false};
static std::mutex g_spin_control_mtx;
static std::mutex g_spin_mtx;
static std::condition_variable g_spin_cv;
static std::thread g_spin_thr;
extern "C" void coli_metal_spin_start(void) {
  BackendCallGuard call;
  if (!call.active) return;
  std::lock_guard<std::mutex> control(g_spin_control_mtx);
  if (!g_dev || g_spin_run.exchange(true)) return;
  g_spin_active.store(true);
  g_spin_thr = std::thread([]{
    id<MTLCommandQueue> q = [g_dev newCommandQueue];       // own queue: never blocks real work
    id<MTLBuffer> b = [g_dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    while (g_spin_run.load()) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb=[q commandBuffer];
        id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
        [e setComputePipelineState:g_moe_silu];
        [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:b offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      }
    }
    { std::lock_guard<std::mutex> lk(g_spin_mtx); g_spin_active.store(false); }
    g_spin_cv.notify_all();
  });
  // Keep joinable and let spin_stop/shutdown join it; the thread's own flag
  // observes stop requests and never accesses shared teardown state afterward.
}
extern "C" void coli_metal_spin_stop(void) {
  std::lock_guard<std::mutex> control(g_spin_control_mtx);
  g_spin_run.store(false);
  // Never tear down shared state merely because a timeout elapsed.
  std::unique_lock<std::mutex> lk(g_spin_mtx);
  g_spin_cv.wait(lk, [] { return !g_spin_active.load(); });
  if (g_spin_thr.joinable()) g_spin_thr.join();
}

extern "C" void coli_metal_shutdown(void) {
  std::lock_guard<std::mutex> lifecycle(g_registry_lifecycle_mtx);
  std::vector<void *> retiring;
  {
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    g_registry_closed=true;
    g_shutdown_teardown_active=true;
    for (const auto &s : g_slabs) retiring.push_back(s.reg->base);
    { std::lock_guard<std::mutex> test(g_test_hook_mtx); g_test_hook_closed=true; g_test_hook_cv.notify_all(); }
  }
  {
    std::unique_lock<std::mutex> lk(g_slab_mtx);
    g_guarded_calls_drained.wait(lk,[]{ return g_guarded_calls==0; });
  }
  std::unique_lock<std::shared_mutex> teardown(g_teardown_admission_mtx);
  coli_metal_spin_stop();
  // The regular retirement path also joins an unregister already in progress.
  // Never wait for leases under the registry lock.
  for (void *base : retiring) coli_metal_unregister(base);
  metal_wait_idle();
  {
    std::lock_guard<std::mutex> lk(g_wrap_cache_mu);
    g_wrap_cache.clear();
  }
#if COLI_HAS_RESSET
  if (g_resset_enabled) {
    if (@available(macOS 15.0, *)) { [g_queue removeResidencySet:(id<MTLResidencySet>)g_resset_obj]; }
  }
#endif
  g_resset_obj=nil; g_resset_enabled=false; g_resset_dirty=false;
  g_gemv=nil; g_iq2_xxs=nil; g_iq2_grid=nil; g_iq2_signs=nil; g_iq2_width_ok=false;
  g_iq2_xq=nil; g_iq2_dx=nil; g_iq2_y=nil;
  g_iq2_ymulti=nil;
  g_iq2_xq_cap=g_iq2_dx_cap=g_iq2_y_cap=0; g_iq2_ymulti_cap=0;
  g_iq2_gemm=nil;
  g_affine_q4=nil; g_affine_q8=nil; g_affine_width_ok=0;
  g_queue=nil; g_dev=nil;
  /* Retire every stamped handle before zeroing: a later free/unregister of a
   * pre-reset handle is ignored under the metadata lock instead of wrapping
   * the new unsigned totals. */
  tensor_meta_reset();
  {
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    g_shutdown_teardown_active=false;
  }
  g_shutdown_teardown_done.notify_all();
}
extern "C" int coli_metal_available(void) {
  BackendCallGuard call;
  return call.active;
}
// Read only while admitted. Dispatch already owns admission and may finish
// even after shutdown has closed the door to new callers.
static ColiMetalAffineCapability admitted_affine_capability(void) {
  if (!g_affine_q4 || !g_affine_q8)
    return COLI_METAL_AFFINE_CAP_PIPELINE_UNAVAILABLE;
  if (!g_affine_width_ok)
    return COLI_METAL_AFFINE_CAP_SIMD_WIDTH_UNSUPPORTED;
  return COLI_METAL_AFFINE_CAP_READY;
}
extern "C" ColiMetalAffineCapability coli_metal_affine_capability(void) {
  BackendCallGuard call;
  return call.active ? admitted_affine_capability() : COLI_METAL_AFFINE_CAP_NOT_INITIALIZED;
}
extern "C" int  coli_metal_affine_available(void) {
  return coli_metal_affine_capability() == COLI_METAL_AFFINE_CAP_READY;
}
extern "C" void coli_metal_stats(size_t *c, size_t *b) {
  /* A paired snapshot: the two values are read under one metadata lock, so a
   * concurrent add/remove/reset cannot produce a torn count/byte pair. */
  tensor_meta_snapshot(c,b);
}
extern "C" int  coli_metal_mem_info(size_t *used, size_t *total) {
  BackendCallGuard call;
  if (!call.active) return 0;
#ifdef COLI_METAL_LIFETIME_TEST
  test_pause_before_commit(); // fixture pauses after admission, before device reads
#endif
  if (used) *used = (size_t)[g_dev currentAllocatedSize];
  if (total) *total = (size_t)[g_dev recommendedMaxWorkingSetSize];
  return 1;
}

extern "C" int coli_metal_matmul(ColiMetalTensor **tp, float *y, const float *x,
                                 const void *weights, const float *scales,
                                 int fmt, int S, int I, int O, int gs) {
  BackendCallGuard call;
  if (!call.active) return 0;
  /* fmt==8 (fp8 passthrough) is an explicit allow-list entry, not folded into the 0..4
   * contiguous range check below: it is not adjacent to it. */
  if (!g_dev || fmt < 0 || (fmt > 4 && fmt != 8)) return 0;
  if(!weights||!x||!y) return 0;
  /* Fail CLOSED to the caller's CPU path if a format that NEEDS a scale array was
   * handed a NULL one, rather than letting wrap() memmove from address 0. Sized off
   * fmt_scale_bytes so the two can't drift: any format it reports bytes for must have
   * a real pointer behind them. (fmt=0 reports 0 bytes and is exempt by construction.) */
  if (!scales && fmt_scale_bytes(fmt, I, O, gs) != 0) {
    static bool warned = false;
    if (!warned) { warned = true;
      fprintf(stderr, "[metal] matmul: fmt=%d needs a scale array but scales==NULL; "
                      "falling back to CPU\n", fmt); }
    return 0;
  }
  @autoreleasepool {
    ColiMetalTensor *t = *tp;
    if (t && t->affine) return 0;
    if (!t) {
      t = new ColiMetalTensor();
      t->fmt = fmt; t->scalar_fmt = 0; t->affine = 0;
      t->I = I; t->O = O; t->group_size = (size_t)gs;
      t->host_w = weights; t->host_s = scales; t->host_b = NULL;
      t->wbytes = fmt_bytes(fmt, I, O); t->resident_bytes = t->wbytes;
      t->b = nil;
      t->w = wrap(weights, t->wbytes);
      { size_t sb=fmt_scale_bytes(fmt, I, O, gs); t->s=sb?wrap(scales,sb):0; }
      *tp = t;
      tensor_meta_add(t->resident_bytes, &t->meta_gen);
    }
    id<MTLBuffer> bx = [g_dev newBufferWithBytes:x length:(size_t)S*I*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [g_dev newBufferWithLength:(size_t)S*O*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_gemv];
    [e setBuffer:t->w offset:0 atIndex:0]; [e setBuffer:t->s offset:0 atIndex:1];
    [e setBuffer:bx offset:0 atIndex:2];   [e setBuffer:by offset:0 atIndex:3];
    int NT=S*O;
    [e setBytes:&S length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5];
    [e setBytes:&O length:4 atIndex:6]; [e setBytes:&fmt length:4 atIndex:7];
    [e setBytes:&NT length:4 atIndex:8]; [e setBytes:&gs length:4 atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)NT+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    memcpy(y, [by contents], (size_t)S*O*sizeof(float));
  }
  return 1;
}

struct AffineGemvParamsHost {
  uint32_t output_dim;
  uint32_t input_dim;
  uint32_t group_size;
  uint32_t scalar_format;
  uint32_t batch;
};
static_assert(sizeof(AffineGemvParamsHost) == 5*sizeof(uint32_t),
              "Metal affine parameter layout drift");

/* Shared encode/run body for the two affine entry points: the buffers are
 * either a resident handle's per-section wraps (offsets 0) or one whole-slot
 * buffer addressed by section byte offsets.  Synchronous; returns 0 on
 * any allocation, encoder, or command-buffer failure. */
static int affine_dispatch_run(id<MTLBuffer> wbuf, size_t woff,
                               id<MTLBuffer> sbuf, size_t soff,
                               id<MTLBuffer> bbuf, size_t boff,
                               float *y, const float *x, int batch,
                               const ColiAffineQuantizedView *view) {
  const size_t input_bytes=(size_t)batch*view->input_dim*sizeof(float);
  const size_t output_bytes=(size_t)batch*view->output_dim*sizeof(float);
  id<MTLBuffer> bx=[g_dev newBufferWithBytes:x length:input_bytes
                                      options:MTLResourceStorageModeShared];
  id<MTLBuffer> by=[g_dev newBufferWithLength:output_bytes
                                     options:MTLResourceStorageModeShared];
  if (!bx || !by) return 0;
  AffineGemvParamsHost p = {
    (uint32_t)view->output_dim, (uint32_t)view->input_dim,
    (uint32_t)view->group_size, (uint32_t)view->scalar_format,
    (uint32_t)batch
  };
  id<MTLCommandBuffer> cb=[g_queue commandBuffer];
  id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
  if (!cb || !e) return 0;
  [e setComputePipelineState:(view->format == COLI_AFFINE_MLX_Q4 ?
                              g_affine_q4 : g_affine_q8)];
  [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:wbuf offset:woff atIndex:1];
  [e setBuffer:sbuf offset:soff atIndex:2]; [e setBuffer:bbuf offset:boff atIndex:3];
  [e setBuffer:by offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
  [e dispatchThreads:MTLSizeMake(32,(NSUInteger)batch*view->output_dim,1)
      threadsPerThreadgroup:MTLSizeMake(32,1,1)];
  [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    fprintf(stderr,"[metal] affine GEMV command buffer failed (status=%ld): %s\n",
            (long)cb.status,
            cb.error ? [[cb.error localizedDescription] UTF8String] : "?");
    return 0;
  }
  memcpy(y,[by contents],output_bytes);
  return 1;
}

extern "C" int coli_metal_matmul_affine(ColiMetalTensor **tp,
                                         float *y, const float *x, int batch,
                                         const ColiAffineQuantizedView *view) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!tp || !y || !x || admitted_affine_capability()!=COLI_METAL_AFFINE_CAP_READY ||
      !coli_metal_affine_dispatch_supported(view,batch))
    return 0;
  @autoreleasepool {
    const unsigned bits=coli_affine_bits(view->format), per_word=32u/bits;
    const size_t groups=view->input_dim/view->group_size;
    const size_t wbytes=view->output_dim*(view->input_dim/per_word)*sizeof(uint32_t);
    const size_t scalar_bytes=view->output_dim*groups*
                              coli_affine_scalar_size(view->scalar_format);
    if (scalar_bytes > (SIZE_MAX-wbytes)/2)
      return 0;
    const size_t resident_bytes=wbytes+2*scalar_bytes;
    ColiMetalTensor *t=*tp;
    if (t && (!t->affine || t->fmt != (int)view->format ||
              t->scalar_fmt != (int)view->scalar_format ||
              t->I != view->input_dim || t->O != view->output_dim ||
              t->group_size != view->group_size ||
              t->host_w != view->weights || t->host_s != view->scales ||
              t->host_b != view->biases))
      return 0;
    const bool fresh=t==NULL;
    if (fresh) {
      id<MTLBuffer> bw=wrap(view->weights,wbytes);
      id<MTLBuffer> bs=wrap(view->scales,scalar_bytes);
      id<MTLBuffer> bb=wrap(view->biases,scalar_bytes);
      if (!bw || !bs || !bb) return 0;
      t=new ColiMetalTensor();
      t->w=bw; t->s=bs; t->b=bb;
      t->fmt=(int)view->format; t->scalar_fmt=(int)view->scalar_format;
      t->affine=1; t->I=view->input_dim; t->O=view->output_dim;
      t->group_size=view->group_size; t->wbytes=wbytes;
      t->resident_bytes=resident_bytes;
      t->host_w=view->weights; t->host_s=view->scales; t->host_b=view->biases;
    }

    if (!affine_dispatch_run(t->w, 0, t->s, 0, t->b, 0, y, x, batch, view)) {
      if (fresh) tensor_destroy(t);
      return 0;
    }
    if (fresh) {
      *tp=t;
      tensor_meta_add(t->resident_bytes, &t->meta_gen);
    }
  }
  return 1;
}

// ---- Whole-slot buffers for bounded, refillable qpack expert slots ----
// One MTLBuffer per slot, wrapped zero-copy EXACTLY once; the pool refills the
// same host memory with different experts, and dispatches address the weight,
// scale, and bias sections by byte offset inside the registered buffer.  The
// zero-copy wrap is mandatory, not best-effort: the copying fallback in wrap()
// would snapshot the first fill and silently detach the GPU from every later
// refill, which is exactly the stale-projection hazard the whole-slot
// buffers exist to remove.
struct ColiMetalSlotBuffer {
  id<MTLBuffer> buf;
  void *base;
  size_t len;
  uint64_t meta_gen;   /* generation stamped by tensor_meta_add */
};

extern "C" ColiMetalSlotBuffer *coli_metal_slot_register(void *base, size_t len) {
  BackendCallGuard call;
  if (!call.active) return NULL;
  const size_t pg = 16384;   // Apple page: newBufferWithBytesNoCopy contract
  if (!g_dev || !base || !len) return NULL;
  if (((uintptr_t)base % pg) != 0 || (len % pg) != 0) return NULL;
  id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:base length:len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (!b) return NULL;
  ColiMetalSlotBuffer *s = new ColiMetalSlotBuffer();
  s->buf = b; s->base = base; s->len = len;
  tensor_meta_add(len, &s->meta_gen);
  return s;
}

extern "C" void coli_metal_slot_unregister(ColiMetalSlotBuffer *slot) {
  if (!slot) return;
  {
    std::unique_lock<std::mutex> lk(g_slab_mtx);
    g_shutdown_teardown_done.wait(lk,[]{ return !g_shutdown_teardown_active; });
  }
  std::unique_lock<std::shared_mutex> admission(g_teardown_admission_mtx);
  {
    std::unique_lock<std::mutex> lk(g_slab_mtx);
    g_guarded_calls_drained.wait(lk,[]{ return g_guarded_calls==0; });
  }
  metal_wait_idle();
  tensor_meta_remove(slot->len, slot->meta_gen);
  slot->buf = nil;
  delete slot;
}

extern "C" int coli_metal_matmul_affine_slot(ColiMetalSlotBuffer *slot,
                                             size_t weights_offset,
                                             size_t scales_offset,
                                             size_t biases_offset,
                                             float *y, const float *x, int batch,
                                             const ColiAffineQuantizedView *view) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!slot || !slot->buf || !y || !x || admitted_affine_capability()!=COLI_METAL_AFFINE_CAP_READY ||
      !coli_metal_affine_dispatch_supported(view,batch))
    return 0;
  @autoreleasepool {
    const unsigned bits=coli_affine_bits(view->format), per_word=32u/bits;
    const size_t groups=view->input_dim/view->group_size;
    const size_t wbytes=view->output_dim*(view->input_dim/per_word)*sizeof(uint32_t);
    const size_t scalar_bytes=view->output_dim*groups*
                              coli_affine_scalar_size(view->scalar_format);
    /* Every section must lie inside the registered slot, and the weight words
     * must land 4-byte aligned (base is page-aligned; the kernel casts each
     * row to device const uint*). */
    if (weights_offset % 4 != 0) return 0;
    if (weights_offset > slot->len || wbytes > slot->len - weights_offset)
      return 0;
    if (scales_offset > slot->len || scalar_bytes > slot->len - scales_offset)
      return 0;
    if (biases_offset > slot->len || scalar_bytes > slot->len - biases_offset)
      return 0;
    /* Tripwire: the descriptor must describe THIS slot's current fill.  A
     * view carried across a refill (or aimed at another slot) disagrees with
     * base+offset and is refused instead of dispatched. */
    const unsigned char *base=(const unsigned char *)slot->base;
    if (view->weights != base + weights_offset ||
        view->scales != base + scales_offset ||
        view->biases != base + biases_offset)
      return 0;
    return affine_dispatch_run(slot->buf, weights_offset,
                               slot->buf, scales_offset,
                               slot->buf, biases_offset, y, x, batch, view);
  }
}

// ---- fused decode attention scratch (GLM-5.2 dims) ----
enum { AH=6144, AHEADS=64, AQLORA=2048, AKVL=512, AROPE=64, AVH=256, AQH=256, ANOPE=192, AROWSH=448, AHQH=AHEADS*AQH, AHVH=AHEADS*AVH, AMAXS=4 };
static id<MTLBuffer> ax_,aqr_,aqf_,acomp_,aqabs_,ascore_,aclat_,actx_,aout_,aqaln_,akvaln_; static size_t ascore_cap;
static size_t ax_cap,aqr_cap,aqf_cap,acomp_cap,aqabs_cap,aclat_cap,actx_cap,aout_cap;
static id<MTLBuffer> axr_,anrm_,ash1_,ash2_,ashout_,asig_,aidx_,aw_,akeff_;   // full-layer tail (AMAXS-sized)
static void attn_scratch_init(){
  if(ax_) return;
  auto L=[&](size_t n){ return [g_dev newBufferWithLength:n*AMAXS options:g_res_opts]; };
  axr_=L(AH*4); anrm_=L(AH*4); ash1_=L(2048*4); ash2_=L(2048*4); ashout_=L(AH*4);
  asig_=L(256*4); aidx_=L(8*4); aw_=L(8*4); akeff_=L(4);
  aqaln_=[g_dev newBufferWithLength:AQLORA*4 options:g_res_opts];
  akvaln_=[g_dev newBufferWithLength:AKVL*4 options:g_res_opts];
}
static void attn_scratch_reserve(int S, int T){
  attn_scratch_init();
  ax_=ensure(ax_,&ax_cap,(size_t)S*AH*4);
  aqr_=ensure(aqr_,&aqr_cap,(size_t)S*AQLORA*4);
  aqf_=ensure(aqf_,&aqf_cap,(size_t)S*AHQH*4);
  acomp_=ensure(acomp_,&acomp_cap,(size_t)S*(AKVL+AROPE)*4);
  aqabs_=ensure(aqabs_,&aqabs_cap,(size_t)S*AHEADS*AKVL*4);
  ascore_=ensure(ascore_,&ascore_cap,(size_t)S*AHEADS*T*4);
  aclat_=ensure(aclat_,&aclat_cap,(size_t)S*AHEADS*AKVL*4);
  actx_=ensure(actx_,&actx_cap,(size_t)S*AHVH*4);
  aout_=ensure(aout_,&aout_cap,(size_t)S*AH*4);
}
// y[S,O] = quantized-weight(w) applied to xin[S,I]. Weights are registered (page-aligned,
// zero-copy) at model load; resolve to (buffer,offset). Returns false to fall back to CPU.
// gs: fmt=4 group size (ignored for fmt!=4; callers pass QT.gs, which is 0 for non-grouped
// tensors -- harmless, since the shader only reads it when fmt==4).
static bool bind_gemv(id<MTLComputeCommandEncoder> e, const void* w, const float* s, int fmt, int gs, int I, int O,
                      id<MTLBuffer> xin, id<MTLBuffer> yout, int S){
  const size_t wbytes=fmt_bytes(fmt,I,O), sbytes=fmt_scale_bytes(fmt,I,O,gs);
  if (!wbytes || !sbytes) return false;
  uint64_t wa=0,sa=0; id<MTLBuffer> wb=resolve(w,wbytes,&wa); id<MTLBuffer> sb=resolve(s,sbytes,&sa);
  if(!wb||!sb) return false;
  size_t woff=wa-(uint64_t)[wb gpuAddress], soff=sa-(uint64_t)[sb gpuAddress];
  [e useResource:wb usage:MTLResourceUsageRead]; [e useResource:sb usage:MTLResourceUsageRead];
  [e setComputePipelineState:g_gemv];
  [e setBuffer:wb offset:woff atIndex:0]; [e setBuffer:sb offset:soff atIndex:1];
  [e setBuffer:xin offset:0 atIndex:2]; [e setBuffer:yout offset:0 atIndex:3];
  int NT=S*O;
  [e setBytes:&S length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5]; [e setBytes:&O length:4 atIndex:6]; [e setBytes:&fmt length:4 atIndex:7];
  [e setBytes:&NT length:4 atIndex:8]; [e setBytes:&gs length:4 atIndex:9];
  [e dispatchThreadgroups:MTLSizeMake(((size_t)NT+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  return true;
}

// Weight-pointer bundle for one layer's attention (+optional layer tail). All pointers
// must be inside registered allocations. *_gs: fmt=4 group size for the corresponding
// weight (0 if that weight isn't grouped). kv_b never flows through bind_gemv -- a_qabs/
// a_ctx dequantize it inline via a_deqrow, which is fmt/gs-aware (fmt=2 per-row, fmt=4
// grouped along A_KVL); kvb_gs is that group size (0 for fmt=2).
typedef struct {
  const void *qa_w; const float *qa_s; int qa_fmt; int qa_gs; const float *qa_ln;
  const void *qb_w; const float *qb_s; int qb_fmt; int qb_gs;
  const void *kva_w; const float *kva_s; int kva_fmt; int kva_gs; const float *kva_ln;
  const void *kvb_w; const float *kvb_s; int kvb_fmt; int kvb_gs;
  const void *o_w;  const float *o_s;  int o_fmt; int o_gs;
} AttnW;

// Phase 1: projections (qa, kva, qb, RMS, RoPE, qabs) for all S rows.
// Reads ax_[S*AH], writes aqr_[S*AQLORA], acomp_[S*(AKVL+AROPE)], aqf_[S*AHQH], aqabs_[S*AHEADS*AKVL].
// Also writes Lc (keys) and Rc (rope keys) into the KV cache at pos_base.
static bool encode_attn_projections(id<MTLComputeCommandEncoder> e, const AttnW *W,
                             id<MTLBuffer> Lb, size_t loff, id<MTLBuffer> Rb, size_t roff,
                             id<MTLBuffer> kvbW, size_t kvbwoff, id<MTLBuffer> kvbS, size_t kvbsoff,
                             int S, int pos_base, float eps, float theta) {
    memcpy([aqaln_ contents],W->qa_ln,AQLORA*4); memcpy([akvaln_ contents],W->kva_ln,AKVL*4);
    size_t Loff=loff+(size_t)pos_base*AKVL*4, Roff=roff+(size_t)pos_base*AROPE*4;
    auto BAR=[&]{ [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto rms=[&](id<MTLBuffer> b,size_t off,id<MTLBuffer> w,int n,int nrows){ [e setComputePipelineState:g_a_rms];
      [e setBuffer:b offset:off atIndex:0]; [e setBuffer:w offset:0 atIndex:1]; [e setBytes:&n length:4 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(nrows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; };
    auto rope=[&](id<MTLBuffer> b,size_t off,int base,int rs,int hs,int nh){ [e setComputePipelineState:g_a_rope]; [e setBuffer:b offset:off atIndex:0];
      [e setBytes:&base length:4 atIndex:1]; [e setBytes:&rs length:4 atIndex:2]; [e setBytes:&hs length:4 atIndex:3]; [e setBytes:&nh length:4 atIndex:4]; [e setBytes:&pos_base length:4 atIndex:5]; [e setBytes:&theta length:4 atIndex:6];
      [e dispatchThreads:MTLSizeMake((size_t)S*nh*(AROPE/2),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; };
    auto cpy=[&](int off,id<MTLBuffer> dst,size_t doff,int n){ int ss=AKVL+AROPE; [e setComputePipelineState:g_a_copy];
      [e setBuffer:acomp_ offset:0 atIndex:0]; [e setBytes:&off length:4 atIndex:1]; [e setBytes:&ss length:4 atIndex:2];
      [e setBuffer:dst offset:doff atIndex:3]; [e setBytes:&n length:4 atIndex:4]; [e setBytes:&n length:4 atIndex:5];
      [e dispatchThreads:MTLSizeMake((size_t)S*n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; };
    bind_gemv(e,W->qa_w,W->qa_s,W->qa_fmt,W->qa_gs,AH,AQLORA,ax_,aqr_,S);
    bind_gemv(e,W->kva_w,W->kva_s,W->kva_fmt,W->kva_gs,AH,AKVL+AROPE,ax_,acomp_,S); BAR();
    rms(aqr_,0,aqaln_,AQLORA,S); cpy(0,Lb,Loff,AKVL); cpy(AKVL,Rb,Roff,AROPE); BAR();
    bind_gemv(e,W->qb_w,W->qb_s,W->qb_fmt,W->qb_gs,AQLORA,AHQH,aqr_,aqf_,S); rms(Lb,Loff,akvaln_,AKVL,S); rope(Rb,Roff,0,AROPE,0,1); BAR();
    rope(aqf_,0,ANOPE,AHQH,AQH,AHEADS); BAR();
    [e setComputePipelineState:g_a_qabs]; [e setBuffer:kvbW offset:kvbwoff atIndex:0]; [e setBuffer:kvbS offset:kvbsoff atIndex:1]; [e setBuffer:aqf_ offset:0 atIndex:2]; [e setBuffer:aqabs_ offset:0 atIndex:3];
    [e setBytes:&W->kvb_fmt length:4 atIndex:4]; [e setBytes:&W->kvb_gs length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake((size_t)S*AHEADS*AKVL,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    return true;
}
// Phase 2: chunked attention core for one chunk of ch rows (starting at r0 within the S-row batch).
// Reads aqabs_[r0*AHEADS*AKVL], aqf_[r0*AHQH], Lb, Rb, kvbW, kvbS.
// Writes actx_[r0*AHVH] (accumulated into the S-row ctx buffer).
// Intermediate: ascore_[ch*AHEADS*T], aclat_[ch*AHEADS*AKVL] (per chunk, ephemeral).
// T = total keys in the KV cache (pos_base_global + S_total). pos_base here = pos_base_global + r0
// so that the score kernel's per-row causal length (pos - t + 1) is correct for this chunk.
static bool encode_attn_core_chunk(id<MTLComputeCommandEncoder> e,
                             id<MTLBuffer> Lb, size_t loff, id<MTLBuffer> Rb, size_t roff,
                             id<MTLBuffer> kvbW, size_t kvbwoff, id<MTLBuffer> kvbS, size_t kvbsoff,
                             int r0, int ch, int T, int pos_base, float ascale,
                             int kvb_fmt, int kvb_gs) {
    size_t qabs_off=(size_t)r0*AHEADS*AKVL*4, qf_off=(size_t)r0*AHQH*4, ctx_off=(size_t)r0*AHVH*4;
    int PB=pos_base;
    auto BAR=[&]{ [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    [e setComputePipelineState:g_a_score]; [e setBuffer:aqabs_ offset:qabs_off atIndex:0];
    [e setBuffer:Lb offset:loff atIndex:1]; [e setBuffer:Rb offset:roff atIndex:2]; [e setBuffer:aqf_ offset:qf_off atIndex:3];
    [e setBuffer:ascore_ offset:0 atIndex:4]; [e setBytes:&T length:4 atIndex:5]; [e setBytes:&ascale length:4 atIndex:6]; [e setBytes:&PB length:4 atIndex:7];
    [e dispatchThreads:MTLSizeMake((size_t)ch*AHEADS*T,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    [e setComputePipelineState:g_a_smax]; [e setBuffer:ascore_ offset:0 atIndex:0]; [e setBytes:&T length:4 atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((size_t)ch*AHEADS,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    [e setComputePipelineState:g_a_clat]; [e setBuffer:ascore_ offset:0 atIndex:0]; [e setBuffer:Lb offset:loff atIndex:1]; [e setBuffer:aclat_ offset:0 atIndex:2]; [e setBytes:&T length:4 atIndex:3];
    [e dispatchThreads:MTLSizeMake((size_t)ch*AHEADS*AKVL,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    [e setComputePipelineState:g_a_ctx]; [e setBuffer:kvbW offset:kvbwoff atIndex:0]; [e setBuffer:kvbS offset:kvbsoff atIndex:1]; [e setBuffer:aclat_ offset:0 atIndex:2]; [e setBuffer:actx_ offset:ctx_off atIndex:3];
    [e setBytes:&kvb_fmt length:4 atIndex:4]; [e setBytes:&kvb_gs length:4 atIndex:5];
    [e dispatchThreads:MTLSizeMake((size_t)ch*AHEADS*AVH,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    return true;
}
// Old monolithic encode_attention: projections + core + output GEMV in one call.
// Used by the S<=4 decode path and as a building block for larger S.
static bool encode_attention(id<MTLComputeCommandEncoder> e, const AttnW *W,
                             id<MTLBuffer> Lb, size_t loff, id<MTLBuffer> Rb, size_t roff,
                             id<MTLBuffer> kvbW, size_t kvbwoff, id<MTLBuffer> kvbS, size_t kvbsoff,
                             int S, int T, int pos_base, float eps, float theta, float ascale) {
    if(!encode_attn_projections(e,W,Lb,loff,Rb,roff,kvbW,kvbwoff,kvbS,kvbsoff,S,pos_base,eps,theta)) return false;
    if(!encode_attn_core_chunk(e,Lb,loff,Rb,roff,kvbW,kvbwoff,kvbS,kvbsoff,0,S,T,pos_base,ascale,W->kvb_fmt,W->kvb_gs)) return false;
    bind_gemv(e,W->o_w,W->o_s,W->o_fmt,W->o_gs,AHVH,AH,actx_,aout_,S);
    return true;
}
// Resolve Lc/Rc + kv_b (+pre-check the projection weights). Returns false -> CPU fallback.
static bool resolve_attn(const AttnW *W, float *Lc, float *Rc,
                         id<MTLBuffer> *Lb, size_t *loff, id<MTLBuffer> *Rb, size_t *roff,
                         id<MTLBuffer> *kvbW, size_t *kvbwoff, id<MTLBuffer> *kvbS, size_t *kvbsoff,
                         int T) {
    const size_t kvb_rows=(size_t)AHEADS*AROWSH;
    uint64_t la=0,ra=0,kva=0,ksa=0;
    *Lb=resolve(Lc,(size_t)T*AKVL*sizeof(float),&la);
    *Rb=resolve(Rc,(size_t)T*AROPE*sizeof(float),&ra);
    *kvbW=resolve(W->kvb_w,fmt_bytes(W->kvb_fmt,AKVL,(int)kvb_rows),&kva);
    *kvbS=resolve(W->kvb_s,fmt_scale_bytes(W->kvb_fmt,AKVL,(int)kvb_rows,W->kvb_gs),&ksa);
    if(!*Lb||!*Rb||!*kvbW||!*kvbS) return false;
    const struct { const void *p; size_t n; } ws[]={
      {W->qa_w,fmt_bytes(W->qa_fmt,AH,AQLORA)},
      {W->qa_s,fmt_scale_bytes(W->qa_fmt,AH,AQLORA,W->qa_gs)},
      {W->qb_w,fmt_bytes(W->qb_fmt,AQLORA,AHQH)},
      {W->qb_s,fmt_scale_bytes(W->qb_fmt,AQLORA,AHQH,W->qb_gs)},
      {W->kva_w,fmt_bytes(W->kva_fmt,AH,AKVL+AROPE)},
      {W->kva_s,fmt_scale_bytes(W->kva_fmt,AH,AKVL+AROPE,W->kva_gs)},
      {W->o_w,fmt_bytes(W->o_fmt,AHVH,AH)},
      {W->o_s,fmt_scale_bytes(W->o_fmt,AHVH,AH,W->o_gs)}
    };
    for (const auto &v : ws) { uint64_t d=0; if(!v.n || !resolve(v.p,v.n,&d)) return false; }
    *loff=la-(uint64_t)[*Lb gpuAddress]; *roff=ra-(uint64_t)[*Rb gpuAddress];
    *kvbwoff=kva-(uint64_t)[*kvbW gpuAddress]; *kvbsoff=ksa-(uint64_t)[*kvbS gpuAddress];
    return true;
}

extern "C" int coli_metal_attn_decode(const float* x,
    const void* qa_w,const float* qa_s,int qa_fmt,int qa_gs,const float* qa_ln,
    const void* qb_w,const float* qb_s,int qb_fmt,int qb_gs,
    const void* kva_w,const float* kva_s,int kva_fmt,int kva_gs,const float* kva_ln,
    const void* kvb_w,const float* kvb_s,int kvb_fmt,int kvb_gs,
    const void* o_w,const float* o_s,int o_fmt,int o_gs,
    float* Lc,float* Rc,int S,int pos_base,int st0,float eps,float theta,float ascale,float* out){
  BackendCallGuard call;
  if (!call.active) return 0;
  if(!g_dev) return 0;
  if(st0!=0 || S<1) return 0;     // partial-KV -> CPU (S no longer capped)
  SlabLeaseScope lease_scope;
  int T=pos_base+S;
  @autoreleasepool {
    attn_scratch_init();
    AttnW W={qa_w,qa_s,qa_fmt,qa_gs,qa_ln,qb_w,qb_s,qb_fmt,qb_gs,kva_w,kva_s,kva_fmt,kva_gs,kva_ln,kvb_w,kvb_s,kvb_fmt,kvb_gs,o_w,o_s,o_fmt,o_gs};
    id<MTLBuffer> Lb,Rb,kvbW,kvbS; size_t loff,roff,kvbwoff,kvbsoff;
    if(!resolve_attn(&W,Lc,Rc,&Lb,&loff,&Rb,&roff,&kvbW,&kvbwoff,&kvbS,&kvbsoff,T)) return 0;

    // One command buffer: projections + attention core + output GEMV in a single encoder,
    // ordered by memory barriers — for both the S<=4 decode path and S>4 prefill. The earlier
    // three-command-buffer split (projections/core/output as separate commit+wait buffers)
    // corrupted cross-buffer state and forked greedy output from the first prefill token; doing
    // it in one encoder is token-exact vs the CPU absorbed path. Guard: a single a_score dispatch
    // is S*AHEADS*T threads — cap it under ~2^30 and fall back to CPU for giant prompts
    // (in-encoder row-chunking to restore GPU coverage above the cap is a follow-up).
    if((int64_t)S*AHEADS*T >= (1LL<<30)) return 0;   // too large for one dispatch -> CPU
    attn_scratch_reserve(S,T);
    memcpy([ax_ contents],x,(size_t)S*AH*4);
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e useResource:Lb usage:MTLResourceUsageRead|MTLResourceUsageWrite]; [e useResource:Rb usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    [e useResource:kvbW usage:MTLResourceUsageRead]; [e useResource:kvbS usage:MTLResourceUsageRead];
    if(!encode_attention(e,&W,Lb,loff,Rb,roff,kvbW,kvbwoff,kvbS,kvbsoff,S,T,pos_base,eps,theta,ascale)) return 0;
    double tc=mnow();
    [e endEncoding]; lease_bag_submit(cb,&lease_scope.bag); [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] attn cmdbuf error: %s\n", cb.error?[[cb.error localizedDescription]UTF8String]:"?"); return 0; }
    /* Timestamps are captured before the narrow lock; no Metal query is made
     * while holding it. */
    double a_wall = mnow()-tc, a_kernel = [cb GPUEndTime]-[cb GPUStartTime];
    double a_sched = [cb GPUStartTime]-[cb kernelStartTime], a_ksched = [cb kernelStartTime]-tc;
    attn_stats_add(a_wall,a_kernel,a_sched,a_ksched);
    memcpy(out,[aout_ contents],(size_t)S*AH*4);
  }
  return 1;
}

// Full decode layer on the GPU in ONE command buffer:
//   in_ln rmsnorm -> fused attention -> residual add (x updated) -> post_ln rmsnorm ->
//   shared expert (gate/up/silu/down) -> router (f32 matvec+sigmoid) -> exact top-K select.
// CPU keeps: expert resolve/disk loads + expert CBs + scatter (unchanged). Outputs:
// x (updated in place), nrm=post_ln(x) (expert input), sh_out (shared-expert output),
// idx/w/keff (routing). Returns 0 -> CPU fallback (whole layer falls back).
extern "C" int coli_metal_layer_decode(float *x,
    const float *in_ln, const float *post_ln,
    const void* qa_w,const float* qa_s,int qa_fmt,int qa_gs,const float* qa_ln,
    const void* qb_w,const float* qb_s,int qb_fmt,int qb_gs,
    const void* kva_w,const float* kva_s,int kva_fmt,int kva_gs,const float* kva_ln,
    const void* kvb_w,const float* kvb_s,int kvb_fmt,int kvb_gs,
    const void* o_w,const float* o_s,int o_fmt,int o_gs,
    const void* shg_w,const float* shg_s,int shg_fmt,int shg_gs,
    const void* shu_w,const float* shu_s,int shu_fmt,int shu_gs,
    const void* shd_w,const float* shd_s,int shd_fmt,int shd_gs,
    const float *router_w, const float *router_bias,
    int E, int K, int Ksel, float topp, int normk, float rscale,
    float *Lc, float *Rc, int S, int pos_base, int st0,
    float eps, float theta, float ascale,
    float *inrm_out, float *nrm_out, float *sh_out, int *idx_out, float *w_out, int *keff_out) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if(!g_dev) return 0;
  if(st0!=0 || S<1 || S>AMAXS || E!=256 || K!=8) return 0;
  SlabLeaseScope lease_scope;
  int T=pos_base+S; const int SI=2048;
  @autoreleasepool {
    attn_scratch_reserve(S,T);
    AttnW W={qa_w,qa_s,qa_fmt,qa_gs,qa_ln,qb_w,qb_s,qb_fmt,qb_gs,kva_w,kva_s,kva_fmt,kva_gs,kva_ln,kvb_w,kvb_s,kvb_fmt,kvb_gs,o_w,o_s,o_fmt,o_gs};
    id<MTLBuffer> Lb,Rb,kvbW,kvbS; size_t loff,roff,kvbwoff,kvbsoff;
    if(!resolve_attn(&W,Lc,Rc,&Lb,&loff,&Rb,&roff,&kvbW,&kvbwoff,&kvbS,&kvbsoff,T)) return 0;
    uint64_t ina=0,pna=0,rwa=0,rba=0;
    id<MTLBuffer> inB=resolve(in_ln,(size_t)SI*sizeof(float),&ina), pnB=resolve(post_ln,(size_t)SI*sizeof(float),&pna);
    id<MTLBuffer> rwB=resolve(router_w,(size_t)E*SI*sizeof(float),&rwa), rbB=resolve(router_bias,(size_t)E*sizeof(float),&rba);
    if(!inB||!pnB||!rwB||!rbB) return 0;
    { const struct { const void *p; size_t n; } ws[]={
        {shg_w,fmt_bytes(shg_fmt,SI,AROWSH)},{shg_s,fmt_scale_bytes(shg_fmt,SI,AROWSH,shg_gs)},
        {shu_w,fmt_bytes(shu_fmt,SI,AROWSH)},{shu_s,fmt_scale_bytes(shu_fmt,SI,AROWSH,shu_gs)},
        {shd_w,fmt_bytes(shd_fmt,AROWSH,SI)},{shd_s,fmt_scale_bytes(shd_fmt,AROWSH,SI,shd_gs)}
      };
      for(const auto &v:ws){ uint64_t d=0; if(!v.n||!resolve(v.p,v.n,&d)) return 0; } }
    size_t inoff=ina-(uint64_t)[inB gpuAddress], pnoff=pna-(uint64_t)[pnB gpuAddress];
    size_t rwoff=rwa-(uint64_t)[rwB gpuAddress], rboff=rba-(uint64_t)[rbB gpuAddress];
    ascore_=ensure(ascore_,&ascore_cap,(size_t)S*AHEADS*T*4);
    memcpy([axr_ contents],x,(size_t)S*AH*4);

    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e useResource:Lb usage:MTLResourceUsageRead|MTLResourceUsageWrite]; [e useResource:Rb usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    [e useResource:kvbW usage:MTLResourceUsageRead]; [e useResource:kvbS usage:MTLResourceUsageRead];
    [e useResource:inB usage:MTLResourceUsageRead]; [e useResource:pnB usage:MTLResourceUsageRead];
    [e useResource:rwB usage:MTLResourceUsageRead]; [e useResource:rbB usage:MTLResourceUsageRead];
    auto BAR=[&]{ [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto rmsw=[&](id<MTLBuffer> b,id<MTLBuffer> wb,size_t woff,int n,int nrows){ [e setComputePipelineState:g_a_rms];
      [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:wb offset:woff atIndex:1]; [e setBytes:&n length:4 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(nrows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; };
    auto copyrow=[&](id<MTLBuffer> src,id<MTLBuffer> dst,int n){ int off=0,ss=n; [e setComputePipelineState:g_a_copy];
      [e setBuffer:src offset:0 atIndex:0]; [e setBytes:&off length:4 atIndex:1]; [e setBytes:&ss length:4 atIndex:2];
      [e setBuffer:dst offset:0 atIndex:3]; [e setBytes:&n length:4 atIndex:4]; [e setBytes:&n length:4 atIndex:5];
      [e dispatchThreads:MTLSizeMake((size_t)S*n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; };
    // 1) in_ln: ax_ = rmsnorm(x)
    copyrow(axr_,ax_,AH); BAR(); rmsw(ax_,inB,inoff,AH,S); BAR();
    // 2) attention (ax_ -> aout_)
    if(!encode_attention(e,&W,Lb,loff,Rb,roff,kvbW,kvbwoff,kvbS,kvbsoff,S,T,pos_base,eps,theta,ascale)) return 0;
    BAR();
    // 3) residual: axr_ += aout_ ; then nrm = post_ln(x_new)
    [e setComputePipelineState:g_a_add]; [e setBuffer:axr_ offset:0 atIndex:0]; [e setBuffer:aout_ offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake((size_t)S*AH,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; BAR();
    copyrow(axr_,anrm_,AH); BAR(); rmsw(anrm_,pnB,pnoff,AH,S); BAR();
    // 4) shared expert gate/up + router (all read anrm_, independent)
    bind_gemv(e,shg_w,shg_s,shg_fmt,shg_gs,AH,SI,anrm_,ash1_,S);
    bind_gemv(e,shu_w,shu_s,shu_fmt,shu_gs,AH,SI,anrm_,ash2_,S);
    { int NT=S*E, D=AH; [e setComputePipelineState:g_r_router];
      [e setBuffer:rwB offset:rwoff atIndex:0]; [e setBuffer:anrm_ offset:0 atIndex:1]; [e setBuffer:asig_ offset:0 atIndex:2];
      [e setBytes:&E length:4 atIndex:3]; [e setBytes:&D length:4 atIndex:4]; [e setBytes:&NT length:4 atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(((size_t)NT+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; }
    BAR();
    // 5) silu(gate)*up + exact top-K select
    [e setComputePipelineState:g_moe_silu]; [e setBuffer:ash1_ offset:0 atIndex:0]; [e setBuffer:ash2_ offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake((size_t)S*SI,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    { // COLI_RTOP8 (default ON) swaps the serial 1-thread-per-row select for the exact-
      // match 1-simdgroup-per-row replica (same buffers/args; only pipeline+grid change).
      // E<=256 is required by r_top8_par's ch[8]/32-lane blocking contract; this call
      // site's E is always 256 today (layer_forward_rows' own architecture-shape gate in
      // colibri.c requires c->n_experts==256 to reach coli_metal_layer_decode at all —
      // see PR body "Scope statement") but the check is kept here too, defense-in-depth,
      // so a future relaxation of that gate (e.g. to admit REAP-pruned E=168 models into
      // the fused path) degrades safely to the serial kernel instead of mis-dispatching.
      int use_par = g_rtop8_par && g_rtop8_width_ok && E<=256;
      [e setComputePipelineState:use_par?g_r_top8p:g_r_top8];
      [e setBuffer:asig_ offset:0 atIndex:0]; [e setBuffer:rbB offset:rboff atIndex:1];
      [e setBuffer:aidx_ offset:0 atIndex:2]; [e setBuffer:aw_ offset:0 atIndex:3]; [e setBuffer:akeff_ offset:0 atIndex:4];
      [e setBytes:&E length:4 atIndex:5]; [e setBytes:&K length:4 atIndex:6]; [e setBytes:&Ksel length:4 atIndex:7];
      [e setBytes:&topp length:4 atIndex:8]; [e setBytes:&normk length:4 atIndex:9]; [e setBytes:&rscale length:4 atIndex:10];
      if(use_par) [e dispatchThreadgroups:MTLSizeMake(S,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
      else        [e dispatchThreads:MTLSizeMake(S,1,1) threadsPerThreadgroup:MTLSizeMake(S,1,1)]; }
    BAR();
    // 6) shared down
    bind_gemv(e,shd_w,shd_s,shd_fmt,shd_gs,SI,AH,ash1_,ashout_,S);
    double tc=mnow();
    [e endEncoding]; lease_bag_submit(cb,&lease_scope.bag); [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] layer cmdbuf error: %s\n", cb.error?[[cb.error localizedDescription]UTF8String]:"?"); return 0; }
    /* Timestamps are captured before the narrow lock; no Metal query is made
     * while holding it. */
    double a_wall = mnow()-tc, a_kernel = [cb GPUEndTime]-[cb GPUStartTime];
    double a_sched = [cb GPUStartTime]-[cb kernelStartTime], a_ksched = [cb kernelStartTime]-tc;
    attn_stats_add(a_wall,a_kernel,a_sched,a_ksched);
    memcpy(x,[axr_ contents],(size_t)S*AH*4);
    memcpy(inrm_out,[ax_ contents],(size_t)S*AH*4);
    memcpy(nrm_out,[anrm_ contents],(size_t)S*AH*4);
    memcpy(sh_out,[ashout_ contents],(size_t)S*AH*4);
    memcpy(idx_out,[aidx_ contents],(size_t)S*K*4);
    memcpy(w_out,[aw_ contents],(size_t)S*K*4);
    memcpy(keff_out,[akeff_ contents],(size_t)S*4);
  }
  return 1;
}

// Sync GEMM for large row-batches (prefill): y[S,O] = x[S,I] @ W^T * scale. Weights must be
// registered (zero-copy); x/y go through grow-only shared scratch. Returns 0 -> CPU fallback.
static id<MTLBuffer> g_gx, g_gy; static size_t g_gx_cap, g_gy_cap;
extern "C" int coli_metal_gemm(float *y, const float *x, const void *wp, const float *sp,
                               int fmt, int S, int I, int O, int gs) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || (fmt!=1 && fmt!=2 && fmt!=4)) return 0;
  SlabLeaseScope lease_scope;
  @autoreleasepool {
    const size_t wbytes=fmt_bytes(fmt,I,O), sbytes=fmt_scale_bytes(fmt,I,O,gs);
    if(!wbytes||!sbytes) return 0;
    uint64_t wa=0,sa=0; id<MTLBuffer> wb=resolve(wp,wbytes,&wa), sb=resolve(sp,sbytes,&sa);
    if(!wb||!sb) return 0;
    test_pause_before_commit();
    size_t woff=wa-(uint64_t)[wb gpuAddress], soff=sa-(uint64_t)[sb gpuAddress];
    g_gx=ensure(g_gx,&g_gx_cap,(size_t)S*I*4); g_gy=ensure(g_gy,&g_gy_cap,(size_t)S*O*4);
    memcpy([g_gx contents],x,(size_t)S*I*4);
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e useResource:wb usage:MTLResourceUsageRead]; [e useResource:sb usage:MTLResourceUsageRead];
    [e setComputePipelineState:g_gemv];
    [e setBuffer:wb offset:woff atIndex:0]; [e setBuffer:sb offset:soff atIndex:1];
    [e setBytes:&I length:4 atIndex:5];
    [e setBytes:&O length:4 atIndex:6]; [e setBytes:&fmt length:4 atIndex:7];
    [e setBytes:&gs length:4 atIndex:9];   /* loop-invariant, like I/O/fmt: group size for fmt=4 (0 = per-row) */
    // Grid-size cap. One dispatch of NT=S*O output elements launches (NT+3)/4 threadgroups; past
    // a device grid limit (observed on M-series: kv_b grid ~3.1e7 tg clean at S=4376, ~5.4e7 tg
    // CORRUPT at S=7478) rows beyond the limit are silently never computed and the output keeps
    // its prior contents -- fresh-zero standalone (nerr=1.0), stale scratch in-engine (the
    // nondeterministic long-context corruption). Chunk over rows so each dispatch stays <=2^25
    // elements (grid <=2^23 tg, ~4x under the observed-clean bound). Chunks write disjoint g_gy
    // ranges. Offset alignment is STRUCTURAL, not shape-dependent (holds for any I,O -- a tiny
    // oracle checkpoint or a future container with odd dims, not just GLM's shapes): g_gy is only
    // ever written scalar (y[row]), so r0*O*4 needs just 4B; and the 16B float4 loads on g_gx
    // execute only inside loops gated by I8=(I&7)?0:(I/8), i.e. only when I%8==0, where r0*I*4 is
    // a multiple of 32. With I%8!=0, I8=0, x4 is never dereferenced and x is read scalar via xr[i].
    // COLI_GEMM_CHUNK=0 disables chunking (one full dispatch = the buggy pre-fix behavior) so the
    // fix can be A/B'd on a single binary. Default on.
    static int chunk_on=-1;
    if(chunk_on<0){ const char*e=getenv("COLI_GEMM_CHUNK"); chunk_on=(e&&e[0]=='0'&&!e[1])?0:1; }
    const int64_t NT_MAX = chunk_on ? ((int64_t)1<<25) : ((int64_t)1<<62);
    // Clamp in 64-bit BEFORE narrowing: with chunking off NT_MAX/O is ~1.6e14 for kv_b (O=28672),
    // far past INT_MAX, so casting first is implementation-defined. Were it to truncate negative
    // on some toolchain, CH=1 would make the disable path dispatch one row at a time and silently
    // STOP reproducing the bug it exists to demonstrate. After the clamp CH <= S <= INT_MAX.
    int64_t ch64=NT_MAX/O; if(ch64<1) ch64=1; if(ch64>S) ch64=S; int CH=(int)ch64;
    for(int r0=0;r0<S;r0+=CH){
      int ch=(S-r0<CH)?(S-r0):CH; int NT=ch*O;
      [e setBuffer:g_gx offset:(size_t)r0*I*4 atIndex:2];
      [e setBuffer:g_gy offset:(size_t)r0*O*4 atIndex:3];
      [e setBytes:&ch length:4 atIndex:4];
      [e setBytes:&NT length:4 atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(((size_t)NT+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [e endEncoding]; lease_bag_submit(cb,&lease_scope.bag); [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] gemm cmdbuf error (S=%d O=%d)\n",S,O); return 0; }
    memcpy(y,[g_gy contents],(size_t)S*O*4);
  }
  return 1;
}

// Standalone single-kernel runner for the top-8 select (see backend_metal.h). Fresh
// shared buffers per call (a test/probe path, not a hot path); grids exactly as the
// engine dispatch site: serial = S threads of one S-wide threadgroup, parallel = S
// threadgroups x 32 (one simdgroup per row). "par" is a REQUEST, not a guarantee: same
// E<=256 and SIMD-width-32 host-side checks as the engine dispatch site gate the actual
// pipeline choice, so a caller (including metal-test itself) can never reach the parallel
// kernel out of contract by asking for it — par=1 with E>256, or on a non-32-wide device,
// transparently runs the serial kernel instead and still returns 1 (success).
extern "C" int coli_metal_rtop8(int par, const float *sig, const float *bias, int S, int E, int K,
                                int Ksel, float topp, int normk, float rscale,
                                int *idx, float *w, int *keff) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || S < 1 || E < 1 || K < 1 || Ksel < 1 || Ksel > K) return 0;
  int use_par = par && g_r_top8p && g_rtop8_width_ok && E<=256;
  @autoreleasepool {
    id<MTLBuffer> bs=[g_dev newBufferWithBytes:sig  length:(size_t)S*E*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb=[g_dev newBufferWithBytes:bias length:(size_t)E*4   options:MTLResourceStorageModeShared];
    id<MTLBuffer> bi=[g_dev newBufferWithLength:(size_t)S*K*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw=[g_dev newBufferWithLength:(size_t)S*K*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk=[g_dev newBufferWithLength:(size_t)S*4   options:MTLResourceStorageModeShared];
    if(!bs||!bb||!bi||!bw||!bk) return 0;
    memset(bi.contents,0xFF,(size_t)S*K*4);           // poison: untouched slots stay visible
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e setComputePipelineState:use_par?g_r_top8p:g_r_top8];
    [e setBuffer:bs offset:0 atIndex:0]; [e setBuffer:bb offset:0 atIndex:1];
    [e setBuffer:bi offset:0 atIndex:2]; [e setBuffer:bw offset:0 atIndex:3]; [e setBuffer:bk offset:0 atIndex:4];
    [e setBytes:&E length:4 atIndex:5]; [e setBytes:&K length:4 atIndex:6]; [e setBytes:&Ksel length:4 atIndex:7];
    [e setBytes:&topp length:4 atIndex:8]; [e setBytes:&normk length:4 atIndex:9]; [e setBytes:&rscale length:4 atIndex:10];
    if(use_par) [e dispatchThreadgroups:MTLSizeMake((NSUInteger)S,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    else        [e dispatchThreads:MTLSizeMake((NSUInteger)S,1,1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)S,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] rtop8 cmdbuf error\n"); return 0; }
    memcpy(idx,bi.contents,(size_t)S*K*4);
    memcpy(w,bw.contents,(size_t)S*K*4);
    memcpy(keff,bk.contents,(size_t)S*4);
  }
  return 1;
}

// ---- training entry points (M6): synchronous, correctness-first, unfused.
// Inputs go through wrap() (zero-copy when page-aligned, else one copy);
// accumulate outputs are copied in, updated on GPU, copied back.

extern "C" int coli_metal_train_tmul(float *dx, const float *dy, const void *w, const float *sp,
                                     int fmt, int gs, int S, int I, int O) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || !g_t_tmul || (fmt!=0 && fmt!=1 && fmt!=2 && fmt!=4)) return 0;
  if (fmt==4 && gs<1) return 0;
  @autoreleasepool {
    size_t wbytes = (fmt==1)?(size_t)O*I : (fmt==2||fmt==4)?(size_t)O*((I+1)/2) : (size_t)O*I*4;
    size_t sbytes = (fmt==4)?(size_t)O*((I+gs-1)/gs)*4 : (size_t)O*4;
    id<MTLBuffer> wb=wrap(w,wbytes);
    id<MTLBuffer> sb=wrap(sp?sp:(const void*)dx, sp?sbytes:4);   /* fmt0: unused, bind dummy */
    id<MTLBuffer> dyb=wrap(dy,(size_t)S*O*4);
    id<MTLBuffer> dxb=[g_dev newBufferWithBytes:dx length:(size_t)S*I*4 options:MTLResourceStorageModeShared];
    if(!wb||!sb||!dyb||!dxb) return 0;
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e setComputePipelineState:g_t_tmul];
    [e setBuffer:wb offset:0 atIndex:0]; [e setBuffer:sb offset:0 atIndex:1];
    [e setBuffer:dyb offset:0 atIndex:2]; [e setBuffer:dxb offset:0 atIndex:3];
    [e setBytes:&S length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5];
    [e setBytes:&O length:4 atIndex:6]; [e setBytes:&fmt length:4 atIndex:7];
    [e setBytes:&gs length:4 atIndex:8];
    size_t n=(size_t)S*I;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] train_tmul cmdbuf error\n"); return 0; }
    memcpy(dx,[dxb contents],(size_t)S*I*4);
  }
  return 1;
}

// z[S,rank] = x @ A^T ; y[S,O] += scale * z @ B^T
extern "C" int coli_metal_train_lora_fwd(float *y, float *z, const float *x,
                                         const float *A, const float *B, float scale,
                                         int S, int I, int O, int rank) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || !g_t_xwt) return 0;
  @autoreleasepool {
    id<MTLBuffer> xb=wrap(x,(size_t)S*I*4), Ab=wrap(A,(size_t)rank*I*4), Bb=wrap(B,(size_t)O*rank*4);
    id<MTLBuffer> zb=[g_dev newBufferWithLength:(size_t)S*rank*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> yb=[g_dev newBufferWithBytes:y length:(size_t)S*O*4 options:MTLResourceStorageModeShared];
    if(!xb||!Ab||!Bb||!zb||!yb) return 0;
    float one=1.f, zero=0.f;
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    [e setComputePipelineState:g_t_xwt];             /* z = x A^T */
    [e setBuffer:Ab offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1]; [e setBuffer:zb offset:0 atIndex:2];
    [e setBytes:&S length:4 atIndex:3]; [e setBytes:&I length:4 atIndex:4]; [e setBytes:&rank length:4 atIndex:5];
    [e setBytes:&one length:4 atIndex:6]; [e setBytes:&zero length:4 atIndex:7];
    size_t n=(size_t)S*rank;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:g_t_xwt];             /* y += scale * z B^T */
    [e setBuffer:Bb offset:0 atIndex:0]; [e setBuffer:zb offset:0 atIndex:1]; [e setBuffer:yb offset:0 atIndex:2];
    [e setBytes:&S length:4 atIndex:3]; [e setBytes:&rank length:4 atIndex:4]; [e setBytes:&O length:4 atIndex:5];
    [e setBytes:&scale length:4 atIndex:6]; [e setBytes:&one length:4 atIndex:7];
    n=(size_t)S*O;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] lora_fwd cmdbuf error\n"); return 0; }
    memcpy(z,[zb contents],(size_t)S*rank*4);
    memcpy(y,[yb contents],(size_t)S*O*4);
  }
  return 1;
}

// dz = scale * dy @ B ; dB += scale * dy^T z ; dA += dz^T x ; dx += dz @ A
extern "C" int coli_metal_train_lora_bwd(float *dA, float *dB, float *dx,
                                         const float *x, const float *z, const float *dy,
                                         const float *A, const float *B, float scale,
                                         int S, int I, int O, int rank) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || !g_t_xw || !g_t_outer) return 0;
  @autoreleasepool {
    id<MTLBuffer> xb=wrap(x,(size_t)S*I*4), zb=wrap(z,(size_t)S*rank*4), dyb=wrap(dy,(size_t)S*O*4);
    id<MTLBuffer> Ab=wrap(A,(size_t)rank*I*4), Bb=wrap(B,(size_t)O*rank*4);
    id<MTLBuffer> dzb=[g_dev newBufferWithLength:(size_t)S*rank*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dAb=[g_dev newBufferWithBytes:dA length:(size_t)rank*I*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dBb=[g_dev newBufferWithBytes:dB length:(size_t)O*rank*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dxb=dx?[g_dev newBufferWithBytes:dx length:(size_t)S*I*4 options:MTLResourceStorageModeShared]:nil;
    if(!xb||!zb||!dyb||!Ab||!Bb||!dzb||!dAb||!dBb||(dx&&!dxb)) return 0;
    float one=1.f, zero=0.f;
    id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
    size_t n;
    [e setComputePipelineState:g_t_xw];              /* dz = scale * dy @ B */
    [e setBuffer:Bb offset:0 atIndex:0]; [e setBuffer:dyb offset:0 atIndex:1]; [e setBuffer:dzb offset:0 atIndex:2];
    [e setBytes:&S length:4 atIndex:3]; [e setBytes:&O length:4 atIndex:4]; [e setBytes:&rank length:4 atIndex:5];
    [e setBytes:&scale length:4 atIndex:6]; [e setBytes:&zero length:4 atIndex:7];
    n=(size_t)S*rank;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:g_t_outer];           /* dB += scale * dy^T z */
    [e setBuffer:dyb offset:0 atIndex:0]; [e setBuffer:zb offset:0 atIndex:1]; [e setBuffer:dBb offset:0 atIndex:2];
    [e setBytes:&S length:4 atIndex:3]; [e setBytes:&O length:4 atIndex:4]; [e setBytes:&rank length:4 atIndex:5];
    [e setBytes:&scale length:4 atIndex:6];
    n=(size_t)O*rank;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e setComputePipelineState:g_t_outer];           /* dA += dz^T x */
    [e setBuffer:dzb offset:0 atIndex:0]; [e setBuffer:xb offset:0 atIndex:1]; [e setBuffer:dAb offset:0 atIndex:2];
    [e setBytes:&S length:4 atIndex:3]; [e setBytes:&rank length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5];
    [e setBytes:&one length:4 atIndex:6];
    n=(size_t)rank*I;
    [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    if(dx){
        [e setComputePipelineState:g_t_xw];          /* dx += dz @ A */
        [e setBuffer:Ab offset:0 atIndex:0]; [e setBuffer:dzb offset:0 atIndex:1]; [e setBuffer:dxb offset:0 atIndex:2];
        [e setBytes:&S length:4 atIndex:3]; [e setBytes:&rank length:4 atIndex:4]; [e setBytes:&I length:4 atIndex:5];
        [e setBytes:&one length:4 atIndex:6]; [e setBytes:&one length:4 atIndex:7];
        n=(size_t)S*I;
        [e dispatchThreadgroups:MTLSizeMake((n+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.status==MTLCommandBufferStatusError){ fprintf(stderr,"[metal] lora_bwd cmdbuf error\n"); return 0; }
    memcpy(dA,[dAb contents],(size_t)rank*I*4);
    memcpy(dB,[dBb contents],(size_t)O*rank*4);
    if(dx) memcpy(dx,[dxb contents],(size_t)S*I*4);
  }
  return 1;
}

extern "C" void coli_metal_tensor_free(ColiMetalTensor *t) {
  {
    std::unique_lock<std::mutex> lk(g_slab_mtx);
    g_shutdown_teardown_done.wait(lk,[]{ return !g_shutdown_teardown_active; });
  }
  std::unique_lock<std::shared_mutex> admission(g_teardown_admission_mtx);
  if (t) {
    std::unique_lock<std::mutex> lk(g_slab_mtx);
    g_guarded_calls_drained.wait(lk,[]{ return g_guarded_calls==0; });
  }
  metal_wait_idle();
  if (!t) return;
  tensor_meta_remove(t->resident_bytes, t->meta_gen);
  tensor_destroy(t);
}
extern "C" size_t coli_metal_tensor_bytes(const ColiMetalTensor *t) { return t ? t->wbytes : 0; }

extern "C" int coli_iq2_gemv_outcome(ColiMetalTensor **tp, float *y,
                                                const int8_t *xq, const float *dx,
                                                const void *weights, int I, int O,
                                                ColiMetalIq2Timing *timing,
                                                ColiIq2Result *result) {
  if (!result) return 0;
  *result = {COLI_IQ2_NOT_SUBMITTED, COLI_IQ2_TERMINAL_UNKNOWN,
             COLI_IQ2_TERMINAL_UNKNOWN, COLI_IQ2_PUBLICATION_UNKNOWN,
             COLI_IQ2_REFUSAL_ADMISSION, 0};
  BackendCallGuard call;
  if (!call.active) return 0;
  if (timing) memset(timing,0,sizeof *timing);
  const double total_start=timing?mnow():0.0;
  result->refusal = COLI_IQ2_REFUSAL_ARGUMENT;
  if (!g_dev || !g_iq2_xxs || !g_iq2_width_ok || !y || !xq || !dx || !weights ||
      I<=0 || O<=0 || (I%256)!=0)
    return 0;
  SlabLeaseScope lease_scope;
  const size_t row_bytes=(size_t)(I/256)*66u;
  if ((size_t)O>SIZE_MAX/row_bytes || (size_t)O>SIZE_MAX/sizeof(float)) return 0;
  const size_t wbytes=(size_t)O*row_bytes;
  ColiMetalTensor *t=tp?*tp:nullptr;
  uint64_t wa=0;
  const double resolve_start=timing?mnow():0.0;
  id<MTLBuffer> wb=resolve(weights,wbytes,&wa);
  result->refusal = COLI_IQ2_REFUSAL_RESOLVE;
  if (timing) timing->weight_resolve_ns=(uint64_t)((mnow()-resolve_start)*1e9);
  size_t woff=0;
  if (wb) {
    woff=(size_t)(wa-(uint64_t)[wb gpuAddress]);
#ifdef COLI_METAL_LIFETIME_TEST
    {
      std::lock_guard<std::mutex> lk(g_test_hook_mtx);
       if (g_test_fail_iq2_after && --g_test_fail_iq2_after==0) {
         ++g_test_iq2_dispatch_failures;
         result->refusal = COLI_IQ2_REFUSAL_TEST_INJECTED;
         return 0;
      }
    }
#endif
    test_pause_before_commit();
  } else {
    if (!tp) return 0;
    if (t && (t->affine || t->fmt!=16 || t->host_w!=weights || t->wbytes!=wbytes))
      return 0;
    if (!t) {
      const double weight_copy_start=timing?mnow():0.0;
      id<MTLBuffer> copy=[g_dev newBufferWithBytes:weights length:wbytes options:g_res_opts];
      if (timing) timing->weight_copy_ns=(uint64_t)((mnow()-weight_copy_start)*1e9);
       if (!copy) { result->refusal=COLI_IQ2_REFUSAL_RESOURCE; return 0; }
      t=new ColiMetalTensor();
      t->w=copy; t->s=nil; t->b=nil; t->fmt=16; t->scalar_fmt=0; t->affine=0;
      t->I=(size_t)I; t->O=(size_t)O; t->group_size=0; t->wbytes=wbytes;
      t->resident_bytes=wbytes; t->host_w=weights; t->host_s=nullptr; t->host_b=nullptr;
      *tp=t; tensor_meta_add(wbytes, &t->meta_gen);
    }
    wb=t->w;
  }
  test_pause_before_commit();
  std::lock_guard<std::mutex> lk(g_iq2_mtx);
  result->refusal = COLI_IQ2_REFUSAL_RESOURCE;
  const size_t dx_bytes=(size_t)(I/32)*sizeof(float), y_bytes=(size_t)O*sizeof(float);
  const double allocation_start=timing?mnow():0.0;
  g_iq2_xq=ensure(g_iq2_xq,&g_iq2_xq_cap,(size_t)I);
  g_iq2_dx=ensure(g_iq2_dx,&g_iq2_dx_cap,dx_bytes);
  g_iq2_y=ensure(g_iq2_y,&g_iq2_y_cap,y_bytes);
  if (timing) timing->scratch_allocation_ns=(uint64_t)((mnow()-allocation_start)*1e9);
  if (!g_iq2_xq || !g_iq2_dx || !g_iq2_y) return 0;
  const double activation_copy_start=timing?mnow():0.0;
  memcpy([g_iq2_xq contents],xq,(size_t)I);
  memcpy([g_iq2_dx contents],dx,dx_bytes);
  if (timing) timing->activation_copy_ns=(uint64_t)((mnow()-activation_copy_start)*1e9);
  uint32_t ui=(uint32_t)I, uo=(uint32_t)O;
  const double submit_start=timing?mnow():0.0;
  id<MTLCommandBuffer> cb=[g_queue commandBuffer];
#ifdef COLI_METAL_LIFETIME_TEST
  id<MTLSharedEvent> gate = iq2_terminal_test_gate(cb);
#endif
  id<MTLComputeCommandEncoder> e=cb?[cb computeCommandEncoder]:nil;
  result->refusal = COLI_IQ2_REFUSAL_ENCODE;
  if (!e) return 0;
  [e useResource:wb usage:MTLResourceUsageRead];
  [e useResource:g_iq2_grid usage:MTLResourceUsageRead];
  [e useResource:g_iq2_signs usage:MTLResourceUsageRead];
  [e setComputePipelineState:g_iq2_xxs];
  [e setBuffer:wb offset:woff atIndex:0]; [e setBuffer:g_iq2_xq offset:0 atIndex:1];
  [e setBuffer:g_iq2_dx offset:0 atIndex:2]; [e setBuffer:g_iq2_grid offset:0 atIndex:3];
  [e setBuffer:g_iq2_signs offset:0 atIndex:4]; [e setBuffer:g_iq2_y offset:0 atIndex:5];
  [e setBytes:&ui length:sizeof ui atIndex:6]; [e setBytes:&uo length:sizeof uo atIndex:7];
  [e dispatchThreadgroups:MTLSizeMake(((size_t)O+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  [e endEncoding];
#ifdef COLI_METAL_LIFETIME_TEST
  MTLCommandBufferStatus status = iq2_terminal_test_submit(cb, &lease_scope.bag, gate, result);
#else
  lease_bag_submit(cb,&lease_scope.bag); [cb commit];
  result->submission = COLI_IQ2_SUBMITTED;
  [cb waitUntilCompleted];
  MTLCommandBufferStatus status = cb.status;
#endif
  iq2_result_terminal(result, cb.status, status);
  result->refusal = COLI_IQ2_REFUSAL_UNKNOWN;
  if (timing) {
    timing->encode_submit_wait_ns=(uint64_t)((mnow()-submit_start)*1e9);
    if (cb.status==MTLCommandBufferStatusCompleted)
      timing->gpu_execution_ns=(uint64_t)(([cb GPUEndTime]-[cb GPUStartTime])*1e9);
  }
  if (status!=MTLCommandBufferStatusCompleted) {
    fprintf(stderr,"[metal] IQ2_XXS GEMV failed: %s\n",
            cb.error?[[cb.error localizedDescription] UTF8String]:"command buffer error");
    return 0;
  }
  const double output_copy_start=timing?mnow():0.0;
  memcpy(y,[g_iq2_y contents],y_bytes);
  result->publication = COLI_IQ2_PUBLISHED;
  if (timing) {
    timing->output_copy_ns=(uint64_t)((mnow()-output_copy_start)*1e9);
    timing->total_ns=(uint64_t)((mnow()-total_start)*1e9);
  }
  return 1;
}
extern "C" int coli_metal_iq2_xxs_gemv_profile(ColiMetalTensor **tp, float *y,
                                                const int8_t *xq, const float *dx,
                                                const void *weights, int I, int O,
                                                ColiMetalIq2Timing *timing) {
  ColiIq2Result r;
  return coli_iq2_gemv_outcome(tp,y,xq,dx,weights,I,O,timing,&r);
}
extern "C" int coli_metal_iq2_xxs_gemv(ColiMetalTensor **tp, float *y,
                                        const int8_t *xq, const float *dx,
                                        const void *weights, int I, int O) {
  return coli_metal_iq2_xxs_gemv_profile(tp,y,xq,dx,weights,I,O,nullptr);
}

// D2: batched IQ2_XXS GEMV. Same weight layout, one dispatch over a 2-D grid;
// the arithmetic per row is the 1-row kernel's body unchanged.
extern "C" int coli_iq2_gemm_outcome(ColiMetalTensor **tp, float *y,
                                       const int8_t *xq, const float *dx,
                                       const void *weights, int batch, int I, int O,
                                       ColiIq2Result *result) {
  if (!result) return 0;
  *result = {COLI_IQ2_NOT_SUBMITTED, COLI_IQ2_TERMINAL_UNKNOWN,
             COLI_IQ2_TERMINAL_UNKNOWN, COLI_IQ2_PUBLICATION_UNKNOWN,
             COLI_IQ2_REFUSAL_ADMISSION, 0};
  BackendCallGuard call;
  if (!call.active) return 0;
  result->refusal = COLI_IQ2_REFUSAL_ARGUMENT;
  if (!g_dev || !g_iq2_xxs || !g_iq2_gemm || !g_iq2_width_ok || !y || !xq || !dx ||
      !weights || batch<=0 || batch>64 || I<=0 || O<=0 || (I%256)!=0)
    return 0;
  SlabLeaseScope lease_scope;
  const size_t row_bytes=(size_t)(I/256)*66u;
  if ((size_t)O>SIZE_MAX/row_bytes) return 0;
  const size_t wbytes=(size_t)O*row_bytes;
  if ((size_t)batch>SIZE_MAX/(size_t)I ||
      (size_t)batch>SIZE_MAX/(size_t)O ||
      (size_t)batch>SIZE_MAX/((size_t)(I/32)*sizeof(float)) ||
      (size_t)batch>SIZE_MAX/((size_t)O*sizeof(float))) return 0;
  uint64_t wa=0;
  id<MTLBuffer> wb=resolve(weights,wbytes,&wa);
  result->refusal = COLI_IQ2_REFUSAL_RESOLVE;
  size_t woff=0;
  if (wb) { woff=(size_t)(wa-(uint64_t)[wb gpuAddress]); test_pause_before_commit(); }
  if (!wb) {
    if (!tp) return 0;
    ColiMetalTensor *t=tp?*tp:nullptr;
    if (t && (t->affine || t->fmt!=16 || t->host_w!=weights || t->wbytes!=wbytes))
      return 0;
    if (!t) {
      id<MTLBuffer> copy=[g_dev newBufferWithBytes:weights length:wbytes options:g_res_opts];
      if (!copy) { result->refusal=COLI_IQ2_REFUSAL_RESOURCE; return 0; }
      t=new ColiMetalTensor();
      t->w=copy; t->s=nil; t->b=nil; t->fmt=16; t->scalar_fmt=0; t->affine=0;
      t->I=(size_t)I; t->O=(size_t)O; t->group_size=0; t->wbytes=wbytes;
      t->resident_bytes=wbytes; t->host_w=weights; t->host_s=nullptr; t->host_b=nullptr;
      *tp=t; tensor_meta_add(wbytes, &t->meta_gen);
    }
    wb=t->w;
  }
  const size_t dx_bytes=(size_t)(I/32)*sizeof(float);
  std::lock_guard<std::mutex> lk(g_iq2_mtx);
  result->refusal = COLI_IQ2_REFUSAL_RESOURCE;
  const size_t xq_need=(size_t)batch*(size_t)I;
  const size_t dx_need=(size_t)batch*dx_bytes;
  const size_t y_need=(size_t)batch*(size_t)O*sizeof(float);
  g_iq2_xq=ensure(g_iq2_xq,&g_iq2_xq_cap,xq_need);
  g_iq2_dx=ensure(g_iq2_dx,&g_iq2_dx_cap,dx_need);
  g_iq2_y=ensure(g_iq2_y,&g_iq2_y_cap,y_need);
  if (!g_iq2_xq || !g_iq2_dx || !g_iq2_y) return 0;
  memcpy([g_iq2_xq contents],xq,xq_need);
  memcpy([g_iq2_dx contents],dx,dx_need);
  uint32_t ui=(uint32_t)I, uo=(uint32_t)O, ub=(uint32_t)batch;
  id<MTLCommandBuffer> cb=[g_queue commandBuffer];
#ifdef COLI_METAL_LIFETIME_TEST
  id<MTLSharedEvent> gate = iq2_terminal_test_gate(cb);
#endif
  id<MTLComputeCommandEncoder> e=cb?[cb computeCommandEncoder]:nil;
  result->refusal = COLI_IQ2_REFUSAL_ENCODE;
  if (!e) return 0;
  [e useResource:wb usage:MTLResourceUsageRead];
  [e useResource:g_iq2_grid usage:MTLResourceUsageRead];
  [e useResource:g_iq2_signs usage:MTLResourceUsageRead];
  [e setComputePipelineState:g_iq2_gemm];
  [e setBuffer:wb offset:woff atIndex:0]; [e setBuffer:g_iq2_xq offset:0 atIndex:1];
  [e setBuffer:g_iq2_dx offset:0 atIndex:2]; [e setBuffer:g_iq2_grid offset:0 atIndex:3];
  [e setBuffer:g_iq2_signs offset:0 atIndex:4]; [e setBuffer:g_iq2_y offset:0 atIndex:5];
  [e setBytes:&ui length:sizeof ui atIndex:6]; [e setBytes:&uo length:sizeof uo atIndex:7];
  [e setBytes:&ub length:sizeof ub atIndex:8];
  [e dispatchThreadgroups:MTLSizeMake(((size_t)O+3)/4,(size_t)batch,1)
      threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  [e endEncoding];
#ifdef COLI_METAL_LIFETIME_TEST
  MTLCommandBufferStatus status = iq2_terminal_test_submit(cb, &lease_scope.bag, gate, result);
#else
  lease_bag_submit(cb,&lease_scope.bag); [cb commit];
  result->submission = COLI_IQ2_SUBMITTED;
  [cb waitUntilCompleted];
  MTLCommandBufferStatus status = cb.status;
#endif
  iq2_result_terminal(result, cb.status, status);
  result->refusal = COLI_IQ2_REFUSAL_UNKNOWN;
  if (status!=MTLCommandBufferStatusCompleted) {
    fprintf(stderr,"[metal] IQ2_XXS batched GEMV failed: %s\n",
            cb.error?[[cb.error localizedDescription] UTF8String]:"command buffer error");
    return 0;
  }
  memcpy(y,[g_iq2_y contents],y_need);
  result->publication = COLI_IQ2_PUBLISHED;
  return 1;
}
extern "C" int coli_metal_iq2_xxs_gemm(ColiMetalTensor **tp, float *y,
                                        const int8_t *xq, const float *dx,
                                        const void *weights, int batch, int I, int O) {
  ColiIq2Result r;
  return coli_iq2_gemm_outcome(tp,y,xq,dx,weights,batch,I,O,&r);
}

// D3: many weight matrices, one shared activation batch, ONE command buffer and
// ONE wait. Each result is written into a private slot of a single scratch
// buffer and scattered to out[i] after completion, so no per-dispatch host
// buffer is needed and a partial resolve fails before anything is committed.
extern "C" int coli_iq2_multi_outcome(const int8_t *xq, const float *dx, int batch,
                                         const void *const *weights, float *const *out,
                                         int count, int I, int O, ColiIq2Result *result) {
  if (!result) return 0;
  *result = {COLI_IQ2_NOT_SUBMITTED, COLI_IQ2_TERMINAL_UNKNOWN,
             COLI_IQ2_TERMINAL_UNKNOWN, COLI_IQ2_PUBLICATION_UNKNOWN,
             COLI_IQ2_REFUSAL_ADMISSION, 0};
  BackendCallGuard call;
  if (!call.active) return 0;
  result->refusal = COLI_IQ2_REFUSAL_ARGUMENT;
  if (!g_dev || !g_iq2_xxs || !g_iq2_gemm || !g_iq2_width_ok || !xq || !dx ||
      !weights || !out || count<=0 || count>512 || batch<=0 || batch>64 ||
      I<=0 || O<=0 || (I%256)!=0)
    return 0;
  SlabLeaseScope lease_scope;
  const size_t row_bytes=(size_t)(I/256)*66u;
  if ((size_t)O>SIZE_MAX/row_bytes) return 0;
  const size_t wbytes=(size_t)O*row_bytes;
  if ((size_t)O > SIZE_MAX / sizeof(float) / (size_t)batch ||
      (size_t)I > SIZE_MAX / (size_t)batch ||
      (size_t)(I/32) > SIZE_MAX / sizeof(float) / (size_t)batch) return 0;
  const size_t one=(size_t)batch*(size_t)O*sizeof(float);
  if ((size_t)count>SIZE_MAX/one) return 0;
  const size_t y_need=(size_t)count*one;
  // Validate all destinations before resolving weights or submitting work.
  // Integer interval checks avoid undefined pointer comparisons across objects.
  for (int i=0;i<count;i++) {
    uintptr_t a=(uintptr_t)out[i];
    if (!a || one>UINTPTR_MAX-a) return 0;
    for (int j=0;j<i;j++) {
      uintptr_t b=(uintptr_t)out[j];
      if (a < b+one && b < a+one) return 0;
    }
  }
  // Resolve every weight BEFORE encoding: a single unresolved pointer makes the
  // whole call a CPU fallback, never a silently partial GPU result.
  std::vector<id<MTLBuffer>> wb((size_t)count);
  std::vector<size_t> woff((size_t)count);
  for (int i=0;i<count;i++) {
    if (!weights[i]) return 0;
    uint64_t wa=0;
    wb[(size_t)i]=resolve(weights[i],wbytes,&wa);
    result->refusal = COLI_IQ2_REFUSAL_RESOLVE;
    if (!wb[(size_t)i]) return 0;
    woff[(size_t)i]=(size_t)(wa-(uint64_t)[wb[(size_t)i] gpuAddress]);
  }
  test_pause_before_commit();
#ifdef COLI_METAL_LIFETIME_TEST
  {
    std::lock_guard<std::mutex> test(g_test_hook_mtx);
    if (g_test_fail_iq2_multi_after && --g_test_fail_iq2_multi_after==0) {
      ++g_test_iq2_dispatch_failures;
      result->refusal = COLI_IQ2_REFUSAL_TEST_INJECTED;
      return 0;
    }
  }
#endif
  const size_t dx_bytes=(size_t)(I/32)*sizeof(float);
  std::lock_guard<std::mutex> lk(g_iq2_mtx);
  result->refusal = COLI_IQ2_REFUSAL_RESOURCE;
  g_iq2_xq=ensure(g_iq2_xq,&g_iq2_xq_cap,(size_t)batch*(size_t)I);
  g_iq2_dx=ensure(g_iq2_dx,&g_iq2_dx_cap,(size_t)batch*dx_bytes);
  g_iq2_ymulti=ensure(g_iq2_ymulti,&g_iq2_ymulti_cap,y_need);
  if (!g_iq2_xq || !g_iq2_dx || !g_iq2_ymulti) return 0;
  memcpy([g_iq2_xq contents],xq,(size_t)batch*(size_t)I);
  memcpy([g_iq2_dx contents],dx,(size_t)batch*dx_bytes);
  uint32_t ui=(uint32_t)I, uo=(uint32_t)O, ub=(uint32_t)batch;
  id<MTLCommandBuffer> cb=[g_queue commandBuffer];
#ifdef COLI_METAL_LIFETIME_TEST
  id<MTLSharedEvent> gate = iq2_terminal_test_gate(cb);
#endif
  id<MTLComputeCommandEncoder> e=cb?[cb computeCommandEncoder]:nil;
  result->refusal = COLI_IQ2_REFUSAL_ENCODE;
  if (!e) return 0;
  [e useResource:g_iq2_grid usage:MTLResourceUsageRead];
  [e useResource:g_iq2_signs usage:MTLResourceUsageRead];
  [e setComputePipelineState:g_iq2_gemm];
  for (int i=0;i<count;i++) {
    [e useResource:wb[(size_t)i] usage:MTLResourceUsageRead];
    [e setBuffer:wb[(size_t)i] offset:woff[(size_t)i] atIndex:0];
    [e setBuffer:g_iq2_xq offset:0 atIndex:1];
    [e setBuffer:g_iq2_dx offset:0 atIndex:2];
    [e setBuffer:g_iq2_grid offset:0 atIndex:3];
    [e setBuffer:g_iq2_signs offset:0 atIndex:4];
    [e setBuffer:g_iq2_ymulti offset:(NSUInteger)((size_t)i*one) atIndex:5];
    [e setBytes:&ui length:sizeof ui atIndex:6];
    [e setBytes:&uo length:sizeof uo atIndex:7];
    [e setBytes:&ub length:sizeof ub atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)O+3)/4,(size_t)batch,1)
        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  }
  [e endEncoding];
#ifdef COLI_METAL_LIFETIME_TEST
  MTLCommandBufferStatus status = iq2_terminal_test_submit(cb, &lease_scope.bag, gate, result);
#else
  lease_bag_submit(cb,&lease_scope.bag); [cb commit];
  result->submission = COLI_IQ2_SUBMITTED;
  [cb waitUntilCompleted];
  MTLCommandBufferStatus status = cb.status;
#endif
  iq2_result_terminal(result, cb.status, status);
  result->refusal = COLI_IQ2_REFUSAL_UNKNOWN;
  if (status!=MTLCommandBufferStatusCompleted) {
    fprintf(stderr,"[metal] IQ2_XXS multi GEMV failed: %s\n",
            cb.error?[[cb.error localizedDescription] UTF8String]:"command buffer error");
    return 0;
  }
  const char *src=(const char *)[g_iq2_ymulti contents];
  for (int i=0;i<count;i++) memcpy(out[i],src+(size_t)i*one,one);
  result->publication = COLI_IQ2_PUBLISHED;
  return 1;
}
extern "C" int coli_metal_iq2_xxs_multi(const int8_t *xq, const float *dx, int batch,
                                         const void *const *weights, float *const *out,
                                         int count, int I, int O) {
  ColiIq2Result r;
  return coli_iq2_multi_outcome(xq,dx,batch,weights,out,count,I,O,&r);
}

// Batched routed-expert SwiGLU for one block in ONE command buffer. Returns 0 (CPU fallback)
// if Metal is off or any expert pointer is not in a registered slab.
// Encode + commit a MoE block (no wait). Writes hh[R,D] into hh_buf. Returns nil on
// unresolved slab / bad fmt (caller falls back to CPU).
static id<MTLCommandBuffer> moe_submit_impl(int nb, int D, int Iinter, int fmt, int qgs,
                         int clamped, float swiglu_limit,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr, int R,
                         id<MTLBuffer> xg_buf, id<MTLBuffer> gg_buf, id<MTLBuffer> uu_buf, id<MTLBuffer> hh_buf) {
  if (!g_dev || !xg_buf || !gg_buf || !uu_buf || !hh_buf ||
      (fmt != 1 && fmt != 2 && fmt != 4 && fmt != 5 && fmt != 6)) return nil;
  SlabLeaseScope lease_scope;
  if (fmt == 6) {   /* e8 kernel assumes clean block tiling, and every FWHT tile of the
                     * down input (CPU tiling rule, e8_rot_rows) must fit threadgroup mem */
    if ((D & 255) || (Iinter & 31)) return nil;
    for (int off = 0; off < Iinter; ) {
      int rem = Iinter - off, n = rem & (-rem);
      while (n > 32768) n >>= 1;
      if (n > 4096) return nil;
      off += n;
    }
  }
  // COLI_METAL_MOE_EXACT=1: route fmt=4 routed experts to the CPU reference path (bit-exact,
  // matches matmul_i4_grouped) instead of the fast batched float4 kernel. Opt-in; default is
  // the fast GPU path. Returning nil makes moe() fall back to CPU for fmt=4 experts, exactly
  // like an unresolved slab -- fmt=1/2 stay on the GPU, attention/dense are untouched.
  // (PR #587 gate-2: token-exact mode for trajectories whose gap dips under the drift tail.)
  { static const bool g_moe_exact = [] { const char *e = getenv("COLI_METAL_MOE_EXACT"); return e && e[0] && e[0]!='0'; }();
    if (g_moe_exact) return nil; }  /* exact mode is path-scoped, not fmt-scoped: the resident
                                     * tier (fmt=1 on mixed containers) carries the same
                                     * accumulation-order drift, so ALL routed experts fall to
                                     * CPU under the flag (measured: 4/5 prompt flips -> 0/5,
                                     * real g64 744B container, #587) */
  if (g_resset_enabled) {   // E5: commit any pending slab adds before we may skip useResource:
    double t0 = mnow(); resset_flush();
    { std::lock_guard<std::mutex> lk(g_resset_mtx); g_t_resset_flush += mnow() - t0; }
    // METAL-RESSET line: timing read/add use the residency stats domain.
  }
  double ts_start = mnow();
  std::vector<uint64_t> ag(nb),au(nb),ad(nb),sgv(nb),suv(nb),sdv(nb);
  std::vector<id<MTLBuffer>> use; use.reserve(nb*2);
  auto add_use=[&](id<MTLBuffer> b){ for(auto&x:use) if(x==b) return; use.push_back(b); };
  auto unresolved=[]() -> id<MTLCommandBuffer> {
    std::lock_guard<std::mutex> lock(g_moe_stats_mtx); ++g_moe_fb; return nil;
  };
  auto expert_weight_bytes=[&](int input,int output)->size_t {
    if(fmt==5) return (size_t)output*input*sizeof(uint16_t);
    if(fmt==6) return (size_t)output*((input+255)/256)*98;
    return fmt_bytes(fmt,input,output);
  };
  auto expert_scale_bytes=[&](int input,int output)->size_t {
    if(fmt==5||fmt==6) return 1;   // ignored by the corresponding kernel
    return fmt_scale_bytes(fmt,input,output,qgs);
  };
  for (int e=0;e<nb;e++) {
    id<MTLBuffer> b;
    if(!(b=resolve(g[e],expert_weight_bytes(D,Iinter),&ag[e]))) return unresolved(); add_use(b);
    if(!(b=resolve(u[e],expert_weight_bytes(D,Iinter),&au[e]))) return unresolved(); add_use(b);
    if(!(b=resolve(d[e],expert_weight_bytes(Iinter,D),&ad[e]))) return unresolved(); add_use(b);
    if(!(b=resolve(gs[e],expert_scale_bytes(D,Iinter),&sgv[e]))) return unresolved(); add_use(b);
    if(!(b=resolve(us[e],expert_scale_bytes(D,Iinter),&suv[e]))) return unresolved(); add_use(b);
    if(!(b=resolve(ds[e],expert_scale_bytes(Iinter,D),&sdv[e]))) return unresolved(); add_use(b);
  }
  std::vector<int> erow(R); for(int e=0;e<nb;e++) for(int r=0;r<nr[e];r++) erow[xoff[e]+r]=e;
  auto shb=[&](const void*p,size_t n){ return [g_dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]; };
  id<MTLBuffer> bag=shb(ag.data(),nb*8), bau=shb(au.data(),nb*8), bad=shb(ad.data(),nb*8);
  id<MTLBuffer> bsg=shb(sgv.data(),nb*8), bsu=shb(suv.data(),nb*8), bsd=shb(sdv.data(),nb*8);
  id<MTLBuffer> berow=shb(erow.data(),R*4);
  if (!bag || !bau || !bad || !bsg || !bsu || !bsd || !berow) return nil;
  memcpy([xg_buf contents], xg, (size_t)R*D*4);

  id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
  if (!e) return nil;
  // E5 (COLI_METAL_RESSET=1): the queue-attached MTLResidencySet already guarantees these
  // buffers are resident, so skip the per-buffer declaration whose count scales with LRU
  // cache size (mechanism history v5). Residency sets don't do hazard tracking (Apple docs),
  // but none was load-bearing here: every buffer in `use` is MTLResourceUsageRead-only and
  // referenced only indirectly (moe_gemv dereferences waddr[]/saddr[] baked into bag/bsg's
  // contents), so there's no GPU-side write to serialize against; the one real hazard -- a
  // slab unregistered+freed+reused while an async in-flight CB still reads it -- is a
  // CPU-write race outside Metal's hazard tracking either way, held by the engine's own slot
  // lifecycle, not by useResource:. See docs/experiments/e5-metal-residency-set.md UNCERTAINTIES.
  if (!g_resset_enabled) {
    for(auto&b:use) [e useResource:b usage:MTLResourceUsageRead];
  }
  auto gemv=[&](id<MTLBuffer> wa,id<MTLBuffer> sa,id<MTLBuffer> xin,id<MTLBuffer> y,int O,int K,int Kin){
    int NT=R*O;
    [e setComputePipelineState:g_moe_gemv];
    [e setBuffer:wa offset:0 atIndex:0];[e setBuffer:sa offset:0 atIndex:1];[e setBuffer:berow offset:0 atIndex:2];
    [e setBuffer:xin offset:0 atIndex:3];[e setBuffer:y offset:0 atIndex:4];
    [e setBytes:&O length:4 atIndex:5];[e setBytes:&K length:4 atIndex:6];[e setBytes:&Kin length:4 atIndex:7];[e setBytes:&fmt length:4 atIndex:8];
    [e setBytes:&NT length:4 atIndex:9];[e setBytes:&qgs length:4 atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)NT+3)/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; };
  gemv(bag,bsg,xg_buf,gg_buf,Iinter,D,D);                     // gate
  gemv(bau,bsu,xg_buf,uu_buf,Iinter,D,D);                     // up
  [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  [e setComputePipelineState:clamped ? g_moe_silu_clamped : g_moe_silu];
  [e setBuffer:gg_buf offset:0 atIndex:0];[e setBuffer:uu_buf offset:0 atIndex:1];
  if (clamped) [e setBytes:&swiglu_limit length:sizeof(float) atIndex:2];
  [e dispatchThreads:MTLSizeMake((size_t)R*Iinter,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
  [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  if (fmt == 6) {   /* rotate the down-projection input in place: same block-diagonal
                     * tiling as quant.h e8_rot_rows (largest power of two dividing the
                     * remainder, capped at 4096 for threadgroup memory) */
    int off = 0;
    while (off < Iinter) {
      int rem = Iinter - off, n = rem & (-rem);
      while (n > 32768) n >>= 1;   /* CPU tiling rule (e8_rot_rows); sizes pre-validated above */
      id<MTLBuffer> sb = fwht_signs(n);
      [e setComputePipelineState:g_moe_fwht];
      [e setBuffer:gg_buf offset:0 atIndex:0];[e setBuffer:sb offset:0 atIndex:1];
      [e setBytes:&Iinter length:4 atIndex:2];[e setBytes:&off length:4 atIndex:3];
      [e setBytes:&n length:4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake((size_t)R,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      off += n;
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
  gemv(bad,bsd,gg_buf,hh_buf,D,Iinter,Iinter);                // down
  { std::lock_guard<std::mutex> lock(g_moe_stats_mtx); g_t_setup += mnow() - ts_start; }
  [e endEncoding]; lease_bag_submit(cb,&lease_scope.bag);
  test_pause_before_commit();   // one-shot harness hook; no-op unless armed
  [cb commit];
  return cb;
}

// Wait + error-check + scatter-add hh into out. Returns 0 on GPU fault.
static int moe_finish(id<MTLCommandBuffer> cb, id<MTLBuffer> hh_buf, int nb, int R, int D,
                      const int *rows, const float *rw, float *out) {
  double t0 = mnow();
  [cb waitUntilCompleted];
  double ts_gpu = mnow();
  { std::lock_guard<std::mutex> lock(g_moe_stats_mtx);
    g_t_gpu += ts_gpu - t0;
    g_t_kernel += [cb GPUEndTime] - [cb GPUStartTime];
  }
  { std::lock_guard<std::mutex> tst(g_test_hook_mtx);
    if (g_test_inject_moe_fault) { std::lock_guard<std::mutex> lock(g_moe_stats_mtx); ++g_moe_fb; return 0; } }
  if (cb.status != MTLCommandBufferStatusCompleted) {
    fprintf(stderr, "[metal] moe_block cmdbuf error (nb=%d R=%d): %s\n", nb, R,
            cb.error ? [[cb.error localizedDescription] UTF8String] : "?");
    std::lock_guard<std::mutex> lock(g_moe_stats_mtx); ++g_moe_fb; return 0;
  }
  const float *hh=(const float*)[hh_buf contents];
  for(int gr=0;gr<R;gr++){ float *os=out+(size_t)rows[gr]*D, w=rw[gr]; const float *hr=hh+(size_t)gr*D;
    for(int dd=0;dd<D;dd++) os[dd]+=w*hr[dd]; }
  std::lock_guard<std::mutex> lock(g_moe_stats_mtx);
  g_t_scatter += mnow() - ts_gpu;
  g_moe_ok++; g_moe_experts += nb;
  return 1;
}

extern "C" int coli_metal_moe_block(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                          const int *rows, const float *rw, float *out, int S) {
  BackendCallGuard call;
  if (!call.active) return 0;
  (void)S;
  @autoreleasepool {
    int R = 0; for (int e=0;e<nb;e++) R += nr[e];
    if (R == 0) return 1;
    g_xg = ensure(g_xg,&g_xg_cap,(size_t)R*D*4);
    g_gg = ensure(g_gg,&g_gg_cap,(size_t)R*Iinter*4);
    g_uu = ensure(g_uu,&g_uu_cap,(size_t)R*Iinter*4);
    g_hh = ensure(g_hh,&g_hh_cap,(size_t)R*D*4);
    id<MTLCommandBuffer> cb = moe_submit_impl(nb,D,Iinter,fmt,qgs,0,0.0f,g,u,d,gs,us,ds,xg,xoff,nr,R,g_xg,g_gg,g_uu,g_hh);
    if (!cb) return 0;
    return moe_finish(cb,g_hh,nb,R,D,rows,rw,out);
  }
}

extern "C" int coli_metal_moe_block_clamped(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                         const int *rows, const float *rw, float *out, int S,
                          float swiglu_limit) {
  BackendCallGuard call;
  if (!call.active) return 0;
  (void)S;
  if (!(swiglu_limit > 0.0f)) return 0;
  @autoreleasepool {
    int R = 0; for (int e=0;e<nb;e++) R += nr[e];
    if (R == 0) return 1;
    g_xg = ensure(g_xg,&g_xg_cap,(size_t)R*D*4);
    g_gg = ensure(g_gg,&g_gg_cap,(size_t)R*Iinter*4);
    g_uu = ensure(g_uu,&g_uu_cap,(size_t)R*Iinter*4);
    g_hh = ensure(g_hh,&g_hh_cap,(size_t)R*D*4);
    id<MTLCommandBuffer> cb = moe_submit_impl(nb,D,Iinter,fmt,qgs,1,swiglu_limit,
        g,u,d,gs,us,ds,xg,xoff,nr,R,g_xg,g_gg,g_uu,g_hh);
    if (!cb) return 0;
    return moe_finish(cb,g_hh,nb,R,D,rows,rw,out);
  }
}

// Async two-phase API: begin submits the block (own scratch, no wait) so the CPU can
// overlap disk loads with GPU compute; end waits + scatters. Handle owns everything,
// including the completed result; neither terminal accesses device globals.
struct ColiMetalMoeHandle {
  id<MTLCommandBuffer> cb; id<MTLBuffer> hh;
  std::vector<int> rows; std::vector<float> rwv;
  int nb, R, D;
  std::mutex terminal_mtx;
  bool terminal=false;
  void release_admission() {
    std::lock_guard<std::mutex> lk(g_slab_mtx);
    if (g_guarded_calls>0) --g_guarded_calls;
    if (g_guarded_calls==0) g_guarded_calls_drained.notify_all();
  }
};
extern "C" ColiMetalMoeHandle* coli_metal_moe_block_begin(int nb, int D, int Iinter, int fmt, int qgs,
                         const void *const *g, const void *const *u, const void *const *d,
                         const float *const *gs, const float *const *us, const float *const *ds,
                         const float *xg, const int *xoff, const int *nr,
                          const int *rows, const float *rw) {
  BackendCallGuard call;
  if (!call.active) return nullptr;
  @autoreleasepool {
    int R = 0; for (int e=0;e<nb;e++) R += nr[e];
    if (R == 0 || !g_dev) return nullptr;
    id<MTLBuffer> bxg=[g_dev newBufferWithLength:(size_t)R*D*4 options:g_res_opts];
    id<MTLBuffer> bgg=[g_dev newBufferWithLength:(size_t)R*Iinter*4 options:g_res_opts];
    id<MTLBuffer> buu=[g_dev newBufferWithLength:(size_t)R*Iinter*4 options:g_res_opts];
    id<MTLBuffer> bhh=[g_dev newBufferWithLength:(size_t)R*D*4 options:g_res_opts];
    id<MTLCommandBuffer> cb = moe_submit_impl(nb,D,Iinter,fmt,qgs,0,0.0f,g,u,d,gs,us,ds,xg,xoff,nr,R,bxg,bgg,buu,bhh);
    if (!cb) return nullptr;
    ColiMetalMoeHandle *h = new ColiMetalMoeHandle();
    h->cb=cb; h->hh=bhh; h->rows.assign(rows,rows+R); h->rwv.assign(rw,rw+R);
    h->nb=nb; h->R=R; h->D=D;
    call.detach_admission();
    return h;
  }
}
extern "C" int coli_metal_moe_block_end(ColiMetalMoeHandle *h, float *out) {
  if (!h) return 0;
  {
    std::lock_guard<std::mutex> lk(h->terminal_mtx);
    if (h->terminal) return 0;
    h->terminal=true;
  }
  int ok = 0;
  @autoreleasepool { ok = moe_finish(h->cb,h->hh,h->nb,h->R,h->D,h->rows.data(),h->rwv.data(),out); }
  h->release_admission();
  delete h;
  return ok;
}
extern "C" void coli_metal_moe_block_abandon(ColiMetalMoeHandle *h) {
  if (!h) return;
  {
    std::lock_guard<std::mutex> lk(h->terminal_mtx);
    if (h->terminal) return;
    h->terminal=true;
  }
  h->release_admission();
  delete h;
}

/* ---- Standalone elementwise / normalization ops --------------------------------

 These are thin wrappers around the already-compiled g_a_rms / g_a_add / g_moe_silu
 pipelines.  Each helper allocates a Managed (私密) buffer so the initial CPU-side
 floating-point data survives for GPU reads, then uses `blitSynchronizeResource` +
 `blitFromResource:toBuffer` to push back the GPU result into caller's ptr.  */

// Push initial bytes from a CPU pointer into a Managed buffer and return the buffer.
static id<MTLBuffer> cpubuf(id<MTLDevice> dev, const void *cpu, size_t len) {
  id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeManaged];
  if (!b) return nil;
  memcpy(b.contents, cpu, len);
  [b didModifyRange:NSMakeRange(0, (NSUInteger)len)];
  return b;
}

extern "C" int coli_metal_rmsnorm(float *x, const float *w, int nrows, int D, float eps) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev) return 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> xb = cpubuf(g_dev, x, (size_t)nrows*D*4);
    id<MTLBuffer> wb = cpubuf(g_dev, w, (size_t)D*4);
    if (!xb || !wb) return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int tgsz = 256;
    [e setComputePipelineState:g_a_rms];
    [e setBuffer:xb offset:0 atIndex:0]; [e setBuffer:wb offset:0 atIndex:1];
    [e setBytes:&D length:4 atIndex:2]; [e setBytes:&eps length:4 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(nrows,1,1) threadsPerThreadgroup:MTLSizeMake(tgsz,1,1)];
    [e endEncoding];
    { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl synchronizeResource:xb]; [bl endEncoding]; }
    [cb commit]; [cb waitUntilCompleted];
    memcpy(x, xb.contents, (size_t)nrows * D * 4);
    return cb.status != MTLCommandBufferStatusError;
  }
}

extern "C" int coli_metal_add(float *y, const float *a, size_t n) {
  if (n == 0) return 1;   // no-op: touches no backend state
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev) return 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> yb = cpubuf(g_dev, y, n*4);
    id<MTLBuffer> ab = cpubuf(g_dev, a, n*4);
    if (!yb || !ab) return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int tgsz = 256;
    [e setComputePipelineState:g_a_add];
    [e setBuffer:yb offset:0 atIndex:0]; [e setBuffer:ab offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake((uint32_t)n,1,1) threadsPerThreadgroup:MTLSizeMake(tgsz,1,1)];
    [e endEncoding];
    { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl synchronizeResource:yb]; [bl endEncoding]; }
    [cb commit]; [cb waitUntilCompleted];
    memcpy(y, yb.contents, n*4);
    return cb.status != MTLCommandBufferStatusError;
  }
}

extern "C" int coli_metal_silu_mul_clamped(float *g, const float *u, size_t n, float limit) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || n == 0 || !(limit > 0.0f)) return n == 0 ? 1 : 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> gb = cpubuf(g_dev, g, n*4);
    id<MTLBuffer> ub = cpubuf(g_dev, u, n*4);
    if (!gb || !ub) return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_moe_silu_clamped];
    [e setBuffer:gb offset:0 atIndex:0]; [e setBuffer:ub offset:0 atIndex:1];
    [e setBytes:&limit length:sizeof(float) atIndex:2];
    [e dispatchThreads:MTLSizeMake((uint32_t)n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [e endEncoding];
    { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl synchronizeResource:gb]; [bl endEncoding]; }
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return 0;
    memcpy(g, gb.contents, n*4);
    return 1;
  }
}

extern "C" int coli_metal_silu_mul(float *g, const float *u, size_t n) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || n == 0) return n == 0 ? 1 : 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> gb = cpubuf(g_dev, g, n*4);
    id<MTLBuffer> ub = cpubuf(g_dev, u, n*4);
    if (!gb || !ub) return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int tgsz = 256;
    [e setComputePipelineState:g_moe_silu];
    [e setBuffer:gb offset:0 atIndex:0]; [e setBuffer:ub offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake((uint32_t)n,1,1) threadsPerThreadgroup:MTLSizeMake(tgsz,1,1)];
    [e endEncoding];
    { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl synchronizeResource:gb]; [bl endEncoding]; }
    [cb commit]; [cb waitUntilCompleted];
    memcpy(g, gb.contents, n*4);
    return cb.status != MTLCommandBufferStatusError;
  }
}

// — KV cache row write & clear —

// Standalone KV operations are unavailable (C30e row 22). Callers own the
// CPU update. Refuse before touching cache memory or creating a command buffer.
extern "C" int coli_metal_kv_write(float *Lc, float *Rc, const float *L_raw, const float *R_raw,
    const float *kv_a_ln, int S, int pos_base, int kv_lora, int qk_rope, float eps, float theta) {
  return 0;
}

extern "C" int coli_metal_kv_clear(float *Lc, float *Rc, int from, int to, int kv_lora, int qk_rope) {
  return 0;
}

// — KDA state recurrence —

extern "C" int coli_metal_kda_state(float *S, const float *qn, const float *kn, const float *vh,
                                     const float *alpha, const float *beta, float *oh,
                                     int H, int hd) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || H <= 0) return H <= 0 ? 1 : 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> bS = wrap(S,        (size_t)H * hd * hd * sizeof(float));
    id<MTLBuffer> bqn = wrap(qn,      (size_t)H * hd * sizeof(float));
    id<MTLBuffer> bkn = wrap(kn,      (size_t)H * hd * sizeof(float));
    id<MTLBuffer> bvh = wrap(vh,      (size_t)H * hd * sizeof(float));
    id<MTLBuffer> balph = wrap(alpha, (size_t)H * hd * sizeof(float));
    id<MTLBuffer> bbet = wrap(beta,   (size_t)H * sizeof(float));
    id<MTLBuffer> boh = wrap(oh,      (size_t)H * hd * sizeof(float));
    if (!bS || !bqn || !bkn || !bvh || !balph || !bbet || !boh) return 0;
    uint32_t total = (uint32_t)H * (uint32_t)hd;
    uint32_t tg = 256, ntg = (total + tg - 1) / tg;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_kda_state];
    [e setBuffer:bS    offset:0 atIndex:0];
    [e setBuffer:bqn   offset:0 atIndex:1];
    [e setBuffer:bkn   offset:0 atIndex:2];
    [e setBuffer:bvh   offset:0 atIndex:3];
    [e setBuffer:balph offset:0 atIndex:4];
    [e setBuffer:bbet  offset:0 atIndex:5];
    [e setBuffer:boh   offset:0 atIndex:6];
    [e setBytes:&H length:4 atIndex:7];
    [e setBytes:&hd length:4 atIndex:8];
    [e dispatchThreads:MTLSizeMake(ntg * tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    { memcpy(oh, [boh contents], (size_t)H * hd * sizeof(float)); }
    return cb.status != MTLCommandBufferStatusError;
  }
}

// — KDA Conv1d + SiLU (one projection) —

extern "C" int coli_metal_kda_conv_silu(float *conv_win, float *vec, const float *taps, int P, int K) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || P <= 0) return P <= 0 ? 1 : 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> bwin = wrap(conv_win, (size_t)P * K * sizeof(float));
    id<MTLBuffer> bvec = wrap(vec,      (size_t)P * sizeof(float));
    id<MTLBuffer> btap = wrap(taps,     (size_t)P * K * sizeof(float));
    if (!bwin || !bvec || !btap) return 0;

    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_kda_conv_silu];
    [e setBuffer:bwin offset:0 atIndex:0];
    [e setBuffer:bvec offset:0 atIndex:1];
    [e setBuffer:btap offset:0 atIndex:2];

    int Pv = P; int Kv = K;
    [e setBytes:&Pv length:4 atIndex:3];
    [e setBytes:&Kv length:4 atIndex:4];

    uint32_t tg = 256, ntg = (P + tg - 1) / tg;
    [e dispatchThreads:MTLSizeMake(ntg * tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
  }
}

// — KDA L2 normalization (q and k, in-place) —

extern "C" int coli_metal_kda_l2_norm(float *q, float *k, int H, int hd, float qscale) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || H <= 0) return H <= 0 ? 1 : 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBuffer> bq = wrap(q, (size_t)H * hd * sizeof(float));
    id<MTLBuffer> bk = wrap(k, (size_t)H * hd * sizeof(float));
    if (!bq || !bk) return 0;

    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_kda_l2_norm];
    [e setBuffer:bq offset:0 atIndex:0];
    [e setBuffer:bk offset:0 atIndex:1];

    int Hv = H; int hdv = hd;
    [e setBytes:&Hv length:4 atIndex:2];
    [e setBytes:&hdv length:4 atIndex:3];
    [e setBytes:&qscale length:sizeof(float) atIndex:4];

    uint32_t tg = 256, ntg = (H + tg - 1) / tg;
    [e dispatchThreads:MTLSizeMake(ntg * tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    return cb.status != MTLCommandBufferStatusError;
  }
}

/* ---------- KDA fused token step ----------
 * Single command buffer: conv_silu(q,k,v) → l2_norm(q,k) → state recurrence.
 * Alpha and beta are precomputed on CPU (graw+dt → alpha, braw → beta).
 * oh[] is written by state kernel; caller must zero before call.
 * After return, CPU performs per-head RMSNorm + sigmoid gate from oh → on. */
extern "C" int coli_metal_kda_fused_token(
    float *win_q, float *qt,
    float *win_k, float *kt,
    float *win_v, float *tv,
    const float *taps_q, const float *taps_k, const float *taps_v,
    float *S,
    const float *alpha, const float *beta,
    float *oh,
    int P, int K, int H, int hd) {
  BackendCallGuard call;
  if (!call.active) return 0;
  if (!g_dev || P <= 0 || H <= 0) return 0;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];

    // Pre-wrap all buffers
    size_t P_K_sz = (size_t)P * K * sizeof(float);
    size_t P_sz   = (size_t)P * sizeof(float);
    size_t S_sz   = (size_t)H * hd * hd * sizeof(float);
    size_t a_sz   = (size_t)H * hd * sizeof(float);
    size_t b_sz   = (size_t)H * sizeof(float);

    // Persistent (model-lifetime) buffers: wrap once and reuse. win_* and S are 16 KB-aligned
    // (afcalloc) so these are zero-copy — GPU writes to conv windows and state land directly
    // in host memory and persist to the next token. taps are read-only constants.
    id<MTLBuffer> bwin_q = wrap_persistent(win_q, P_K_sz);
    id<MTLBuffer> bwin_k = wrap_persistent(win_k, P_K_sz);
    id<MTLBuffer> bwin_v = wrap_persistent(win_v, P_K_sz);
    id<MTLBuffer> btap_q = wrap_persistent(taps_q, P_K_sz);
    id<MTLBuffer> btap_k = wrap_persistent(taps_k, P_K_sz);
    id<MTLBuffer> btap_v = wrap_persistent(taps_v, P_K_sz);
    id<MTLBuffer> bS     = wrap_persistent(S, S_sz);
    // Transient (per-forward) buffers: pointers change each call, so wrap fresh every time.
    id<MTLBuffer> bqt    = wrap(qt, P_sz);
    id<MTLBuffer> bkt    = wrap(kt, P_sz);
    id<MTLBuffer> btv    = wrap(tv, P_sz);
    id<MTLBuffer> balph  = wrap(alpha, a_sz);
    id<MTLBuffer> bbet   = wrap(beta, b_sz);
    id<MTLBuffer> boh    = wrap(oh, a_sz);

    #define _BT(b) ((b)?(void*)1:(void*)0)
    if(!bwin_q||!bwin_k||!bwin_v||!bqt||!bkt||!btv||
       !btap_q||!btap_k||!btap_v||!bS||!balph||!bbet||!boh){
      fprintf(stderr,"[FUSED] wrap nil: q=%p k=%p v=%p qt=%p kt=%p tv=%p tq=%p tk=%p tv2=%p S=%p a=%p b=%p oh=%p\n",
              _BT(bwin_q),_BT(bwin_k),_BT(bwin_v),_BT(bqt),_BT(bkt),_BT(btv),
              _BT(btap_q),_BT(btap_k),_BT(btap_v),_BT(bS),_BT(balph),_BT(bbet),_BT(boh));
      return 0;
    }
    #undef _BT

    /* -- Dispatch 1-3: conv_silu for q, k, v -- */
    { // conv q
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:g_kda_conv_silu];
      [e setBuffer:bwin_q offset:0 atIndex:0];
      [e setBuffer:bqt    offset:0 atIndex:1];
      [e setBuffer:btap_q offset:0 atIndex:2];
      int Pv=P, Kv=K;
      [e setBytes:&Pv length:4 atIndex:3];
      [e setBytes:&Kv length:4 atIndex:4];
      uint32_t tg=256, ntg=(P+tg-1)/tg;
      [e dispatchThreads:MTLSizeMake(ntg*tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
      [e endEncoding];
    }
    { // conv k
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:g_kda_conv_silu];
      [e setBuffer:bwin_k offset:0 atIndex:0];
      [e setBuffer:bkt    offset:0 atIndex:1];
      [e setBuffer:btap_k offset:0 atIndex:2];
      int Pv=P, Kv=K;
      [e setBytes:&Pv length:4 atIndex:3];
      [e setBytes:&Kv length:4 atIndex:4];
      uint32_t tg=256, ntg=(P+tg-1)/tg;
      [e dispatchThreads:MTLSizeMake(ntg*tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
      [e endEncoding];
    }
    { // conv v
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:g_kda_conv_silu];
      [e setBuffer:bwin_v offset:0 atIndex:0];
      [e setBuffer:btv    offset:0 atIndex:1];
      [e setBuffer:btap_v offset:0 atIndex:2];
      int Pv=P, Kv=K;
      [e setBytes:&Pv length:4 atIndex:3];
      [e setBytes:&Kv length:4 atIndex:4];
      uint32_t tg=256, ntg=(P+tg-1)/tg;
      [e dispatchThreads:MTLSizeMake(ntg*tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
      [e endEncoding];
    }

    /* -- Dispatch 4: l2_norm on q, k -- */
    {
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:g_kda_l2_norm];
      [e setBuffer:bqt offset:0 atIndex:0];
      [e setBuffer:bkt offset:0 atIndex:1];
      int Hv=H, hdv=hd;
      float qs = 1.f / sqrtf((float)hd);
      [e setBytes:&Hv length:4 atIndex:2];
      [e setBytes:&hdv length:4 atIndex:3];
      [e setBytes:&qs length:sizeof(float) atIndex:4];
      uint32_t tg=256, ntg=(H+tg-1)/tg;
      [e dispatchThreads:MTLSizeMake(ntg*tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
      [e endEncoding];
    }

    /* -- Dispatch 5: state recurrence -- */
    {
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:g_kda_state];
      [e setBuffer:bS    offset:0 atIndex:0];
      [e setBuffer:bqt   offset:0 atIndex:1];
      [e setBuffer:bkt   offset:0 atIndex:2];
      [e setBuffer:btv   offset:0 atIndex:3];
      [e setBuffer:balph offset:0 atIndex:4];
      [e setBuffer:bbet  offset:0 atIndex:5];
      [e setBuffer:boh   offset:0 atIndex:6];
      [e setBytes:&H length:4 atIndex:7];
      [e setBytes:&hd length:4 atIndex:8];
      uint32_t total=(uint32_t)H*(uint32_t)hd;
      uint32_t tg=256, ntg=(total+tg-1)/tg;
      [e dispatchThreads:MTLSizeMake(ntg*tg,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
      [e endEncoding];
    }

    [cb commit];
    [cb waitUntilCompleted];
    memcpy(oh, [boh contents], (size_t)H * hd * sizeof(float));
    memcpy(S, [bS contents], S_sz);
    memcpy(win_q, [bwin_q contents], P_K_sz);
    memcpy(win_k, [bwin_k contents], P_K_sz);
    memcpy(win_v, [bwin_v contents], P_K_sz);
    return cb.status != MTLCommandBufferStatusError;
  }
}
