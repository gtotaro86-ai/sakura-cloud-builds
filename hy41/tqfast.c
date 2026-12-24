// Schneller Viterbi-Encoder fuer TQ2_T (K=8), TQK7 und TQK6 mit 15-Bit-Zustaenden.
// Formatdefinition: agentionai/llama.cpp (MIT), ggml-common.h. Eigenstaendig geschrieben.
// Je Schritt werden nur die besten B von 2^(15-K) Ueberlappungen weiterverfolgt (B=0: alle).
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml.h"
#include "ggml-common.h"
#ifndef TAILS
#define TAILS 2
#endif
enum { SB = 15, NS = 1 << SB, T = 32, G = 128 };
static float CB[4096]; static int32_t I0[NS] __attribute__((aligned(64))), I1[NS] __attribute__((aligned(64)));
__attribute__((constructor)) static void init(void) {
  for (int i = 0; i < 4096; i++) CB[i] = ggml_fp16_to_fp32(tq2t_lut_f16[i]);
  for (uint32_t s = 0; s < NS; s++) { I0[s] = tq2t_hyb_index(2*s); I1[s] = tq2t_hyb_index(2*s+1); } }
typedef struct { float A[T][2048], B[T][2048], g[NS/64] , ng_[NS/64], v[256]; int32_t b[NS/64]; uint16_t back[T][NS/64]; float tmp[NS/64]; } __attribute__((aligned(64))) work;

static float kth(float *a, int n, int k) { // k-kleinster Wert (Quickselect)
  int l = 0, r = n-1; while (l < r) { float p = a[(l+r)/2]; int i = l, j = r; while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } } if (k <= j) r = j; else if (k >= i) l = i; else break; } return a[k]; }

// m<0: offener Pfad, sonst Anfang und Ende auf Ueberlappung m festgelegt.
static float run(work *k, int K, int B, int m, uint16_t *st) {
  const int ng = NS >> K, nk = 1 << K, hs = SB - K; float *g = k->g, *n = k->ng_;
  for (int i = 0; i < ng; i++) g[i] = (m < 0 || i == m) ? 0.f : FLT_MAX;
  float best = FLT_MAX; int bs = -1;
  for (int t = 0; t < T; t++) {
    float lim = FLT_MAX; if (B && B < ng && t && t < T) { memcpy(k->tmp, g, ng*sizeof *g); lim = kth(k->tmp, ng, B-1); }
    for (int i = 0; i < ng; i++) { n[i] = FLT_MAX; k->b[i] = 0; }
    const float *A = k->A[t], *Bt = k->B[t]; const int last = t == T-1;
    for (int r = 0; r < ng; r++) { if (g[r] > lim || g[r] == FLT_MAX) continue;
      const int32_t *i0 = I0 + (size_t) r*nk, *i1 = I1 + (size_t) r*nk; const __m256 gr = _mm256_set1_ps(g[r]);
      // Zustand s = r<<K | c, neue Ueberlappung = s & (ng-1), Herkunft h = s >> hs
      if (last) { for (int c = 0; c < nk; c++) { int s = r*nk + c; if (m >= 0 && (s & (ng-1)) != m) continue; float e = g[r] + A[i0[c]] + Bt[i1[c]]; if (e < best) { best = e; bs = s; } } continue; }
      for (int c = 0; c < nk; c += 8) { const int s = r*nk + c; const int o = s & (ng-1);
        __m256 e = _mm256_add_ps(gr, _mm256_add_ps(_mm256_i32gather_ps(A, _mm256_load_si256((const __m256i *)(i0+c)), 4), _mm256_i32gather_ps(Bt, _mm256_load_si256((const __m256i *)(i1+c)), 4)));
        __m256 q = _mm256_load_ps(n+o), lt = _mm256_cmp_ps(e, q, _CMP_LT_OQ);
        _mm256_store_ps(n+o, _mm256_blendv_ps(q, e, lt));
        _mm256_store_si256((__m256i *)(k->b+o), _mm256_blendv_epi8(_mm256_load_si256((const __m256i *)(k->b+o)), _mm256_set1_epi32(s >> hs), _mm256_castps_si256(lt))); } }
    if (!last) { for (int i = 0; i < ng; i++) k->back[t+1][i] = k->b[i]; float *x = g; g = n; n = x; } }
  if (bs < 0) return FLT_MAX;
  for (int t = T-1; t >= 0; t--) { st[t] = bs; if (t) { int r = bs >> K; bs = (k->back[t][r] << hs) | r; } }
  return best; }

int B0 = 24; // schmaler offener Durchgang, er liefert nur die Kandidaten fuer den Ringschluss
size_t tqfast_row(const float *x, size_t n, int K, int B, int iters, void *out) {
  static _Thread_local work *k; if (!k) k = aligned_alloc(64, (sizeof(work)+63)/64*64);
  uint8_t *o = out; const size_t bs = 2 + 4*K; const int ng = NS >> K;
  for (size_t i = 0; i < n; i += G, x += G, o += bs) {
    memset(o, 0, bs); double ss = 0; for (int j = 0; j < G; j++) ss += x[j]*x[j]; if (!(ss > 0)) continue;
    float d = sqrt(ss/G); double be = DBL_MAX;
    for (int it = 0; it < iters; it++) {
      const float id = 1/d;
      for (int t = 0; t < T; t++) { float a = x[4*t]*id, b = x[4*t+1]*id, c = x[4*t+2]*id, e = x[4*t+3]*id;
        for (int j = 0; j < 2048; j++) { float p = CB[2*j], q = CB[2*j+1]; k->A[t][j] = (a-p)*(a-p)+(b-q)*(b-q); k->B[t][j] = (c-p)*(c-p)+(e-q)*(e-q); } }
      uint16_t s0[T], s1[T], s2[T], *st = s1; run(k, K, B0, -1, s0);
      const int m1 = s0[T-1] & (ng-1), m2 = s0[0] >> K; float e1 = m1 == m2 ? (memcpy(s1, s0, sizeof s0), 0) : run(k, K, B, m1, s1);
      if (m1 != m2) { if (TAILS > 1 || e1 == FLT_MAX) { float e2 = run(k, K, B, m2, s2); if (e2 < e1) { st = s2; e1 = e2; } } if (e1 == FLT_MAX) { run(k, K, 0, m1, s1); st = s1; } }
      double xc = 0, cc = 0, e = 0; float c[G];
      for (int t = 0; t < T; t++) { int a = I0[st[t]], b = I1[st[t]]; c[4*t] = CB[2*a]; c[4*t+1] = CB[2*a+1]; c[4*t+2] = CB[2*b]; c[4*t+3] = CB[2*b+1]; }
      for (int j = 0; j < G; j++) { xc += x[j]*c[j]; cc += c[j]*c[j]; }
      uint16_t h = ggml_fp32_to_fp16(xc/cc); const float dq = ggml_fp16_to_fp32(h); for (int j = 0; j < G; j++) { double r = x[j]-dq*c[j]; e += r*r; }
      if (e < be) { be = e; memset(o, 0, bs); memcpy(o, &h, 2); uint8_t *q = o+2;
        for (int t = 0; t < T; t++) { unsigned v = st[t] & ((1<<K)-1); if (K == 8) q[t] = v; else for (int b = 0; b < K; b++) { int p = (31-t)*K+b; q[p>>3] |= ((v>>b)&1) << (p&7); } } }
      d = dq; if (!(d > 0)) break; } }
  return n/G*bs; }

static void hadamard128(float *x) { for (int h = 1; h < G; h *= 2) for (int i = 0; i < G; i += 2*h) for (int j = i; j < i+h; j++) { float a = x[j], b = x[j+h]; x[j] = a+b; x[j+h] = a-b; }
  const float s = 1.0f/sqrtf(G); for (int i = 0; i < G; i++) x[i] *= s; }
// Zeilen drehen (Hadamard je 128, Vorzeichen +1) und packen. x wird veraendert. Rueckgabe: Fehlerquadrat und Energie in stat.
int tqfast_chunk(float *x, int64_t rows, int cols, int K, int B, int iters, uint8_t *out, double *stat) {
  if (cols % G) return 1; const size_t rs = (size_t) cols/G*(2+4*K); const int type = K == 8 ? 144 : K == 6 ? 145 : 146; if (ggml_row_size(type, cols) != rs) return 2;
  float *y = malloc(cols*sizeof *y); double err = 0, en = 0;
  for (int64_t r = 0; r < rows; r++, x += cols, out += rs) { for (int i = 0; i < cols; i += G) hadamard128(x+i);
    tqfast_row(x, cols, K, B, iters, out); ggml_get_type_traits(type)->to_float(out, y, cols); for (int i = 0; i < cols; i++) { double d = x[i]-y[i]; err += d*d; en += (double)x[i]*x[i]; } }
  free(y); stat[0] = err; stat[1] = en; return 0; }
