// Quantisieren und Dekodieren eines Gewichtsblocks, parallel ueber die Zeilen.
#include "tq_viterbi.h"
#include "ggml.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
enum { GROUP = 128 };
static void hadamard(float *x, int n) {
  for (int h = 1; h < n; h *= 2) for (int i = 0; i < n; i += 2*h) for (int j = i; j < i+h; j++) { float a = x[j], b = x[j+h]; x[j] = a+b; x[j+h] = a-b; }
  const float s = 1.0f / sqrtf((float) n); for (int i = 0; i < n; i++) x[i] *= s; }
// Festes Vorzeichenmuster, damit jeder Lauf dieselbe Rotation benutzt.
static float sign_at(int i) { uint32_t v = (uint32_t) i * 2654435761u; v ^= v >> 15; v *= 2246822519u; v ^= v >> 13; return (v & 1) ? -1.f : 1.f; }
typedef struct { float a; int i; } item;
static int cmp(const void *p, const void *q) { float a = ((const item *) p)->a, b = ((const item *) q)->a; return (a < b) - (a > b); }
// Bestmoegliche direkte ternaere Naeherung {-d, 0, d} je Gruppe, ohne Nachtraining.
static void ternary(const float *x, const float *w, float *y) {
  item it[GROUP]; for (int i = 0; i < GROUP; i++) it[i] = (item){fabsf(x[i]), i}; qsort(it, GROUP, sizeof *it, cmp);
  double sx = 0, sw = 0, best = 0; float d = 0; int k = 0;
  for (int i = 0; i < GROUP; i++) { double q = w[it[i].i]; sx += q*it[i].a; sw += q; if (sw > 0 && sx*sx/sw > best) { best = sx*sx/sw; d = sx/sw; k = i+1; } }
  for (int i = 0; i < GROUP; i++) y[it[i].i] = i < k ? copysignf(d, x[it[i].i]) : 0; }
// Fuenf Stufen {-2..2}*d mit Skalensuche.
static void five(const float *x, const float *w, float *y) {
  float mx = 0; for (int i = 0; i < GROUP; i++) mx = fmaxf(mx, fabsf(x[i])); memset(y, 0, GROUP*sizeof *y); if (mx == 0) return;
  double best = 0; float bd = 0, bs = 0;
  for (int s = 0; s < 64; s++) { float d = mx * (0.12f + 0.45f*s/63); double xc = 0, cc = 0;
    for (int i = 0; i < GROUP; i++) { float c = fminf(2, fmaxf(-2, rintf(x[i]/d))); xc += w[i]*x[i]*c; cc += w[i]*c*c; }
    if (cc > 0 && xc*xc/cc > best) { best = xc*xc/cc; bd = xc/cc; bs = d; } }
  for (int i = 0; i < GROUP; i++) y[i] = bs > 0 ? bd*fminf(2, fmaxf(-2, rintf(x[i]/bs))) : 0; }
double tq_bits(int type, int n) { return type >= 0 ? 8.0*ggml_row_size(type, n)/n : type == -3 ? 1.6875 : 2.5; }
// type: GGML-Typ, -3 ternaer, -5 fuenfstufig. viterbi=1 nutzt unseren Encoder. Rueckgabe 0 = in Ordnung.
int tq_roundtrip(int type, int viterbi, int rotate, const float *x, const float *w, int64_t rows, int n, float *y) {
  if (n % 256 || (rotate && (n & (n-1)))) return 1;
  if (viterbi && type != 144 && type != 145 && type != 146) return 2;
  if (type >= 0) { ggml_quantize_init(type); if (!ggml_get_type_traits(type)->to_float) return 3; }
  int bad = 0;
  #pragma omp parallel for schedule(dynamic)
  for (int64_t r = 0; r < rows; r++) {
    float *z = malloc(n*sizeof *z), *u = malloc(n*sizeof *u), *o = y + r*n; void *q = malloc(n*8);
    memcpy(z, x + r*n, n*sizeof *z); for (int i = 0; i < n; i++) u[i] = w && !rotate ? w[i] : 1.f;
    if (rotate) { for (int i = 0; i < n; i++) z[i] *= sign_at(i); hadamard(z, n); }
    if (type < 0) for (int i = 0; i < n; i += GROUP) { if (type == -3) ternary(z+i, u+i, o+i); else five(z+i, u+i, o+i); }
    else {
      size_t sz = viterbi ? tq_viterbi_encode(z, NULL, n, type == 144 ? 8 : type == 145 ? 6 : 7, 1, q)
                          : ggml_quantize_chunk(type, z, q, 0, 1, n, u);
      if (sz != ggml_row_size(type, n)) {
        #pragma omp atomic write
        bad = 1;
      } else ggml_get_type_traits(type)->to_float(q, o, n); }
    if (rotate) { hadamard(o, n); for (int i = 0; i < n; i++) o[i] *= sign_at(i); }
    free(z); free(u); free(q); }
  return bad ? 4 : 0; }
