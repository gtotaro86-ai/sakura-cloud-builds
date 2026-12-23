// Eigener Viterbi-Encoder fuer die offenen Trellis-Formate TQ2_T (K=8), TQK6 und TQK7.
// Formatdefinition: agentionai/llama.cpp (MIT), ggml-common.h. Dieser Encoder ist eigenstaendig geschrieben.
#pragma once
#include <stddef.h>
#include <stdint.h>
// x: n Gewichte (Vielfaches von 128), w: optionale Wichtigkeit je Gewicht oder NULL,
// out: gepackte Bloecke, iters: Skalen-Verfeinerungen (2 ist ein guter Wert). Gibt Bytes zurueck.
size_t tq_viterbi_encode(const float *x, const float *w, size_t n, int K, int iters, void *out);
