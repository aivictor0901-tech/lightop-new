// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Decode uses one 16-token tile per CTA. Prefill reuses every loaded
// weight across two tiles. Decode stages a 16 x 64 panel through
// LDS. Larger spans feed MMAC directly from the updated BF16 registers.
template <int Splits, int Tiles, bool Shared, bool Clamp>
__global__ __launch_bounds__(256) void post_project(Args p) {
#pragma clang fp contract(off)
  constexpr int Span = H / Splits;
  static_assert(Tiles == 1 || Tiles == 2);
  static_assert(H % Splits == 0 && Span % 64 == 0);
  const int t = threadIdx.x, wave = t / 64, r = t % 16, g = (t / 16) % 4;
  const int split = blockIdx.x, first = 16 * Tiles * blockIdx.y + r;
  if constexpr (Tiles == 1 && Splits == 112) {
    // Consecutive lanes move 64 features of one token. A padded LDS
    // transpose supplies four contiguous K fragments to each MMAC wave.
    __shared__ B4 act[4][16][17];
    __shared__ float projected[4][8][16], squares[16];
    const int rr = t / 16, col = t % 16, token = blockIdx.y * 16 + rr;
    const int id = token < p.rows ? token : 0;
    const int offset = split * 16 + col;
    const int i = id * (H / 4) + offset;
    const F4 gates = p.post[id];
    B4 v[4];
    using W = decltype(Bf16x2::load(p, r, 0));
    W w[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      v[s] = p.residual[id * (K / 4) + s * (H / 4) + offset];
      w[s] = Bf16x2::load(p, r, s * (H / 4) + split * 16 + wave * 4 + g);
    }
    F4 x = widen(p.x[i]);
    if constexpr (Shared)
      x = widen(round4(widen(p.shared[i]) + p.alpha * x));
    float sq = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      v[s] = update<Clamp>(v[s], x, gates[s]);
      act[s][rr][col] = v[s];
      F4 z = widen(v[s]);
      z *= z;
      sq += (z[0] + z[1]) + (z[2] + z[3]);
    }
#pragma unroll
    for (int mask = 8; mask; mask >>= 1)
      sq += __shfl_xor(sq, mask, 16);
    if (col == 0)
      squares[rr] = sq;
    __syncthreads();
    F4 tmp[2] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      tmp[s % 2] = Bf16x2::dot(act[s][r][wave * 4 + g], w[s], tmp[s % 2]);
    }
    F2 m = Bf16x2::gates(tmp[0] + tmp[1]);
    projected[wave][g][r] = m[0];
    projected[wave][g + 4][r] = m[1];
    __syncthreads();
    if (token < p.rows) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        p.updated[id * (K / 4) + s * (H / 4) + offset] = v[s];
    }
    int stat = t / 16;
    if (stat < 9 && first < p.rows) {
      float value = stat == 8
                        ? squares[r]
                        : (projected[0][stat][r] + projected[1][stat][r]) +
                              (projected[2][stat][r] + projected[3][stat][r]);
      p.partial[(first * 9 + stat) * Splits + split] = value;
    }
    return;
  }
  F4 post[Tiles], acc[Tiles][2] = {};
  float sq[Tiles] = {};
  int row[Tiles];
  bool valid[Tiles];
#pragma unroll
  for (int u = 0; u < Tiles; ++u) {
    int token = first + u * 16;
    valid[u] = token < p.rows;
    // All 64 lanes must participate even if the last tile is partial.
    row[u] = valid[u] ? token : 0;
    post[u] = p.post[row[u]];
  }
#pragma unroll 1
  for (int offset = 0; offset < Span; offset += 64) {
    // A and B use the same K sub-fragment (four adjacent BF16 elements).
    int h4 = (split * Span + offset) / 4 + wave * 4 + g;
    F4 x[Tiles];
#pragma unroll
    for (int u = 0; u < Tiles; ++u) {
      int i = row[u] * (H / 4) + h4;
      x[u] = widen(p.x[i]);
      if constexpr (Shared)
        x[u] = widen(round4(widen(p.shared[i]) + p.alpha * x[u]));
    }
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
      int k4 = stream * (H / 4) + h4;
      const auto w = Bf16x2::load(p, r, k4);
#pragma unroll
      for (int u = 0; u < Tiles; ++u) {
        int z = row[u] * (K / 4) + k4;
        B4 a = update<Clamp>(p.residual[z], x[u], post[u][stream]);
        if (valid[u])
          p.updated[z] = a;
        F4& sum = acc[u][stream % 2];
        sum = Bf16x2::dot(a, w, sum);
        F4 v = widen(a);
        F4 v2 = v * v;
        sq[u] += (v2[0] + v2[1]) + (v2[2] + v2[3]);
      }
    }
  }
  __shared__ float part[Tiles][4][9][16];
#pragma unroll
  for (int u = 0; u < Tiles; ++u) {
    sq[u] += __shfl_xor(sq[u], 16, 64);
    sq[u] += __shfl_xor(sq[u], 32, 64);
    F2 gates = Bf16x2::gates(acc[u][0] + acc[u][1]);
    part[u][wave][g][r] = gates[0];
    part[u][wave][g + 4][r] = gates[1];
    if (g == 0)
      part[u][wave][8][r] = sq[u];
  }
  __syncthreads();

  if (t < 9 * 16) {
    int stat = t / 16;
#pragma unroll
    for (int u = 0; u < Tiles; ++u) {
      if (valid[u]) {
        float a = part[u][0][stat][r] + part[u][1][stat][r];
        float b = part[u][2][stat][r] + part[u][3][stat][r];
        p.partial[(row[u] * 9 + stat) * Splits + split] = a + b;
      }
    }
  }
}
