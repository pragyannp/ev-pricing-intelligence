// Two charging stations in one street, each with its own pricing agent (Q-learning). Do they learn to compete?
// After Calvano, Calzolari, Denicolo and Pastorello (2020). Every agent knows the last prices of both, and nothing about the other one.
//
// street <react> <between> <cost> <cap> <outside> <patience> <alpha> <beta> <prices> <low> <high> <most periods in millions> <seed>
// writes one line: periods, price A, price B, gain A, gain B, both averaged over the cycle in which the agents end up.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Dice {  // xorshift64*, small and quick
  unsigned long long s;
  double next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (s * 2685821657736338717ULL >> 11) * (1.0 / 9007199254740992.0);
  }
};

int main(int argc, char** argv) {
  if (argc < 14) return std::fprintf(stderr, "13 numbers, please\n"), 2;
  const double react = atof(argv[1]), between = atof(argv[2]), cost = atof(argv[3]), cap = atof(argv[4]), outside = atof(argv[5]);
  const double patience = atof(argv[6]), alpha = atof(argv[7]), beta = atof(argv[8]), low = atof(argv[10]), high = atof(argv[11]);
  const int m = atoi(argv[9]);
  const long long most = (long long)(atof(argv[12]) * 1e6), calm = 100000;
  Dice dice{(unsigned long long)atoll(argv[13]) * 0x9E3779B97F4A7C15ULL + 88172645463325252ULL};

  std::vector<double> price(m);
  for (int i = 0; i < m; ++i) price[i] = std::min(low + (high - low) * i / (m - 1), cap);

  // Nested logit: first "charge here or not", then "left or right". gain[i][j] is what I earn with price i against price j.
  std::vector<double> gain(m * m);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) {
      const double a = std::exp((outside - react * price[i]) / between), b = std::exp((outside - react * price[j]) / between);
      const double nest = std::pow(a + b, between);
      gain[i * m + j] = (price[i] - cost) * (a / (a + b)) * (nest / (1 + nest));
    }

  const int states = m * m;
  std::vector<double> q[2] = {std::vector<double>(states * m), std::vector<double>(states * m)};
  std::vector<int> best[2] = {std::vector<int>(states), std::vector<int>(states)};
  for (int k = 0; k < 2; ++k)
    for (int s = 0; s < states; ++s) {
      for (int i = 0; i < m; ++i) {
        double sum = 0;
        for (int j = 0; j < m; ++j) sum += gain[i * m + j];
        q[k][s * m + i] = sum / m / (1 - patience);
      }
      best[k][s] = int(std::max_element(&q[k][s * m], &q[k][s * m] + m) - &q[k][s * m]);
    }

  int s = int(dice.next() * states);
  long long same = 0, t = 0;
  double curious = 1.0;
  const double fade = std::exp(-beta);
  for (; t < most && same < calm; ++t) {
    int act[2];
    for (int k = 0; k < 2; ++k) act[k] = dice.next() < curious ? int(dice.next() * m) : best[k][s];
    curious *= fade;
    const int to = act[0] * m + act[1];
    bool still = true;
    for (int k = 0; k < 2; ++k) {
      double* row = &q[k][s * m];
      const double now = gain[act[k] * m + act[1 - k]];
      row[act[k]] = (1 - alpha) * row[act[k]] + alpha * (now + patience * q[k][to * m + best[k][to]]);
      const int b = int(std::max_element(row, row + m) - row);
      if (b != best[k][s]) best[k][s] = b, still = false;
    }
    same = still ? same + 1 : 0;
    s = to;
  }

  // where do they end up? follow the two strategies long enough to be in the cycle, then take the mean
  double p[2] = {0, 0}, g[2] = {0, 0};
  const int warm = 1000, count = 5040;
  for (int i = 0; i < warm + count; ++i) {
    const int a = best[0][s], b = best[1][s];
    if (i >= warm) p[0] += price[a], p[1] += price[b], g[0] += gain[a * m + b], g[1] += gain[b * m + a];
    s = a * m + b;
  }
  std::printf("%lld %.6f %.6f %.8f %.8f\n", same >= calm ? t : -t, p[0] / count, p[1] / count, g[0] / count, g[1] / count);

  if (argc > 14) {  // one more word: show both strategies, the answer to every pair of last prices (one's own, the other's)
    for (int i = 0; i < m; ++i) std::printf("%.6f ", price[i]);
    std::printf("\n%d %d\n", s / m, s % m);
    for (int k = 0; k < states; ++k) std::printf("%d ", best[0][k]);
    std::printf("\n");
    for (int k = 0; k < states; ++k) std::printf("%d ", best[1][(k % m) * m + k / m]);
    std::printf("\n");
  }
}
