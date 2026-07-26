#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace bench {

inline constexpr double kBoxLo = -5.0;
inline constexpr double kBoxHi = 5.0;

// --- Convex (10 distinct families) ---

inline double linear(const std::vector<double>& x) {
  double value = 0.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    value += (static_cast<int>(i % 7) - 3) * x[i];
  }
  return value;
}

inline double sphere(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += v * v;
  }
  return value;
}

inline double l1(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += std::abs(v);
  }
  return value;
}

inline double linf(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value = std::max(value, std::abs(v));
  }
  return value;
}

inline double logsumexp(const std::vector<double>& x) {
  if (x.empty()) {
    return 0.0;
  }
  double m = x[0];
  for (double v : x) {
    m = std::max(m, v);
  }
  double s = 0.0;
  for (double v : x) {
    s += std::exp(v - m);
  }
  return m + std::log(s);
}

inline double exp_sum(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += std::exp(v);
  }
  return value;
}

inline double quartic(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    const double t = v * v;
    value += t * t;
  }
  return value;
}

inline double huber(const std::vector<double>& x) {
  constexpr double delta = 1.0;
  double value = 0.0;
  for (double v : x) {
    const double a = std::abs(v);
    if (a <= delta) {
      value += 0.5 * v * v;
    } else {
      value += delta * (a - 0.5 * delta);
    }
  }
  return value;
}

inline double relu_sum(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += std::max(0.0, v);
  }
  return value;
}

inline double smooth_abs_sum(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += std::sqrt(v * v + 0.25);
  }
  return value;
}

// --- Non-convex (10 distinct families) ---

inline double ackley(const std::vector<double>& x) {
  const std::size_t n = x.size();
  if (n == 0) {
    return 0.0;
  }
  constexpr double bias = 0.2;
  double sum_sq = 0.0;
  double sum_cos = 0.0;
  for (double v : x) {
    const double d = v - bias;
    sum_sq += d * d;
    sum_cos += std::cos(2.0 * M_PI * d);
  }
  return -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / static_cast<double>(n))) -
         std::exp(sum_cos / static_cast<double>(n)) + 20.0 + M_E;
}

inline double rastrigin(const std::vector<double>& x) {
  constexpr double A = 10.0;
  double value = A * static_cast<double>(x.size());
  for (double v : x) {
    value += v * v - A * std::cos(2.0 * M_PI * v);
  }
  return value;
}

inline double rosenbrock(const std::vector<double>& x) {
  if (x.size() < 2) {
    return 0.0;
  }
  double value = 0.0;
  for (std::size_t i = 0; i + 1 < x.size(); ++i) {
    const double t = x[i + 1] - x[i] * x[i];
    value += 100.0 * t * t + (1.0 - x[i]) * (1.0 - x[i]);
  }
  return value;
}

inline double griewank(const std::vector<double>& x) {
  double sum = 0.0;
  double prod = 1.0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    sum += x[i] * x[i] / 4000.0;
    prod *= std::cos(x[i] / std::sqrt(static_cast<double>(i + 1)));
  }
  return sum - prod + 1.0;
}

inline double schwefel(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value -= v * std::sin(std::sqrt(std::abs(v)));
  }
  return value;
}

inline double levy(const std::vector<double>& x) {
  if (x.empty()) {
    return 0.0;
  }
  auto w = [&](std::size_t i) { return 1.0 + (x[i] - 1.0) / 4.0; };
  double value = std::sin(M_PI * w(0));
  value *= value;
  for (std::size_t i = 0; i + 1 < x.size(); ++i) {
    const double wi = w(i);
    const double t = wi - 1.0;
    value += t * t * (1.0 + 10.0 * std::sin(M_PI * wi + 1.0) * std::sin(M_PI * wi + 1.0));
  }
  const double wn = w(x.size() - 1);
  const double tn = wn - 1.0;
  value += tn * tn * (1.0 + std::sin(2.0 * M_PI * wn) * std::sin(2.0 * M_PI * wn));
  return value;
}

inline double styblinski_tang(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += 0.5 * (v * v * v * v - 16.0 * v * v + 5.0 * v);
  }
  return value;
}

inline double alpine(const std::vector<double>& x) {
  double value = 0.0;
  for (double v : x) {
    value += std::abs(v * std::sin(v) + 0.1 * v);
  }
  return value;
}

inline double weierstrass(const std::vector<double>& x) {
  constexpr double a = 0.5;
  constexpr double b = 3.0;
  constexpr int k_max = 12;
  double value = 0.0;
  for (double v : x) {
    for (int k = 0; k <= k_max; ++k) {
      value += std::pow(a, k) * std::cos(2.0 * M_PI * std::pow(b, k) * (v + 0.5));
    }
  }
  return value;
}

inline double dixon_price(const std::vector<double>& x) {
  if (x.empty()) {
    return 0.0;
  }
  double value = (x[0] - 1.0) * (x[0] - 1.0);
  for (std::size_t i = 1; i < x.size(); ++i) {
    const double t = 2.0 * x[i] * x[i] - x[i - 1];
    value += static_cast<double>(i) * t * t;
  }
  return value;
}

using EvalFn = double (*)(const std::vector<double>&);

struct ProblemEntry {
  const char* id;
  const char* category;
  bool convex;
  EvalFn eval;
};

inline const ProblemEntry kAllProblems[] = {
    {"linear", "affine", true, linear},
    {"sphere", "quadratic L2", true, sphere},
    {"l1", "L1 norm", true, l1},
    {"linf", "L-infinity", true, linf},
    {"logsumexp", "log-sum-exp", true, logsumexp},
    {"exp_sum", "sum of exponentials", true, exp_sum},
    {"quartic", "quartic", true, quartic},
    {"huber", "Huber loss", true, huber},
    {"relu_sum", "ReLU hinge", true, relu_sum},
    {"smooth_abs", "smooth absolute", true, smooth_abs_sum},
    {"ackley", "Ackley", false, ackley},
    {"rastrigin", "Rastrigin", false, rastrigin},
    {"rosenbrock", "Rosenbrock", false, rosenbrock},
    {"griewank", "Griewank", false, griewank},
    {"schwefel", "Schwefel", false, schwefel},
    {"levy", "Levy", false, levy},
    {"styblinski_tang", "Styblinski-Tang", false, styblinski_tang},
    {"alpine", "Alpine", false, alpine},
    {"weierstrass", "Weierstrass", false, weierstrass},
    {"dixon_price", "Dixon-Price", false, dixon_price},
};

inline const ProblemEntry* find_problem(const std::string& id) {
  for (const ProblemEntry& p : kAllProblems) {
    if (id == p.id) {
      return &p;
    }
  }
  return nullptr;
}

// Legacy names used by compare_unconstrained.py
inline double quadratic(const std::vector<double>& x) {
  constexpr double bias = 0.2;
  double value = 0.0;
  for (double v : x) {
    const double d = v - bias;
    value += d * d;
  }
  return value;
}

}  // namespace bench
