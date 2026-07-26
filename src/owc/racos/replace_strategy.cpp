#include "owc/racos/replace_strategy.hpp"

#include <cmath>
#include <stdexcept>

namespace owc {
namespace {

std::size_t binary_search_insert(const std::vector<Solution>& iset, const Solution& x) {
  if (iset.empty()) {
    return 0;
  }
  const double xv = x.value();
  if (xv <= iset.front().value()) {
    return 0;
  }
  if (xv >= iset.back().value()) {
    return iset.size();
  }
  std::size_t begin = 0;
  std::size_t end = iset.size() - 1;
  while (end > begin + 1) {
    const std::size_t mid = begin + (end - begin) / 2;
    if (xv <= iset[mid].value()) {
      end = mid;
    } else {
      begin = mid;
    }
  }
  return end;
}

Solution strategy_wr(std::vector<Solution>& iset, const Solution& x, PopulationRole role) {
  if (role == PopulationRole::Positive) {
    const std::size_t index = binary_search_insert(iset, x);
    iset.insert(iset.begin() + static_cast<std::ptrdiff_t>(index), x);
    Solution worst = iset.back().copy();
    iset.pop_back();
    return worst;
  }
  // Negative: replace worst if x is better.
  std::size_t worst_index = 0;
  double worst_value = iset[0].value();
  for (std::size_t i = 1; i < iset.size(); ++i) {
    if (iset[i].value() > worst_value) {
      worst_value = iset[i].value();
      worst_index = i;
    }
  }
  if (iset[worst_index].value() > x.value()) {
    Solution worst = iset[worst_index].copy();
    iset[worst_index] = x;
    return worst;
  }
  return x;
}

Solution strategy_rr(std::vector<Solution>& iset, const Solution& x, Rng& rng) {
  const int idx = rng.uniform_int(0, static_cast<int>(iset.size()) - 1);
  Solution replaced = iset[static_cast<std::size_t>(idx)].copy();
  iset[static_cast<std::size_t>(idx)] = x;
  return replaced;
}

double euclidean(const std::vector<double>& a, const std::vector<double>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    sum += d * d;
  }
  return std::sqrt(sum);
}

Solution strategy_lm(std::vector<Solution>& iset, const Solution& x) {
  std::size_t best_index = 0;
  for (std::size_t i = 1; i < iset.size(); ++i) {
    if (iset[i].value() < iset[best_index].value()) {
      best_index = i;
    }
  }
  const Solution& best = iset[best_index];
  double farthest = -1.0;
  std::size_t farthest_index = 0;
  for (std::size_t i = 0; i < iset.size(); ++i) {
    const double dis = euclidean(iset[i].x(), best.x());
    if (dis > farthest) {
      farthest = dis;
      farthest_index = i;
    }
  }
  Solution replaced = iset[farthest_index].copy();
  iset[farthest_index] = x;
  return replaced;
}

}  // namespace

Solution replace_in_set(std::vector<Solution>& iset,
                        const Solution& x,
                        PopulationRole role,
                        ReplaceStrategyKind strategy,
                        Rng& rng) {
  if (iset.empty()) {
    throw std::invalid_argument("replace_in_set: empty set");
  }
  switch (strategy) {
    case ReplaceStrategyKind::WorstReplace:
      return strategy_wr(iset, x, role);
    case ReplaceStrategyKind::RandomReplace:
      return strategy_rr(iset, x, rng);
    case ReplaceStrategyKind::LargestMargin:
      return strategy_lm(iset, x);
  }
  throw std::invalid_argument("replace_in_set: unknown strategy");
}

}  // namespace owc
