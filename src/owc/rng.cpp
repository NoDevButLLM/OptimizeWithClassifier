#include "owc/rng.hpp"

#include <stdexcept>

namespace owc {

Rng::Rng(std::uint64_t seed) : seed_(seed), engine_(static_cast<std::mt19937::result_type>(seed)) {}

int Rng::uniform_int(int lo, int hi) {
  if (lo > hi) {
    throw std::invalid_argument("Rng::uniform_int: lo > hi");
  }
  std::uniform_int_distribution<int> dist(lo, hi);
  return dist(engine_);
}

double Rng::uniform_real(double lo, double hi) {
  if (lo > hi) {
    throw std::invalid_argument("Rng::uniform_real: lo > hi");
  }
  if (lo == hi) {
    return lo;
  }
  std::uniform_real_distribution<double> dist(lo, hi);
  return dist(engine_);
}

}  // namespace owc
