#pragma once

#include <cstdint>
#include <random>

namespace owc {

class Rng {
public:
  explicit Rng(std::uint64_t seed = 0);

  int uniform_int(int lo, int hi);
  double uniform_real(double lo, double hi);
  std::uint64_t seed() const { return seed_; }

private:
  std::uint64_t seed_;
  std::mt19937 engine_;
};

}  // namespace owc
