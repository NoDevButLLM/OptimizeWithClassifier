#include "owc/parameter.hpp"

namespace owc {

int choose_uncertain_bits(const Dimension& dim) {
  const std::size_t n = dim.size();
  const bool discrete_only = dim.is_fully_discrete();
  if (!discrete_only) {
    if (n <= 100) {
      return 1;
    }
    if (n <= 1000) {
      return 2;
    }
    return 3;
  }
  if (n <= 10) {
    return 1;
  }
  if (n <= 50) {
    return 2;
  }
  if (n <= 100) {
    return 3;
  }
  if (n <= 1000) {
    return 4;
  }
  return 5;
}

}  // namespace owc
