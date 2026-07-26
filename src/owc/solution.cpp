#include "owc/solution.hpp"

#include <cmath>

namespace owc {

Solution::Solution(std::vector<double> x) : x_(std::move(x)) {}

bool Solution::is_equal(const Solution& other) const {
  if (x_.size() != other.x_.size()) {
    return false;
  }
  for (std::size_t i = 0; i < x_.size(); ++i) {
    if (x_[i] != other.x_[i]) {
      return false;
    }
  }
  return true;
}

Solution Solution::copy() const {
  Solution s(x_);
  s.value_ = value_;
  s.evaluated_ = evaluated_;
  return s;
}

}  // namespace owc
