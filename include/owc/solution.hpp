#pragma once

#include <cstddef>
#include <vector>

namespace owc {

class Solution {
public:
  Solution() = default;
  explicit Solution(std::vector<double> x);

  const std::vector<double>& x() const { return x_; }
  std::vector<double>& x() { return x_; }
  double x_at(std::size_t i) const { return x_.at(i); }

  double value() const { return value_; }
  void set_value(double v) {
    value_ = v;
    evaluated_ = true;
  }

  bool evaluated() const { return evaluated_; }
  void set_evaluated(bool e) { evaluated_ = e; }

  bool is_equal(const Solution& other) const;
  Solution copy() const;

private:
  std::vector<double> x_;
  double value_ = 0.0;
  bool evaluated_ = false;
};

}  // namespace owc
