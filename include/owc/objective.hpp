#pragma once

#include <functional>
#include <vector>

#include "owc/dimension.hpp"
#include "owc/solution.hpp"

namespace owc {

class Objective {
public:
  using Func = std::function<double(const std::vector<double>&)>;

  Objective(Dimension dim, Func func);

  const Dimension& dim() const { return dim_; }
  Dimension& dim() { return dim_; }

  Solution construct_solution(const std::vector<double>& x) const;
  void eval(Solution& sol) const;
  double eval(const std::vector<double>& x) const;

private:
  Dimension dim_;
  Func func_;
};

}  // namespace owc
