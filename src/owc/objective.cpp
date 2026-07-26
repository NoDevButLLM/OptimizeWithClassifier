#include "owc/objective.hpp"

namespace owc {

Objective::Objective(Dimension dim, Func func) : dim_(std::move(dim)), func_(std::move(func)) {}

Solution Objective::construct_solution(const std::vector<double>& x) const {
  return Solution(x);
}

void Objective::eval(Solution& sol) const {
  sol.set_value(func_(sol.x()));
}

double Objective::eval(const std::vector<double>& x) const {
  return func_(x);
}

}  // namespace owc
