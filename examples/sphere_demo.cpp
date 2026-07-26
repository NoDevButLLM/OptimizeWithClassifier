#include <cmath>
#include <iostream>
#include <vector>

#include "owc/objective.hpp"
#include "owc/opt.hpp"
#include "owc/parameter.hpp"

using namespace owc;

int main() {
  Dimension dim(10);
  for (std::size_t i = 0; i < dim.size(); ++i) {
    dim.set(i, -1.0, 1.0, VarType::Continuous);
  }

  Objective sphere(dim, [](const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
      s += v * v;
    }
    return s;
  });

  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(1000);
  param.set_train_size(20);
  param.set_positive_size(1);
  param.set_probability(0.99);
  param.set_uncertain_bits(1);
  param.set_seed(42);
  param.set_replace_strategy(ReplaceStrategyKind::WorstReplace);

  const Solution best = Opt::minimize(sphere, param);
  std::cout << "SRACOS Sphere best value: " << best.value() << "\n";
  std::cout << "x = [";
  for (std::size_t i = 0; i < best.x().size(); ++i) {
    if (i) {
      std::cout << ", ";
    }
    std::cout << best.x()[i];
  }
  std::cout << "]\n";
  return 0;
}
