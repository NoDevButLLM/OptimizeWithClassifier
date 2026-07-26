#include <iostream>
#include <vector>

#include "owc/objective.hpp"
#include "owc/opt.hpp"
#include "owc/parameter.hpp"

using namespace owc;

int main() {
  // Mixed space: continuous + ordered integers + unordered discrete.
  Dimension dim(4);
  dim.set(0, -2.0, 2.0, VarType::Continuous);
  dim.set(1, -2.0, 2.0, VarType::Continuous);
  dim.set(2, -5.0, 5.0, VarType::Ordered);
  dim.set(3, 0.0, 3.0, VarType::Discrete);

  Objective obj(dim, [](const std::vector<double>& x) {
    const double cont = x[0] * x[0] + x[1] * x[1];
    const double ord = x[2] * x[2];
    const double disc = (x[3] == 1.0) ? 0.0 : 1.0;
    return cont + ord + disc;
  });

  Parameter param;
  param.set_algorithm(AlgorithmKind::Racos);
  param.set_budget(400);
  param.set_train_size(20);
  param.set_positive_size(1);
  param.set_seed(7);
  param.set_uncertain_bits(1);

  const Solution best = Opt::minimize(obj, param);
  std::cout << "RACOS mixed best value: " << best.value() << "\n";
  std::cout << "x = [" << best.x()[0] << ", " << best.x()[1] << ", " << best.x()[2] << ", "
            << best.x()[3] << "]\n";
  return 0;
}
