#pragma once

#include "owc/objective.hpp"
#include "owc/parameter.hpp"
#include "owc/solution.hpp"

namespace owc {

class RacosOptimizer {
public:
  Solution optimize(Objective& objective, const Parameter& parameter);
};

}  // namespace owc
