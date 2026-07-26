#pragma once

#include "owc/objective.hpp"
#include "owc/parameter.hpp"
#include "owc/solution.hpp"

namespace owc {

class Opt {
public:
  static Solution minimize(Objective& objective, const Parameter& parameter);
};

}  // namespace owc
