#pragma once

#include <vector>

#include "owc/parameter.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

namespace owc {

enum class PopulationRole { Positive, Negative };

// Replace an element in `iset` with `x` according to strategy.
// Returns the displaced / rejected solution.
Solution replace_in_set(std::vector<Solution>& iset,
                        const Solution& x,
                        PopulationRole role,
                        ReplaceStrategyKind strategy,
                        Rng& rng);

}  // namespace owc
