#pragma once

#include <vector>

#include "owc/dimension.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

namespace owc {

// Pluggable classifier used by RACOS-family optimizers.
// fit() learns a positive-class sampling model; sample() draws a candidate x.
class IClassifier {
public:
  virtual ~IClassifier() = default;

  virtual void fit(const Dimension& dim,
                   const std::vector<Solution>& positive,
                   const std::vector<Solution>& negative,
                   int uncertain_bits,
                   Rng& rng) = 0;

  virtual std::vector<double> sample(Rng& rng) const = 0;

  virtual Dimension sample_space() const = 0;
};

}  // namespace owc
