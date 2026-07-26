#include "owc/opt.hpp"

#include "owc/racos/racos_optimizer.hpp"
#include "owc/racos/sracos_optimizer.hpp"

#include <stdexcept>

namespace owc {

Solution Opt::minimize(Objective& objective, const Parameter& parameter) {
  switch (parameter.algorithm()) {
    case AlgorithmKind::Racos:
      return RacosOptimizer{}.optimize(objective, parameter);
    case AlgorithmKind::SRacos:
      return SRacosOptimizer{}.optimize(objective, parameter);
  }
  throw std::invalid_argument("Opt::minimize: unknown algorithm");
}

}  // namespace owc
