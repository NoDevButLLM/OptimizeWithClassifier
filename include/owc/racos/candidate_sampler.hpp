#pragma once

#include <memory>
#include <vector>

#include "owc/classifier/classifier.hpp"
#include "owc/racos/racos_common.hpp"
#include "owc/solution.hpp"

namespace owc {

class CandidateSampler {
public:
  CandidateSampler(RacosCommon& common, std::shared_ptr<IClassifier> classifier);

  // Returns a distinct candidate relative to `avoid`. Sets *ok=false on failure.
  Solution next(const std::vector<Solution>& avoid, bool* ok);

private:
  int uncertain_bits() const;

  RacosCommon& common_;
  std::shared_ptr<IClassifier> classifier_;
};

}  // namespace owc
