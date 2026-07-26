#include "owc/racos/candidate_sampler.hpp"

#include "owc/parameter.hpp"

#include <stdexcept>

namespace owc {

CandidateSampler::CandidateSampler(RacosCommon& common, std::shared_ptr<IClassifier> classifier)
    : common_(common), classifier_(std::move(classifier)) {
  if (!classifier_) {
    throw std::invalid_argument("CandidateSampler: null classifier");
  }
}

int CandidateSampler::uncertain_bits() const {
  const Parameter* p = common_.parameter();
  if (p->uncertain_bits().has_value()) {
    return *p->uncertain_bits();
  }
  return choose_uncertain_bits(common_.objective()->dim());
}

Solution CandidateSampler::next(const std::vector<Solution>& avoid, bool* ok) {
  Rng* rng = common_.rng();
  const Parameter* p = common_.parameter();
  const std::size_t train = p->train_size();
  bool distinct = true;

  if (rng->uniform_real(0.0, 1.0) < p->probability()) {
    classifier_->fit(common_.objective()->dim(), common_.positive_data(), common_.negative_data(),
                     uncertain_bits(), *rng);
    Solution sol = common_.distinct_sample_from_classifier(*classifier_, avoid, &distinct, train);
    *ok = distinct && !sol.x().empty();
    return sol;
  }

  Solution sol = common_.distinct_sample(avoid, &distinct, train);
  *ok = distinct && !sol.x().empty();
  return sol;
}

}  // namespace owc
