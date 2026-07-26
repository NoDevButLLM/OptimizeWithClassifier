#include "owc/racos/racos_common.hpp"

#include <algorithm>
#include <stdexcept>

namespace owc {

void RacosCommon::clear() {
  data_.clear();
  positive_data_.clear();
  negative_data_.clear();
  best_solution_ = Solution{};
}

void RacosCommon::set_objective(Objective* objective) { objective_ = objective; }

void RacosCommon::set_parameter(const Parameter* parameter) { parameter_ = parameter; }

void RacosCommon::set_rng(Rng* rng) { rng_ = rng; }

bool RacosCommon::is_distinct(const std::vector<Solution>& pool, const Solution& sol) {
  for (const auto& s : pool) {
    if (sol.is_equal(s)) {
      return false;
    }
  }
  return true;
}

void RacosCommon::selection() {
  if (parameter_ == nullptr) {
    throw std::logic_error("RacosCommon::selection: parameter not set");
  }
  std::sort(data_.begin(), data_.end(),
            [](const Solution& a, const Solution& b) { return a.value() < b.value(); });
  const std::size_t train = parameter_->train_size();
  const std::size_t pos = parameter_->positive_size();
  if (data_.size() < train) {
    throw std::logic_error("RacosCommon::selection: not enough data");
  }
  data_.resize(train);
  positive_data_.assign(data_.begin(), data_.begin() + static_cast<std::ptrdiff_t>(pos));
  negative_data_.assign(data_.begin() + static_cast<std::ptrdiff_t>(pos), data_.end());
  best_solution_ = positive_data_.front().copy();
}

void RacosCommon::init_population() {
  if (objective_ == nullptr || parameter_ == nullptr || rng_ == nullptr) {
    throw std::logic_error("RacosCommon::init_population: missing deps");
  }
  clear();
  const std::size_t train = parameter_->train_size();
  std::size_t i = 0;
  while (i < train) {
    bool distinct = true;
    Solution x = distinct_sample(data_, &distinct, train);
    if (!distinct && x.x().empty()) {
      break;
    }
    if (distinct) {
      objective_->eval(x);
      data_.push_back(std::move(x));
      ++i;
    }
  }
  selection();
}

Solution RacosCommon::distinct_sample(const std::vector<Solution>& avoid,
                                      bool* distinct,
                                      std::size_t data_num_hint) {
  if (objective_ == nullptr || parameter_ == nullptr || rng_ == nullptr) {
    throw std::logic_error("RacosCommon::distinct_sample: missing deps");
  }
  Solution x = objective_->construct_solution(objective_->dim().sample_uniform(*rng_));
  int times = 1;
  *distinct = true;
  while (!is_distinct(avoid, x)) {
    x = objective_->construct_solution(objective_->dim().sample_uniform(*rng_));
    ++times;
    if (times % 10 == 0) {
      if (objective_->dim().is_fully_discrete()) {
        const std::size_t card = objective_->dim().discrete_cardinality();
        if (card != 0 && card <= data_num_hint) {
          *distinct = false;
          return Solution{};
        }
      }
    }
    if (times > parameter_->max_distinct_retries()) {
      *distinct = false;
      break;
    }
  }
  return x;
}

Solution RacosCommon::distinct_sample_from_classifier(IClassifier& classifier,
                                                      const std::vector<Solution>& avoid,
                                                      bool* distinct,
                                                      std::size_t data_num_hint) {
  if (objective_ == nullptr || parameter_ == nullptr || rng_ == nullptr) {
    throw std::logic_error("RacosCommon::distinct_sample_from_classifier: missing deps");
  }
  Solution sol = objective_->construct_solution(classifier.sample(*rng_));
  int times = 1;
  *distinct = true;
  while (!is_distinct(avoid, sol)) {
    sol = objective_->construct_solution(classifier.sample(*rng_));
    ++times;
    if (times % 10 == 0) {
      Dimension space = classifier.sample_space();
      if (space.is_fully_discrete()) {
        const std::size_t card = space.discrete_cardinality();
        if (card != 0 && card <= data_num_hint) {
          *distinct = false;
          return Solution{};
        }
      }
    }
    if (times > parameter_->max_distinct_retries()) {
      *distinct = false;
      break;
    }
  }
  return sol;
}

}  // namespace owc
