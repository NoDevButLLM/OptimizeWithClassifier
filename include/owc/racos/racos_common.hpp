#pragma once

#include <cstddef>
#include <vector>

#include "owc/objective.hpp"
#include "owc/parameter.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

namespace owc {

class RacosCommon {
public:
  void clear();
  void set_objective(Objective* objective);
  void set_parameter(const Parameter* parameter);
  void set_rng(Rng* rng);

  void init_population();
  void selection();

  static bool is_distinct(const std::vector<Solution>& pool, const Solution& sol);

  // Sample uniform distinct solution. distinct=false if retries exhausted.
  Solution distinct_sample(const std::vector<Solution>& avoid,
                           bool* distinct,
                           std::size_t data_num_hint = 0);

  Solution distinct_sample_from_classifier(IClassifier& classifier,
                                           const std::vector<Solution>& avoid,
                                           bool* distinct,
                                           std::size_t data_num_hint = 0);

  const std::vector<Solution>& positive_data() const { return positive_data_; }
  std::vector<Solution>& positive_data() { return positive_data_; }
  const std::vector<Solution>& negative_data() const { return negative_data_; }
  std::vector<Solution>& negative_data() { return negative_data_; }
  const std::vector<Solution>& data() const { return data_; }
  std::vector<Solution>& data() { return data_; }
  const Solution& best_solution() const { return best_solution_; }
  void set_best_solution(const Solution& s) { best_solution_ = s; }

  Objective* objective() { return objective_; }
  const Parameter* parameter() const { return parameter_; }
  Rng* rng() { return rng_; }

protected:
  Objective* objective_ = nullptr;
  const Parameter* parameter_ = nullptr;
  Rng* rng_ = nullptr;

  std::vector<Solution> data_;
  std::vector<Solution> positive_data_;
  std::vector<Solution> negative_data_;
  Solution best_solution_;
};

}  // namespace owc
