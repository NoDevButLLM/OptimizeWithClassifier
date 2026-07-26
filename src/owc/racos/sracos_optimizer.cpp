#include "owc/racos/sracos_optimizer.hpp"

#include "owc/classifier/axis_aligned.hpp"
#include "owc/racos/candidate_sampler.hpp"
#include "owc/racos/racos_common.hpp"
#include "owc/racos/replace_strategy.hpp"
#include "owc/rng.hpp"

#include <memory>

namespace owc {

Solution SRacosOptimizer::optimize(Objective& objective, const Parameter& parameter) {
  RacosCommon common;
  Rng rng(parameter.seed());
  common.set_objective(&objective);
  common.set_parameter(&parameter);
  common.set_rng(&rng);
  common.init_population();

  auto classifier = parameter.classifier();
  if (!classifier) {
    classifier = std::make_shared<AxisAlignedClassifier>();
  }
  CandidateSampler sampler(common, classifier);

  if (parameter.budget() <= parameter.train_size()) {
    return common.best_solution();
  }
  const std::size_t iteration_num = parameter.budget() - parameter.train_size();
  int not_distinct_times = 0;
  const int max_not_distinct = parameter.max_distinct_retries();

  for (std::size_t i = 0; i < iteration_num; ++i) {
    std::vector<Solution> sampled = common.positive_data();
    sampled.insert(sampled.end(), common.negative_data().begin(), common.negative_data().end());

    bool ok = false;
    Solution sol = sampler.next(sampled, &ok);
    if (sol.x().empty()) {
      return common.best_solution();
    }
    if (!ok) {
      ++not_distinct_times;
      if (not_distinct_times >= max_not_distinct) {
        return common.best_solution();
      }
      --i;
      continue;
    }
    not_distinct_times = 0;

    objective.eval(sol);
    Solution bad = replace_in_set(common.positive_data(), sol, PopulationRole::Positive,
                                  ReplaceStrategyKind::WorstReplace, rng);
    replace_in_set(common.negative_data(), bad, PopulationRole::Negative,
                   parameter.replace_strategy(), rng);
    common.set_best_solution(common.positive_data().front());

    if (parameter.terminal_value().has_value() &&
        common.best_solution().value() <= *parameter.terminal_value()) {
      return common.best_solution();
    }
  }
  return common.best_solution();
}

}  // namespace owc
