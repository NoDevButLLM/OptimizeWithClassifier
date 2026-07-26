#include "owc/racos/racos_optimizer.hpp"

#include "owc/classifier/axis_aligned.hpp"
#include "owc/racos/candidate_sampler.hpp"
#include "owc/racos/racos_common.hpp"
#include "owc/rng.hpp"

#include <memory>

namespace owc {

Solution RacosOptimizer::optimize(Objective& objective, const Parameter& parameter) {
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

  const std::size_t neg_size = parameter.negative_size();
  if (neg_size == 0) {
    return common.best_solution();
  }
  const std::size_t iterations = parameter.budget() / neg_size;

  for (std::size_t it = 0; it < iterations; ++it) {
    std::vector<Solution> sampled = common.positive_data();
    sampled.insert(sampled.end(), common.negative_data().begin(), common.negative_data().end());

    std::size_t j = 0;
    int skip_streak = 0;
    while (j < neg_size) {
      bool ok = false;
      Solution sol = sampler.next(sampled, &ok);
      if (!ok) {
        if (sol.x().empty()) {
          return common.best_solution();
        }
        ++skip_streak;
        if (skip_streak >= parameter.max_distinct_retries()) {
          break;
        }
        continue;
      }
      skip_streak = 0;
      objective.eval(sol);
      common.data().push_back(sol);
      sampled.push_back(sol);
      ++j;
    }
    if (common.data().size() >= parameter.train_size()) {
      common.selection();
    }
    if (parameter.terminal_value().has_value() &&
        common.best_solution().value() <= *parameter.terminal_value()) {
      return common.best_solution();
    }
  }
  return common.best_solution();
}

}  // namespace owc
