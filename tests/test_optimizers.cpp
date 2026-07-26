#include <gtest/gtest.h>

#include <cmath>

#include "owc/objective.hpp"
#include "owc/opt.hpp"
#include "owc/parameter.hpp"

using namespace owc;

static Dimension sphere_dim(std::size_t n) {
  Dimension dim(n);
  for (std::size_t i = 0; i < n; ++i) {
    dim.set(i, -1.0, 1.0, VarType::Continuous);
  }
  return dim;
}

TEST(OptimizerTest, SRacosImprovesOnSphere) {
  Objective obj(sphere_dim(5), [](const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
      s += v * v;
    }
    return s;
  });

  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(200);
  param.set_train_size(20);
  param.set_positive_size(1);
  param.set_probability(0.95);
  param.set_uncertain_bits(1);
  param.set_seed(42);
  param.set_replace_strategy(ReplaceStrategyKind::WorstReplace);

  // Capture init-quality via a short run with budget==train_size.
  Parameter init_only = param;
  init_only.set_budget(20);
  const double init_best = Opt::minimize(obj, init_only).value();
  const double final_best = Opt::minimize(obj, param).value();
  EXPECT_LE(final_best, init_best);
  EXPECT_LT(final_best, 1.0);
}

TEST(OptimizerTest, RacosImprovesOnSphere) {
  Objective obj(sphere_dim(5), [](const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
      s += v * v;
    }
    return s;
  });

  Parameter param;
  param.set_algorithm(AlgorithmKind::Racos);
  param.set_budget(200);
  param.set_train_size(20);
  param.set_positive_size(1);
  param.set_probability(0.95);
  param.set_uncertain_bits(1);
  param.set_seed(7);

  Parameter init_only = param;
  init_only.set_budget(20);
  const double init_best = Opt::minimize(obj, init_only).value();
  const double final_best = Opt::minimize(obj, param).value();
  EXPECT_LE(final_best, init_best);
}

TEST(OptimizerTest, OrderedIntegerBox) {
  Dimension dim(3);
  for (std::size_t i = 0; i < 3; ++i) {
    dim.set(i, -5.0, 5.0, VarType::Ordered);
  }
  Objective obj(dim, [](const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
      s += v * v;
    }
    return s;
  });

  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(150);
  param.set_train_size(15);
  param.set_positive_size(1);
  param.set_seed(99);
  param.set_uncertain_bits(1);

  const Solution best = Opt::minimize(obj, param);
  EXPECT_LE(best.value(), 10.0);
  for (double v : best.x()) {
    EXPECT_EQ(v, std::floor(v));
  }
}

TEST(OptimizerTest, ReplaceStrategiesRun) {
  Objective obj(sphere_dim(3), [](const std::vector<double>& x) {
    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
  });

  for (auto strat : {ReplaceStrategyKind::WorstReplace, ReplaceStrategyKind::RandomReplace,
                     ReplaceStrategyKind::LargestMargin}) {
    Parameter param;
    param.set_algorithm(AlgorithmKind::SRacos);
    param.set_budget(80);
    param.set_train_size(10);
    param.set_positive_size(1);
    param.set_seed(3);
    param.set_replace_strategy(strat);
    EXPECT_NO_THROW({
      auto best = Opt::minimize(obj, param);
      EXPECT_TRUE(best.evaluated());
    });
  }
}
