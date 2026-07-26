#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "owc/classifier/axis_aligned.hpp"
#include "owc/classifier/classifier.hpp"
#include "owc/dimension.hpp"
#include "owc/objective.hpp"
#include "owc/opt.hpp"
#include "owc/parameter.hpp"
#include "owc/racos/candidate_sampler.hpp"
#include "owc/racos/racos_common.hpp"
#include "owc/racos/replace_strategy.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

using namespace owc;

namespace {

class FixedClassifier : public IClassifier {
public:
  FixedClassifier(Dimension dim, std::vector<double> x) : dim_(std::move(dim)), x_(std::move(x)) {}

  void fit(const Dimension&, const std::vector<Solution>&, const std::vector<Solution>&, int,
           Rng&) override {}

  std::vector<double> sample(Rng&) const override { return x_; }

  Dimension sample_space() const override { return dim_; }

private:
  Dimension dim_;
  std::vector<double> x_;
};

class EmptySampleClassifier : public IClassifier {
public:
  explicit EmptySampleClassifier(Dimension dim) : dim_(std::move(dim)) {}

  void fit(const Dimension&, const std::vector<Solution>&, const std::vector<Solution>&, int,
           Rng&) override {}

  std::vector<double> sample(Rng&) const override { return {}; }

  Dimension sample_space() const override { return dim_; }

private:
  Dimension dim_;
};

Dimension make_discrete_dim(std::size_t n, int lo, int hi) {
  Dimension dim(n);
  for (std::size_t i = 0; i < n; ++i) {
    dim.set(i, static_cast<double>(lo), static_cast<double>(hi), VarType::Discrete);
  }
  return dim;
}

}  // namespace

TEST(ParameterTest, ChooseUncertainBitsAllBranches) {
  {
    Dimension dim(101);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Continuous);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 2);
  }
  {
    Dimension dim(1001);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Continuous);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 3);
  }
  {
    Dimension dim(5);
    dim.set(0, 0.0, 1.0, VarType::Discrete);
    EXPECT_EQ(choose_uncertain_bits(dim), 1);
  }
  {
    Dimension dim(20);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Discrete);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 2);
  }
  {
    Dimension dim(60);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Discrete);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 3);
  }
  {
    Dimension dim(200);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Discrete);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 4);
  }
  {
    Dimension dim(1001);
    for (std::size_t i = 0; i < dim.size(); ++i) {
      dim.set(i, 0.0, 1.0, VarType::Discrete);
    }
    EXPECT_EQ(choose_uncertain_bits(dim), 5);
  }
}

TEST(RngTest, InvalidBoundsAndDegenerateInterval) {
  Rng rng(1);
  EXPECT_THROW(rng.uniform_int(5, 4), std::invalid_argument);
  EXPECT_THROW(rng.uniform_real(2.0, 1.0), std::invalid_argument);
  EXPECT_DOUBLE_EQ(rng.uniform_real(3.0, 3.0), 3.0);
}

TEST(DimensionTest, ResizeSetAllAndErrors) {
  Dimension dim(2);
  dim.resize(4);
  EXPECT_EQ(dim.size(), 4u);
  dim.set_all({{0.0, 1.0, VarType::Continuous}, {1.0, 2.0, VarType::Ordered}});
  EXPECT_EQ(dim.size(), 2u);
  EXPECT_THROW(dim.set(5, 0.0, 1.0, VarType::Continuous), std::out_of_range);
  EXPECT_THROW(dim.set(0, 2.0, 1.0, VarType::Continuous), std::invalid_argument);
  EXPECT_FALSE(Dimension{}.is_fully_discrete());
  Dimension bad;
  bad.set_all({{5.0, 2.0, VarType::Discrete}});
  EXPECT_EQ(bad.discrete_cardinality(), 0u);
  Dimension overflow(65);
  for (std::size_t i = 0; i < overflow.size(); ++i) {
    overflow.set(i, 0.0, 1.0, VarType::Discrete);
  }
  EXPECT_EQ(overflow.discrete_cardinality(), 0u);
}

TEST(ObjectiveTest, EvalVectorOverload) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] + 1.0; });
  EXPECT_DOUBLE_EQ(obj.eval({0.5}), 1.5);
}

TEST(SolutionTest, DifferentSizesNotEqual) {
  Solution a({1.0});
  Solution b({1.0, 2.0});
  EXPECT_FALSE(a.is_equal(b));
}

TEST(ReplaceStrategyTest, EmptySetAndUnknownStrategy) {
  std::vector<Solution> empty;
  Rng rng(1);
  Solution s({0.0});
  s.set_value(1.0);
  EXPECT_THROW(replace_in_set(empty, s, PopulationRole::Negative, ReplaceStrategyKind::WorstReplace, rng),
               std::invalid_argument);
  std::vector<Solution> one = {s};
  EXPECT_THROW(replace_in_set(one, s, PopulationRole::Negative, static_cast<ReplaceStrategyKind>(99), rng),
               std::invalid_argument);
}

TEST(ReplaceStrategyTest, BinarySearchBranches) {
  std::vector<Solution> iset;
  Solution a({0.0});
  a.set_value(2.0);
  Solution b({1.0});
  b.set_value(4.0);
  Solution c({2.0});
  c.set_value(6.0);
  iset = {a, b, c};
  Rng rng(1);
  Solution low({9.0});
  low.set_value(1.0);
  replace_in_set(iset, low, PopulationRole::Positive, ReplaceStrategyKind::WorstReplace, rng);
  EXPECT_EQ(iset.front().value(), 1.0);
  Solution high({9.0});
  high.set_value(10.0);
  replace_in_set(iset, high, PopulationRole::Positive, ReplaceStrategyKind::WorstReplace, rng);
  Solution mid({9.0});
  mid.set_value(3.0);
  replace_in_set(iset, mid, PopulationRole::Positive, ReplaceStrategyKind::WorstReplace, rng);
  EXPECT_EQ(iset.size(), 3u);
}

TEST(AxisAlignedTest, FitErrorsAndSampleSpace) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Continuous);
  AxisAlignedClassifier clf;
  Rng rng(1);
  EXPECT_THROW(clf.fit(dim, {}, {Solution({1.0})}, 1, rng), std::invalid_argument);
  Solution pos({0.0});
  pos.set_value(0.0);
  Solution neg({1.0});
  neg.set_value(1.0);
  clf.fit(dim, {pos}, {neg}, 0, rng);
  EXPECT_NO_THROW(clf.sample_space());
}

TEST(AxisAlignedTest, DiscreteRemainIndexExhausted) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Discrete);
  Solution pos({0.0});
  pos.set_value(0.0);
  Solution neg({0.0});
  neg.set_value(1.0);
  AxisAlignedClassifier clf;
  Rng rng(99);
  EXPECT_NO_THROW(clf.fit(dim, {pos}, {neg}, 1, rng));
}

TEST(AxisAlignedTest, FitWithZeroUncertainBits) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Continuous);
  Solution pos({0.0});
  pos.set_value(0.0);
  Solution neg({1.0});
  neg.set_value(1.0);
  AxisAlignedClassifier clf;
  Rng rng(2);
  clf.fit(dim, {pos}, {neg}, 0, rng);
  EXPECT_NO_THROW(clf.sample(rng));
}

TEST(RacosCommonTest, ErrorPathsAndDistinctExhaustion) {
  RacosCommon common;
  EXPECT_THROW(common.selection(), std::logic_error);
  EXPECT_THROW(common.init_population(), std::logic_error);

  Dimension dim(1);
  dim.set(0, 0.0, 0.0, VarType::Discrete);
  Objective obj(dim, [](const std::vector<double>&) { return 0.0; });
  Parameter param;
  param.set_train_size(1);
  param.set_positive_size(1);
  param.set_max_distinct_retries(3);
  Rng rng(1);
  common.set_objective(&obj);
  common.set_parameter(&param);
  common.set_rng(&rng);
  common.init_population();
  EXPECT_EQ(common.data().size(), 1u);

  bool distinct = true;
  Solution existing({0.0});
  existing.set_value(0.0);
  param.set_max_distinct_retries(100);
  Solution out = common.distinct_sample({existing}, &distinct, 5);
  EXPECT_FALSE(distinct);
  EXPECT_TRUE(out.x().empty());

  FixedClassifier fixed(dim, {0.0});
  distinct = true;
  out = common.distinct_sample_from_classifier(fixed, {existing}, &distinct, 5);
  EXPECT_FALSE(distinct);
  EXPECT_TRUE(out.x().empty());

  Parameter too_small;
  too_small.set_train_size(5);
  too_small.set_positive_size(1);
  common.set_parameter(&too_small);
  EXPECT_THROW(common.selection(), std::logic_error);
}

TEST(CandidateSamplerTest, NullClassifierRejected) {
  RacosCommon common;
  EXPECT_THROW(CandidateSampler(common, nullptr), std::invalid_argument);
}

TEST(OptTest, InvalidAlgorithmThrows) {
  Dimension dim(1);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0]; });
  Parameter param;
  param.set_algorithm(static_cast<AlgorithmKind>(99));
  EXPECT_THROW(Opt::minimize(obj, param), std::invalid_argument);
}

TEST(OptimizerEdgeTest, RacosZeroNegativeSize) {
  Dimension dim(2);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  dim.set(1, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0] + x[1] * x[1]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::Racos);
  param.set_train_size(5);
  param.set_positive_size(5);
  param.set_budget(50);
  param.set_seed(1);
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}

TEST(OptimizerEdgeTest, SRacosBudgetNotAboveTrain) {
  Dimension dim(1);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_train_size(20);
  param.set_budget(10);
  param.set_seed(1);
  const Solution best = Opt::minimize(obj, param);
  EXPECT_TRUE(best.evaluated());
}

TEST(OptimizerEdgeTest, TerminalValueStopsEarly) {
  Dimension dim(3);
  for (std::size_t i = 0; i < 3; ++i) {
    dim.set(i, -1.0, 1.0, VarType::Continuous);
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
  param.set_budget(500);
  param.set_train_size(10);
  param.set_positive_size(1);
  param.set_seed(2);
  param.set_terminal_value(1e9);
  EXPECT_NO_THROW(Opt::minimize(obj, param));

  Parameter racos = param;
  racos.set_algorithm(AlgorithmKind::Racos);
  racos.set_terminal_value(1e9);
  EXPECT_NO_THROW(Opt::minimize(obj, racos));
}

TEST(OptimizerEdgeTest, ExplorationBranchWithoutClassifierFit) {
  Dimension dim(1);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(30);
  param.set_train_size(5);
  param.set_positive_size(1);
  param.set_probability(0.0);
  param.set_seed(4);
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}

TEST(OptimizerEdgeTest, SRacosEmptySampleReturnsEarly) {
  Dimension dim(1);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(50);
  param.set_train_size(5);
  param.set_positive_size(1);
  param.set_seed(8);
  param.set_classifier(std::make_shared<EmptySampleClassifier>(dim));
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}

TEST(OptimizerEdgeTest, CustomClassifierSharedPtr) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(25);
  param.set_train_size(5);
  param.set_positive_size(1);
  param.set_seed(5);
  param.set_classifier(std::make_shared<AxisAlignedClassifier>());
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}

TEST(OptimizerEdgeTest, RacosEmptySampleReturnsEarly) {
  Dimension dim(1);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0]; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::Racos);
  param.set_budget(40);
  param.set_train_size(5);
  param.set_positive_size(1);
  param.set_seed(10);
  param.set_classifier(std::make_shared<EmptySampleClassifier>(dim));
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}

TEST(OptimizerEdgeTest, SRacosDistinctRetryLimit) {
  Dimension dim = make_discrete_dim(1, 0, 1);
  Objective obj(dim, [](const std::vector<double>&) { return 0.0; });
  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(30);
  param.set_train_size(2);
  param.set_positive_size(1);
  param.set_probability(0.0);
  param.set_max_distinct_retries(2);
  param.set_seed(6);
  EXPECT_NO_THROW(Opt::minimize(obj, param));
}
