#include <gtest/gtest.h>

#include "owc/objective.hpp"
#include "owc/parameter.hpp"
#include "owc/racos/racos_common.hpp"
#include "owc/rng.hpp"

using namespace owc;

TEST(RacosCommonTest, InitAndSelection) {
  Dimension dim(2);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  dim.set(1, -1.0, 1.0, VarType::Continuous);
  Objective obj(dim, [](const std::vector<double>& x) { return x[0] * x[0] + x[1] * x[1]; });

  Parameter param;
  param.set_train_size(10);
  param.set_positive_size(2);
  param.set_seed(123);

  Rng rng(param.seed());
  RacosCommon common;
  common.set_objective(&obj);
  common.set_parameter(&param);
  common.set_rng(&rng);
  common.init_population();

  EXPECT_EQ(common.positive_data().size(), 2u);
  EXPECT_EQ(common.negative_data().size(), 8u);
  EXPECT_LE(common.positive_data()[0].value(), common.positive_data()[1].value());
  EXPECT_EQ(common.best_solution().value(), common.positive_data()[0].value());
}
