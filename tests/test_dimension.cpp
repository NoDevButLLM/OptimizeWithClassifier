#include <gtest/gtest.h>

#include <cmath>

#include "owc/dimension.hpp"
#include "owc/rng.hpp"

using namespace owc;

TEST(DimensionTest, ContinuousSamplingInBounds) {
  Dimension dim(2);
  dim.set(0, -1.0, 1.0, VarType::Continuous);
  dim.set(1, 0.0, 5.0, VarType::Continuous);
  Rng rng(1);
  for (int i = 0; i < 100; ++i) {
    auto x = dim.sample_uniform(rng);
    EXPECT_GE(x[0], -1.0);
    EXPECT_LE(x[0], 1.0);
    EXPECT_GE(x[1], 0.0);
    EXPECT_LE(x[1], 5.0);
  }
}

TEST(DimensionTest, OrderedSamplesAreIntegers) {
  Dimension dim(1);
  dim.set(0, 0.0, 10.0, VarType::Ordered);
  Rng rng(2);
  for (int i = 0; i < 50; ++i) {
    const double v = dim.sample_coordinate(0, rng);
    EXPECT_EQ(v, std::floor(v));
    EXPECT_GE(v, 0.0);
    EXPECT_LE(v, 10.0);
  }
}

TEST(DimensionTest, DiscreteCardinality) {
  Dimension dim(2);
  dim.set(0, 0.0, 1.0, VarType::Discrete);
  dim.set(1, 0.0, 2.0, VarType::Ordered);
  EXPECT_TRUE(dim.is_fully_discrete());
  EXPECT_EQ(dim.discrete_cardinality(), 2u * 3u);
}

TEST(DimensionTest, ContinuousNotFullyDiscrete) {
  Dimension dim(1);
  dim.set(0, 0.0, 1.0, VarType::Continuous);
  EXPECT_FALSE(dim.is_fully_discrete());
  EXPECT_EQ(dim.discrete_cardinality(), 0u);
}
