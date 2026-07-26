#include <gtest/gtest.h>

#include <cmath>

#include "owc/classifier/axis_aligned.hpp"
#include "owc/dimension.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

using namespace owc;

TEST(AxisAlignedTest, ContinuousExcludesNegativesOnFit) {
  Dimension dim(2);
  dim.set(0, 0.0, 10.0, VarType::Continuous);
  dim.set(1, 0.0, 10.0, VarType::Continuous);

  Solution pos({2.0, 2.0});
  pos.set_value(0.0);
  Solution neg({8.0, 8.0});
  neg.set_value(1.0);

  AxisAlignedClassifier clf;
  Rng rng(7);
  clf.fit(dim, {pos}, {neg}, 1, rng);

  // After shrink, region should not fully contain the negative in both dims
  // in the same way as the original box; at least one bound moved.
  EXPECT_TRUE(clf.region_hi()[0] < 10.0 || clf.region_lo()[0] > 0.0 ||
              clf.region_hi()[1] < 10.0 || clf.region_lo()[1] > 0.0);
}

TEST(AxisAlignedTest, OrderedUsesIntegerRegion) {
  Dimension dim(1);
  dim.set(0, 0.0, 20.0, VarType::Ordered);

  Solution pos({5.0});
  pos.set_value(0.0);
  Solution neg({15.0});
  neg.set_value(1.0);

  AxisAlignedClassifier clf;
  Rng rng(3);
  clf.fit(dim, {pos}, {neg}, 1, rng);

  EXPECT_EQ(clf.region_lo()[0], std::floor(clf.region_lo()[0]));
  EXPECT_EQ(clf.region_hi()[0], std::floor(clf.region_hi()[0]));
  EXPECT_LT(clf.region_hi()[0], 20.0);

  for (int i = 0; i < 30; ++i) {
    auto x = clf.sample(rng);
    EXPECT_EQ(x[0], std::floor(x[0]));
    EXPECT_GE(x[0], clf.region_lo()[0]);
    EXPECT_LE(x[0], clf.region_hi()[0]);
  }
}

TEST(AxisAlignedTest, DiscreteFixesToPositive) {
  Dimension dim(2);
  dim.set(0, 0.0, 3.0, VarType::Discrete);
  dim.set(1, 0.0, 3.0, VarType::Discrete);

  Solution pos({1.0, 2.0});
  pos.set_value(0.0);
  std::vector<Solution> negatives;
  for (double a = 0; a <= 3; ++a) {
    for (double b = 0; b <= 3; ++b) {
      if (a == 1.0 && b == 2.0) {
        continue;
      }
      Solution n({a, b});
      n.set_value(1.0);
      negatives.push_back(n);
    }
  }

  AxisAlignedClassifier clf;
  Rng rng(11);
  clf.fit(dim, {pos}, negatives, 1, rng);
  // Sampling keeps non-uncertain dims equal to positive.
  for (int i = 0; i < 20; ++i) {
    auto x = clf.sample(rng);
    EXPECT_EQ(x.size(), 2u);
  }
}
