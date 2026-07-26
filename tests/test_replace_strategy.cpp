#include <gtest/gtest.h>

#include "owc/racos/replace_strategy.hpp"
#include "owc/rng.hpp"
#include "owc/solution.hpp"

using namespace owc;

static Solution make_sol(std::vector<double> x, double value) {
  Solution s(std::move(x));
  s.set_value(value);
  return s;
}

TEST(ReplaceStrategyTest, WorstReplacePositiveInsertsSorted) {
  std::vector<Solution> pos = {make_sol({0}, 1.0), make_sol({1}, 3.0), make_sol({2}, 5.0)};
  Rng rng(1);
  Solution displaced =
      replace_in_set(pos, make_sol({9}, 2.0), PopulationRole::Positive,
                     ReplaceStrategyKind::WorstReplace, rng);
  EXPECT_EQ(displaced.value(), 5.0);
  ASSERT_EQ(pos.size(), 3u);
  EXPECT_EQ(pos[0].value(), 1.0);
  EXPECT_EQ(pos[1].value(), 2.0);
  EXPECT_EQ(pos[2].value(), 3.0);
}

TEST(ReplaceStrategyTest, WorstReplaceNegativeOnlyIfBetter) {
  std::vector<Solution> neg = {make_sol({0}, 4.0), make_sol({1}, 8.0)};
  Rng rng(1);
  Solution out = replace_in_set(neg, make_sol({2}, 5.0), PopulationRole::Negative,
                                ReplaceStrategyKind::WorstReplace, rng);
  EXPECT_EQ(out.value(), 8.0);
  EXPECT_EQ(neg[0].value() + neg[1].value(), 9.0);

  Solution rejected = replace_in_set(neg, make_sol({3}, 100.0), PopulationRole::Negative,
                                     ReplaceStrategyKind::WorstReplace, rng);
  EXPECT_EQ(rejected.value(), 100.0);
}

TEST(ReplaceStrategyTest, RandomReplaceChangesOne) {
  std::vector<Solution> set = {make_sol({0}, 1.0), make_sol({1}, 2.0)};
  Rng rng(5);
  Solution old = replace_in_set(set, make_sol({9}, 0.5), PopulationRole::Negative,
                                ReplaceStrategyKind::RandomReplace, rng);
  EXPECT_TRUE(old.value() == 1.0 || old.value() == 2.0);
  bool found = false;
  for (const auto& s : set) {
    if (s.x()[0] == 9.0) {
      found = true;
    }
  }
  EXPECT_TRUE(found);
}

TEST(ReplaceStrategyTest, LargestMarginReplacesFarthest) {
  std::vector<Solution> set = {make_sol({0.0}, 1.0), make_sol({10.0}, 2.0), make_sol({1.0}, 3.0)};
  Rng rng(1);
  Solution out = replace_in_set(set, make_sol({5.0}, 0.0), PopulationRole::Negative,
                                ReplaceStrategyKind::LargestMargin, rng);
  // Best is {0}, farthest is {10}.
  EXPECT_EQ(out.x()[0], 10.0);
}
