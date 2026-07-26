#include <gtest/gtest.h>

#include "owc/solution.hpp"

using namespace owc;

TEST(SolutionTest, EqualityAndCopy) {
  Solution a({1.0, 2.0, 3.0});
  a.set_value(4.5);
  Solution b = a.copy();
  EXPECT_TRUE(a.is_equal(b));
  EXPECT_EQ(b.value(), 4.5);
  EXPECT_TRUE(b.evaluated());
  b.x()[1] = 9.0;
  EXPECT_FALSE(a.is_equal(b));
}
