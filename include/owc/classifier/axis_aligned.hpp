#pragma once

#include <vector>

#include "owc/classifier/classifier.hpp"

namespace owc {

// Default RACOS axis-aligned mixed classifier (ZOOpt mixed_classification).
class AxisAlignedClassifier : public IClassifier {
public:
  void fit(const Dimension& dim,
           const std::vector<Solution>& positive,
           const std::vector<Solution>& negative,
           int uncertain_bits,
           Rng& rng) override;

  std::vector<double> sample(Rng& rng) const override;
  Dimension sample_space() const override;

  const std::vector<double>& region_lo() const { return region_lo_; }
  const std::vector<double>& region_hi() const { return region_hi_; }
  const std::vector<std::size_t>& uncertain_indices() const { return uncertain_indices_; }
  const Solution& positive_anchor() const { return positive_anchor_; }

private:
  void reset_region(const Dimension& dim);
  void set_uncertain_bits(const std::vector<std::size_t>& index_set, int ub, Rng& rng);

  Dimension dim_;
  std::vector<double> region_lo_;
  std::vector<double> region_hi_;
  std::vector<std::size_t> uncertain_indices_;
  Solution positive_anchor_;
  int uncertain_bits_ = 1;
};

}  // namespace owc
