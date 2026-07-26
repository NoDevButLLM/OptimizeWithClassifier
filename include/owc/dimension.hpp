#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "owc/rng.hpp"

namespace owc {

enum class VarType {
  Continuous,  // real interval [lo, hi]
  Ordered,     // discrete ordered values (e.g. integers) in [lo, hi]
  Discrete,    // unordered categorical codes in [lo, hi]
};

struct DimSpec {
  double lo = 0.0;
  double hi = 1.0;
  VarType type = VarType::Continuous;
};

class Dimension {
public:
  Dimension() = default;
  explicit Dimension(std::size_t size);

  void resize(std::size_t size);
  void set(std::size_t index, double lo, double hi, VarType type);
  void set_all(const std::vector<DimSpec>& specs);

  std::size_t size() const { return specs_.size(); }
  const DimSpec& at(std::size_t index) const { return specs_.at(index); }
  DimSpec& at(std::size_t index) { return specs_.at(index); }
  const std::vector<DimSpec>& specs() const { return specs_; }

  std::vector<double> sample_uniform(Rng& rng) const;
  double sample_coordinate(std::size_t index, Rng& rng) const;

  // True when every dimension is Ordered or Discrete (finite enumerable space).
  bool is_fully_discrete() const;
  // Approximate cardinality when fully discrete; 0 if continuous or overflow.
  std::size_t discrete_cardinality() const;

private:
  std::vector<DimSpec> specs_;
};

}  // namespace owc
