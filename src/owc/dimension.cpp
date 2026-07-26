#include "owc/dimension.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace owc {

Dimension::Dimension(std::size_t size) : specs_(size) {}

void Dimension::resize(std::size_t size) { specs_.assign(size, DimSpec{}); }

void Dimension::set(std::size_t index, double lo, double hi, VarType type) {
  if (index >= specs_.size()) {
    throw std::out_of_range("Dimension::set: index out of range");
  }
  if (lo > hi) {
    throw std::invalid_argument("Dimension::set: lo > hi");
  }
  specs_[index] = DimSpec{lo, hi, type};
}

void Dimension::set_all(const std::vector<DimSpec>& specs) { specs_ = specs; }

double Dimension::sample_coordinate(std::size_t index, Rng& rng) const {
  const DimSpec& s = specs_.at(index);
  if (s.type == VarType::Continuous) {
    return rng.uniform_real(s.lo, s.hi);
  }
  const int ilo = static_cast<int>(std::llround(s.lo));
  const int ihi = static_cast<int>(std::llround(s.hi));
  return static_cast<double>(rng.uniform_int(ilo, ihi));
}

std::vector<double> Dimension::sample_uniform(Rng& rng) const {
  std::vector<double> x(specs_.size());
  for (std::size_t i = 0; i < specs_.size(); ++i) {
    x[i] = sample_coordinate(i, rng);
  }
  return x;
}

bool Dimension::is_fully_discrete() const {
  if (specs_.empty()) {
    return false;
  }
  for (const auto& s : specs_) {
    if (s.type == VarType::Continuous) {
      return false;
    }
  }
  return true;
}

std::size_t Dimension::discrete_cardinality() const {
  if (!is_fully_discrete()) {
    return 0;
  }
  std::size_t card = 1;
  for (const auto& s : specs_) {
    const int ilo = static_cast<int>(std::llround(s.lo));
    const int ihi = static_cast<int>(std::llround(s.hi));
    if (ihi < ilo) {
      return 0;
    }
    const std::size_t span = static_cast<std::size_t>(ihi - ilo + 1);
    if (span == 0 || card > std::numeric_limits<std::size_t>::max() / span) {
      return 0;
    }
    card *= span;
  }
  return card;
}

}  // namespace owc
