#include "owc/classifier/axis_aligned.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace owc {
namespace {

int as_int(double v) { return static_cast<int>(std::llround(v)); }

}  // namespace

void AxisAlignedClassifier::reset_region(const Dimension& dim) {
  dim_ = dim;
  region_lo_.resize(dim.size());
  region_hi_.resize(dim.size());
  for (std::size_t i = 0; i < dim.size(); ++i) {
    region_lo_[i] = dim.at(i).lo;
    region_hi_[i] = dim.at(i).hi;
  }
  uncertain_indices_.clear();
}

void AxisAlignedClassifier::set_uncertain_bits(const std::vector<std::size_t>& index_set,
                                               int ub,
                                               Rng& rng) {
  uncertain_indices_.clear();
  if (index_set.empty() || ub <= 0) {
    return;
  }
  const int take = std::min(ub, static_cast<int>(index_set.size()));
  std::vector<std::size_t> pool = index_set;
  for (int i = 0; i < take; ++i) {
    const int j = rng.uniform_int(i, static_cast<int>(pool.size()) - 1);
    std::swap(pool[static_cast<std::size_t>(i)], pool[static_cast<std::size_t>(j)]);
    uncertain_indices_.push_back(pool[static_cast<std::size_t>(i)]);
  }
}

void AxisAlignedClassifier::fit(const Dimension& dim,
                                const std::vector<Solution>& positive,
                                const std::vector<Solution>& negative,
                                int uncertain_bits,
                                Rng& rng) {
  if (positive.empty()) {
    throw std::invalid_argument("AxisAlignedClassifier::fit: empty positive set");
  }
  uncertain_bits_ = uncertain_bits;
  reset_region(dim);

  positive_anchor_ = positive[static_cast<std::size_t>(rng.uniform_int(0, static_cast<int>(positive.size()) - 1))].copy();

  std::vector<Solution> neg = negative;
  int len_negative = static_cast<int>(neg.size());

  std::vector<std::size_t> index_set(dim.size());
  std::vector<std::size_t> remain_index_set(dim.size());
  for (std::size_t i = 0; i < dim.size(); ++i) {
    index_set[i] = i;
    remain_index_set[i] = i;
  }

  while (len_negative > 0) {
    if (remain_index_set.empty()) {
      break;
    }
    const int rk = rng.uniform_int(0, static_cast<int>(remain_index_set.size()) - 1);
    const std::size_t k = remain_index_set[static_cast<std::size_t>(rk)];
    const double x_pos_k = positive_anchor_.x_at(k);
    const VarType type = dim.at(k).type;

    if (type == VarType::Continuous) {
      const int ni = rng.uniform_int(0, len_negative - 1);
      const double x_neg_k = neg[static_cast<std::size_t>(ni)].x_at(k);
      if (x_pos_k < x_neg_k) {
        const double r = rng.uniform_real(x_pos_k, x_neg_k);
        if (r < region_hi_[k]) {
          region_hi_[k] = r;
        }
        int i = 0;
        while (i < len_negative) {
          if (neg[static_cast<std::size_t>(i)].x_at(k) >= r) {
            --len_negative;
            std::swap(neg[static_cast<std::size_t>(i)], neg[static_cast<std::size_t>(len_negative)]);
          } else {
            ++i;
          }
        }
      } else {
        const double r = rng.uniform_real(x_neg_k, x_pos_k);
        if (r > region_lo_[k]) {
          region_lo_[k] = r;
        }
        int i = 0;
        while (i < len_negative) {
          if (neg[static_cast<std::size_t>(i)].x_at(k) <= r) {
            --len_negative;
            std::swap(neg[static_cast<std::size_t>(i)], neg[static_cast<std::size_t>(len_negative)]);
          } else {
            ++i;
          }
        }
      }
    } else if (type == VarType::Ordered) {
      const int ni = rng.uniform_int(0, len_negative - 1);
      const int x_pos_i = as_int(x_pos_k);
      const int x_neg_i = as_int(neg[static_cast<std::size_t>(ni)].x_at(k));
      if (x_pos_i < x_neg_i) {
        // r in [x_pos_i, x_neg_i)
        int r = x_pos_i;
        if (x_neg_i > x_pos_i) {
          r = rng.uniform_int(x_pos_i, x_neg_i - 1);
        }
        if (static_cast<double>(r) < region_hi_[k]) {
          region_hi_[k] = static_cast<double>(r);
        }
        int i = 0;
        while (i < len_negative) {
          if (as_int(neg[static_cast<std::size_t>(i)].x_at(k)) >= r) {
            --len_negative;
            std::swap(neg[static_cast<std::size_t>(i)], neg[static_cast<std::size_t>(len_negative)]);
          } else {
            ++i;
          }
        }
      } else {
        // r in [x_neg_i, x_pos_i]
        const int r = rng.uniform_int(x_neg_i, x_pos_i);
        if (static_cast<double>(r) > region_lo_[k]) {
          region_lo_[k] = static_cast<double>(r);
        }
        int i = 0;
        while (i < len_negative) {
          if (as_int(neg[static_cast<std::size_t>(i)].x_at(k)) <= r) {
            --len_negative;
            std::swap(neg[static_cast<std::size_t>(i)], neg[static_cast<std::size_t>(len_negative)]);
          } else {
            ++i;
          }
        }
      }
    } else {  // Discrete unordered: fix to positive value (ZOOpt)
      int deleted = 0;
      int i = 0;
      while (i < len_negative) {
        if (neg[static_cast<std::size_t>(i)].x_at(k) != x_pos_k) {
          --len_negative;
          ++deleted;
          std::swap(neg[static_cast<std::size_t>(i)], neg[static_cast<std::size_t>(len_negative)]);
        } else {
          ++i;
        }
      }
      remain_index_set.erase(remain_index_set.begin() + rk);
      if (deleted != 0) {
        index_set.erase(std::remove(index_set.begin(), index_set.end(), k), index_set.end());
        if (index_set.empty()) {
          index_set.push_back(k);
        }
      }
    }
    // Continuous / Ordered keep k in remain_index_set so the same axis can be cut again.
  }

  set_uncertain_bits(index_set, uncertain_bits_, rng);
}

std::vector<double> AxisAlignedClassifier::sample(Rng& rng) const {
  std::vector<double> x = positive_anchor_.x();
  for (std::size_t index : uncertain_indices_) {
    const VarType type = dim_.at(index).type;
    if (type == VarType::Continuous) {
      x[index] = rng.uniform_real(region_lo_[index], region_hi_[index]);
    } else {
      const int ilo = as_int(region_lo_[index]);
      const int ihi = as_int(region_hi_[index]);
      if (ilo > ihi) {
        x[index] = positive_anchor_.x_at(index);
      } else {
        x[index] = static_cast<double>(rng.uniform_int(ilo, ihi));
      }
    }
  }
  return x;
}

Dimension AxisAlignedClassifier::sample_space() const {
  Dimension out(dim_.size());
  for (std::size_t i = 0; i < dim_.size(); ++i) {
    out.set(i, region_lo_[i], region_hi_[i], dim_.at(i).type);
  }
  return out;
}

}  // namespace owc
