#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "owc/classifier/classifier.hpp"

namespace owc {

enum class AlgorithmKind { Racos, SRacos };

enum class ReplaceStrategyKind { WorstReplace, RandomReplace, LargestMargin };

class Parameter {
public:
  Parameter() = default;

  std::size_t budget() const { return budget_; }
  void set_budget(std::size_t b) { budget_ = b; }

  std::size_t train_size() const { return train_size_; }
  void set_train_size(std::size_t s) { train_size_ = s; }

  std::size_t positive_size() const { return positive_size_; }
  void set_positive_size(std::size_t s) { positive_size_ = s; }

  std::size_t negative_size() const {
    return train_size_ > positive_size_ ? train_size_ - positive_size_ : 0;
  }

  double probability() const { return probability_; }
  void set_probability(double p) { probability_ = p; }

  std::optional<int> uncertain_bits() const { return uncertain_bits_; }
  void set_uncertain_bits(int ub) { uncertain_bits_ = ub; }
  void clear_uncertain_bits() { uncertain_bits_.reset(); }

  std::uint64_t seed() const { return seed_; }
  void set_seed(std::uint64_t s) { seed_ = s; }

  AlgorithmKind algorithm() const { return algorithm_; }
  void set_algorithm(AlgorithmKind a) { algorithm_ = a; }

  ReplaceStrategyKind replace_strategy() const { return replace_strategy_; }
  void set_replace_strategy(ReplaceStrategyKind s) { replace_strategy_ = s; }

  std::optional<double> terminal_value() const { return terminal_value_; }
  void set_terminal_value(double v) { terminal_value_ = v; }
  void clear_terminal_value() { terminal_value_.reset(); }

  int max_distinct_retries() const { return max_distinct_retries_; }
  void set_max_distinct_retries(int n) { max_distinct_retries_ = n; }

  const std::shared_ptr<IClassifier>& classifier() const { return classifier_; }
  void set_classifier(std::shared_ptr<IClassifier> c) { classifier_ = std::move(c); }

private:
  std::size_t budget_ = 200;
  std::size_t train_size_ = 20;
  std::size_t positive_size_ = 1;
  double probability_ = 0.99;
  std::optional<int> uncertain_bits_;
  std::uint64_t seed_ = 42;
  AlgorithmKind algorithm_ = AlgorithmKind::SRacos;
  ReplaceStrategyKind replace_strategy_ = ReplaceStrategyKind::WorstReplace;
  std::optional<double> terminal_value_;
  int max_distinct_retries_ = 100;
  std::shared_ptr<IClassifier> classifier_;
};

// ZOOpt-style automatic uncertain-bits selection.
int choose_uncertain_bits(const Dimension& dim);

}  // namespace owc
