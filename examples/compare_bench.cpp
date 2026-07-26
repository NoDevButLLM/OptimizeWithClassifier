#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "owc/objective.hpp"
#include "owc/opt.hpp"
#include "owc/parameter.hpp"

#include "benchmark_suite.hpp"

using namespace owc;

namespace {

Dimension box_dim(std::size_t n) {
  Dimension dim(n);
  for (std::size_t i = 0; i < n; ++i) {
    dim.set(i, bench::kBoxLo, bench::kBoxHi, VarType::Continuous);
  }
  return dim;
}

Objective make_objective(const bench::ProblemEntry& problem, std::size_t n) {
  const Dimension dim = box_dim(n);
  return Objective(dim, problem.eval);
}

void print_usage() {
  std::cerr << "usage: compare_bench [--json] <problem_id> [dim] [budget] [seed]\n";
  std::cerr << "       compare_bench --list\n";
  std::cerr << "  --json  print one JSON line: {\"value\":..., \"x\":[...]}\n";
  std::cerr << "Problems:\n";
  for (const bench::ProblemEntry& p : bench::kAllProblems) {
    std::cerr << "  " << p.id << " (" << (p.convex ? "convex" : "non-convex") << ", "
              << p.category << ")\n";
  }
}

void print_json_solution(const Solution& best) {
  std::cout << std::setprecision(17);
  std::cout << "{\"value\":" << best.value() << ",\"x\":[";
  for (std::size_t i = 0; i < best.x().size(); ++i) {
    if (i > 0) {
      std::cout << ',';
    }
    std::cout << best.x()[i];
  }
  std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--list") {
    print_usage();
    return 0;
  }

  if (argc < 2) {
    print_usage();
    return 1;
  }

  int argi = 1;
  bool json_out = false;
  if (std::string(argv[argi]) == "--json") {
    json_out = true;
    ++argi;
  }

  if (argc <= argi) {
    print_usage();
    return 1;
  }

  const std::string problem_id = argv[argi];
  const bench::ProblemEntry* problem = bench::find_problem(problem_id);
  if (problem == nullptr) {
    if (problem_id == "quadratic") {
      problem = bench::find_problem("sphere");
    }
  }
  if (problem == nullptr) {
    std::cerr << "unknown problem: " << problem_id << "\n";
    print_usage();
    return 2;
  }

  const std::size_t dim =
      (argc > argi + 1) ? static_cast<std::size_t>(std::atoi(argv[argi + 1])) : 30;
  const std::size_t budget =
      (argc > argi + 2) ? static_cast<std::size_t>(std::atoi(argv[argi + 2])) : dim * 100;
  const std::uint64_t seed =
      (argc > argi + 3) ? static_cast<std::uint64_t>(std::strtoull(argv[argi + 3], nullptr, 10)) : 42;

  if (dim < 2 && (problem_id == "rosenbrock" || problem_id == "dixon_price")) {
    std::cerr << problem_id << " requires dim >= 2\n";
    return 2;
  }

  Objective obj = make_objective(*problem, dim);

  Parameter param;
  param.set_algorithm(AlgorithmKind::SRacos);
  param.set_budget(budget);
  param.set_train_size(20);
  param.set_positive_size(1);
  param.set_probability(0.99);
  param.set_uncertain_bits(1);
  param.set_seed(seed);
  param.set_replace_strategy(ReplaceStrategyKind::WorstReplace);

  const Solution best = Opt::minimize(obj, param);
  if (json_out) {
    print_json_solution(best);
  } else {
    std::cout << best.value() << '\n';
  }
  return 0;
}
