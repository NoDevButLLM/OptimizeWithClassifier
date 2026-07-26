# OptimizeWithClassifier (owc)

C++17 reimplementation of **RACOS** and **SRACOS** (classification-based derivative-free optimizers), with a shared core and pluggable classifiers.

Inspired by [eyounx/RACOS](https://github.com/eyounx/RACOS) and [ZOOpt](https://github.com/polixir/ZOOpt).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Test coverage (gcov)

Enable `--coverage` via CMake and run the helper script (builds `build-coverage/`, runs tests, prints a summary):

```bash
./scripts/coverage.sh
```

- Summary: `coverage/summary.txt`
- Per-line `.gcov` files: `coverage/gcov/`
- Optional HTML report: install [gcovr](https://gcovr.com/) (`pip install gcovr`) and re-run the script.

Current library line coverage (from unit tests) is about **98%** of executable lines under `src/owc/`.

## Quick start

```cpp
#include "owc/opt.hpp"
#include "owc/objective.hpp"
#include "owc/parameter.hpp"

using namespace owc;

Dimension dim(5);
for (size_t i = 0; i < 5; ++i) {
  dim.set(i, -1.0, 1.0, VarType::Continuous);
}
Objective obj(dim, [](const std::vector<double>& x) {
  double s = 0;
  for (double v : x) s += v * v;
  return s;
});

Parameter p;
p.set_algorithm(AlgorithmKind::SRacos);  // or AlgorithmKind::Racos
p.set_budget(1000);
p.set_train_size(20);
p.set_positive_size(1);
p.set_seed(42);

Solution best = Opt::minimize(obj, p);
```

## Variable types

| `VarType` | Meaning | Default classifier behavior |
|-----------|---------|-----------------------------|
| `Continuous` | Real `[lo, hi]` | Real threshold cuts |
| `Ordered` | Discrete ordered (e.g. integers) in `[lo, hi]` | Integer threshold cuts |
| `Discrete` | Unordered categorical codes in `[lo, hi]` | Fix coordinate to positive sample |

Mixed spaces are supported in one `Dimension`.

## Algorithms and policies

- **RACOS** — batch sampling; population refreshed via selection each iteration.
- **SRACOS** — one sample per evaluation; positive set uses worst-replace insert; negative set uses `WR` / `RR` / `LM` (`ReplaceStrategyKind`).

## Custom classifiers

Implement `owc::IClassifier` (`fit` / `sample` / `sample_space`) and set:

```cpp
p.set_classifier(std::make_shared<MyClassifier>());
```

If unset, `AxisAlignedClassifier` (classic RACOS mixed shrink) is used.

## Layout

- `include/owc/` — public headers
- `src/owc/` — library sources
- `tests/` — GoogleTest
- `examples/` — Sphere and mixed-space demos

## License

GPL-2.0 (same family as upstream RACOS).
