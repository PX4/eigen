// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Geometry>

template <typename Scalar, int Dim, bool Expression>
static void BM_AlignedBoxTranslate(benchmark::State& state) {
  using Vector = Eigen::Matrix<Scalar, Dim, 1>;
  using Box = Eigen::AlignedBox<Scalar, Dim>;
  const Eigen::Index size = Dim == Eigen::Dynamic ? state.range(0) : Dim;
  const Vector min = Vector::Zero(size);
  const Vector max = Vector::Ones(size);
  const Vector translation = Vector::LinSpaced(size, Scalar(0.000001), Scalar(0.000002));
  Vector expected = translation;
  if (Expression) expected.reverseInPlace();
  Box box(min, max);
  if (Expression)
    box.translate(translation.reverse());
  else
    box.translate(translation);
  if (!(box.min)().isApprox(min + expected) || !(box.max)().isApprox(max + expected)) {
    state.SkipWithError("incorrect translation");
    return;
  }
  box = Box(min, max);
  for (auto _ : state) {
    if (Expression)
      box.translate(translation.reverse());
    else
      box.translate(translation);
    benchmark::DoNotOptimize((box.min)().data());
    benchmark::DoNotOptimize((box.max)().data());
    benchmark::ClobberMemory();
  }
}

BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, float, 3, false);
BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, double, 3, false);
BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, float, Eigen::Dynamic, false)->Arg(3)->Arg(32)->Arg(1024);
BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, double, Eigen::Dynamic, false)->Arg(3)->Arg(32)->Arg(1024);
BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, double, 3, true);
BENCHMARK_TEMPLATE(BM_AlignedBoxTranslate, double, Eigen::Dynamic, true)->Arg(3)->Arg(32)->Arg(1024);
