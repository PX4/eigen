// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

// discard stack allocation as that too bypasses malloc
#define EIGEN_STACK_ALLOCATION_LIMIT 0
// heap allocation will raise an assert if enabled at runtime
#define EIGEN_RUNTIME_NO_MALLOC

#include "main.h"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>

template <typename MatrixType>
void nomalloc(const MatrixType& m) {
  /* this test check no dynamic memory allocation are issued with fixed-size matrices
   */
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  Index rows = m.rows();
  Index cols = m.cols();

  MatrixType m1 = MatrixType::Random(rows, cols), m2 = MatrixType::Random(rows, cols), m3(rows, cols);

  Scalar s1 = internal::random<Scalar>();

  Index r = internal::random<Index>(0, rows - 1), c = internal::random<Index>(0, cols - 1);

  VERIFY_IS_APPROX((m1 + m2) * s1, s1 * m1 + s1 * m2);
  VERIFY_IS_APPROX((m1 + m2)(r, c), (m1(r, c)) + (m2(r, c)));
  VERIFY_IS_APPROX(m1.cwiseProduct(m1.block(0, 0, rows, cols)), (m1.array() * m1.array()).matrix());
  VERIFY_IS_APPROX((m1 * m1.transpose()) * m2, m1 * (m1.transpose() * m2));

  m2.col(0).noalias() = m1 * m1.col(0);
  m2.col(0).noalias() -= m1.adjoint() * m1.col(0);
  m2.col(0).noalias() -= m1 * m1.row(0).adjoint();
  m2.col(0).noalias() -= m1.adjoint() * m1.row(0).adjoint();

  m2.row(0).noalias() = m1.row(0) * m1;
  m2.row(0).noalias() -= m1.row(0) * m1.adjoint();
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1;
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1.adjoint();
  VERIFY_IS_APPROX(m2, m2);

  m2.col(0).noalias() = m1.template triangularView<Upper>() * m1.col(0);
  m2.col(0).noalias() -= m1.adjoint().template triangularView<Upper>() * m1.col(0);
  m2.col(0).noalias() -= m1.template triangularView<Upper>() * m1.row(0).adjoint();
  m2.col(0).noalias() -= m1.adjoint().template triangularView<Upper>() * m1.row(0).adjoint();

  m2.row(0).noalias() = m1.row(0) * m1.template triangularView<Upper>();
  m2.row(0).noalias() -= m1.row(0) * m1.adjoint().template triangularView<Upper>();
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1.template triangularView<Upper>();
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1.adjoint().template triangularView<Upper>();
  VERIFY_IS_APPROX(m2, m2);

  m2.col(0).noalias() = m1.template selfadjointView<Upper>() * m1.col(0);
  m2.col(0).noalias() -= m1.adjoint().template selfadjointView<Upper>() * m1.col(0);
  m2.col(0).noalias() -= m1.template selfadjointView<Upper>() * m1.row(0).adjoint();
  m2.col(0).noalias() -= m1.adjoint().template selfadjointView<Upper>() * m1.row(0).adjoint();

  m2.row(0).noalias() = m1.row(0) * m1.template selfadjointView<Upper>();
  m2.row(0).noalias() -= m1.row(0) * m1.adjoint().template selfadjointView<Upper>();
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1.template selfadjointView<Upper>();
  m2.row(0).noalias() -= m1.col(0).adjoint() * m1.adjoint().template selfadjointView<Upper>();
  VERIFY_IS_APPROX(m2, m2);

  m2.template selfadjointView<Lower>().rankUpdate(m1.col(0), -1);
  m2.template selfadjointView<Upper>().rankUpdate(m1.row(0), -1);
  m2.template selfadjointView<Lower>().rankUpdate(m1.col(0), m1.col(0));  // rank-2

  MatrixType spd = m1 * m1.adjoint();
  spd.diagonal().array() += RealScalar(rows);
  LLT<MatrixType> llt(spd);
  VERIFY_IS_EQUAL(llt.info(), Success);
  llt.rankUpdate(m1.col(0), RealScalar(1));

  // The following fancy matrix-matrix products are not safe yet regarding static allocation
  m2.template selfadjointView<Lower>().rankUpdate(m1);
  m2 += m2.template triangularView<Upper>() * m1;
  m2.template triangularView<Upper>() = m2 * m2;
  m1 += m1.template selfadjointView<Lower>() * m2;
  VERIFY_IS_APPROX(m2, m2);
}

template <typename Scalar>
void ctms_decompositions() {
  const int maxSize = 16;
  const int size = 12;

  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, 0, maxSize, maxSize>;

  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, 0, maxSize, 1>;

  using ComplexMatrix = Eigen::Matrix<std::complex<Scalar>, Eigen::Dynamic, Eigen::Dynamic, 0, maxSize, maxSize>;

  const Matrix A(Matrix::Random(size, size)), B(Matrix::Random(size, size));
  Matrix X(size, size);
  const ComplexMatrix complexA(ComplexMatrix::Random(size, size));
  const Matrix saA = A.adjoint() * A;
  const Vector b(Vector::Random(size));
  Vector x(size);

  // Cholesky module
  Eigen::LLT<Matrix> LLT;
  LLT.compute(A);
  X = LLT.solve(B);
  x = LLT.solve(b);
  LLT.compute(saA);
  VERIFY_IS_EQUAL(LLT.info(), Eigen::Success);
  LLT.rankUpdate(b, Scalar(1));
  Eigen::LDLT<Matrix> LDLT;
  LDLT.compute(A);
  X = LDLT.solve(B);
  x = LDLT.solve(b);

  // Eigenvalues module
  Eigen::HessenbergDecomposition<ComplexMatrix> hessDecomp;
  hessDecomp.compute(complexA);
  Eigen::ComplexSchur<ComplexMatrix> cSchur(size);
  cSchur.compute(complexA);
  Eigen::ComplexEigenSolver<ComplexMatrix> cEigSolver;
  cEigSolver.compute(complexA);
  Eigen::EigenSolver<Matrix> eigSolver;
  eigSolver.compute(A);
  Eigen::SelfAdjointEigenSolver<Matrix> saEigSolver(size);
  saEigSolver.compute(saA);
  Eigen::Tridiagonalization<Matrix> tridiag;
  tridiag.compute(saA);

  // LU module
  Eigen::PartialPivLU<Matrix> ppLU;
  ppLU.compute(A);
  X = ppLU.solve(B);
  x = ppLU.solve(b);
  Eigen::FullPivLU<Matrix> fpLU;
  fpLU.compute(A);
  X = fpLU.solve(B);
  x = fpLU.solve(b);

  // QR module
  Eigen::HouseholderQR<Matrix> hQR;
  hQR.compute(A);
  X = hQR.solve(B);
  x = hQR.solve(b);
  Eigen::ColPivHouseholderQR<Matrix> cpQR;
  cpQR.compute(A);
  X = cpQR.solve(B);
  x = cpQR.solve(b);
  Eigen::FullPivHouseholderQR<Matrix> fpQR;
  fpQR.compute(A);
  // FIXME X = fpQR.solve(B);
  x = fpQR.solve(b);

  // SVD module
  Eigen::JacobiSVD<Matrix, ComputeFullU | ComputeFullV> jSVD;
  jSVD.compute(A);
}

// A fixed-size Bunch-Kaufman factorization stays off the heap in either triangle and storage order. The upper
// triangle and the row-major lower one give the kernel a row-major matrix, whose 2x2 pivots would update by rows from
// scratch copies; with EIGEN_STACK_ALLOCATION_LIMIT = 0 those copies have no stack to go on. A zero diagonal makes
// the first pivot 2x2, with 18 rows below it.
template <typename Scalar, int UpLo, int Options>
void bunch_kaufman_fixed_no_malloc() {
  using MatrixType = Eigen::Matrix<Scalar, 20, 20, Options>;
  for (bool zero_diagonal : {false, true}) {
    const MatrixType M = MatrixType::Random();
    MatrixType A = M + M.adjoint();
    if (zero_diagonal) A.diagonal().setZero();
    Eigen::BunchKaufman<MatrixType, UpLo> bk;
    bk.compute(A);
    VERIFY_IS_EQUAL(bk.info(), Eigen::Success);
    Eigen::internal::set_is_malloc_allowed(true);
    VERIFY_IS_APPROX(A, bk.reconstructedMatrix());
    Eigen::internal::set_is_malloc_allowed(false);
  }
}

template <typename Scalar>
void selfadjoint_eigensolver_large_fixed_no_malloc() {
  using Matrix = Eigen::Matrix<Scalar, 96, 96>;
  Matrix A = Matrix::Random();
  Matrix saA = A.adjoint() * A;

  Eigen::SelfAdjointEigenSolver<Matrix> solver;
  solver.compute(saA);
  VERIFY_IS_EQUAL(solver.info(), Eigen::Success);
}

// The temporary of a gemv-like product with a strided operand is a static buffer for fixed sizes, also when nothing
// needs aligning (EIGEN_DONT_VECTORIZE, EIGEN_MAX_ALIGN_BYTES=0): the buffer is never null, which would fall back to
// the allocator (here, with the stack limit at 0, the heap).
void gemv_static_buffer() {
  internal::gemv_static_vector_if<double, 4, 4, true> buffer;
  VERIFY(buffer.data() != nullptr);
  const Matrix4d m = Matrix4d::Random();
  Matrix4d r = Matrix4d::Zero();
  r.col(0).noalias() -= m.adjoint().template triangularView<Upper>() * m.row(0).adjoint();
  r.col(0).noalias() -= m.adjoint().template selfadjointView<Upper>() * m.row(0).adjoint();
}

// A rank-2 update and a selfadjoint matrix-vector product with unit-stride operands read them in place: no packing
// buffer is needed, also where the temporaries are heap allocated (EIGEN_NO_ALLOCA) and over-aligned.
template <typename Scalar>
void selfadjoint_direct_operands_no_malloc() {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  Eigen::internal::set_is_malloc_allowed(true);
  Mat m = Mat::Random(9, 9), a = Mat::Random(9, 9);
  Vec u = Vec::Random(9), v = Vec::Random(9), y = Vec::Zero(9);
  Eigen::internal::set_is_malloc_allowed(false);
  m.template selfadjointView<Lower>().rankUpdate(u, v, Scalar(0.5));
  m.template selfadjointView<Upper>().rankUpdate(u, v, Scalar(0.5));
  y.noalias() = a.template selfadjointView<Lower>() * u;
  y.noalias() += a.template selfadjointView<Upper>() * v;
}

// isOrthogonal() compares dynamic vectors without a temporary, also where it scales them by powers of two.
template <typename Scalar>
void is_orthogonal_no_malloc() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vec = Matrix<Scalar, Dynamic, 1>;
  const RealScalar scales[] = {RealScalar(1),
                               RealScalar(std::ldexp(1.0, std::numeric_limits<RealScalar>::max_exponent - 4)),
                               RealScalar(std::ldexp(1.0, std::numeric_limits<RealScalar>::min_exponent + 1))};
  Eigen::internal::set_is_malloc_allowed(true);
  Vec v(3), w(3), a(3), b(3);
  Eigen::internal::set_is_malloc_allowed(false);
  v << Scalar(1), Scalar(3), Scalar(1);
  w << Scalar(3), Scalar(-1), Scalar(0);
  for (RealScalar sv : scales) {
    for (RealScalar sw : scales) {
      a = v * sv;
      b = w * sw;
      VERIFY(a.isOrthogonal(b));
      VERIFY(a.isOrthogonal(b, RealScalar(0)));
      VERIFY(a.isOrthogonal(b.reverse()));
      VERIFY(!a.isOrthogonal(a));
    }
  }
}

void test_zerosized() {
  // default constructors:
  Eigen::MatrixXd A;
  Eigen::VectorXd v;
  // explicit zero-sized:
  Eigen::ArrayXXd A0(0, 0);
  Eigen::ArrayXd v0(0);

  // assigning empty objects to each other:
  A = A0;
  v = v0;
}

template <typename MatrixType>
void test_reference(const MatrixType& m) {
  using Scalar = typename MatrixType::Scalar;
  enum { Flag = MatrixType::IsRowMajor ? Eigen::RowMajor : Eigen::ColMajor };
  enum { TransposeFlag = !MatrixType::IsRowMajor ? Eigen::RowMajor : Eigen::ColMajor };
  Index rows = m.rows(), cols = m.cols();
  using MatrixX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Flag>;
  using MatrixXT = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, TransposeFlag>;
  // Dynamic reference:
  using Ref = Eigen::Ref<const MatrixX>;
  using RefT = Eigen::Ref<const MatrixXT>;

  Ref r1(m);
  Ref r2(m.block(rows / 3, cols / 4, rows / 2, cols / 2));
  RefT r3(m.transpose());
  RefT r4(m.topLeftCorner(rows / 2, cols / 2).transpose());

  VERIFY_RAISES_ASSERT(RefT r5(m));
  VERIFY_RAISES_ASSERT(Ref r6(m.transpose()));
  VERIFY_RAISES_ASSERT(Ref r7(Scalar(2) * m));

  // Copy constructors shall also never malloc
  Ref r8 = r1;
  RefT r9 = r3;

  // Initializing from a compatible Ref shall also never malloc
  Eigen::Ref<const MatrixX, Unaligned, Stride<Dynamic, Dynamic> > r10 = r8, r11 = m;

  // Initializing from an incompatible Ref will malloc:
  using RefAligned = Eigen::Ref<const MatrixX, Aligned>;
  VERIFY_RAISES_ASSERT(RefAligned r12 = r10);
  VERIFY_RAISES_ASSERT(Ref r13 = r10);  // r10 has more dynamic strides
}

EIGEN_DECLARE_TEST(nomalloc) {
  // create some dynamic objects
  Eigen::MatrixXd M1 = MatrixXd::Random(3, 3);
  Ref<const MatrixXd> R1 = 2.0 * M1;  // Ref requires temporary

  // from here on prohibit malloc:
  Eigen::internal::set_is_malloc_allowed(false);

  // check that our operator new is indeed called:
  VERIFY_RAISES_ASSERT(MatrixXd dummy(MatrixXd::Random(3, 3)));
  CALL_SUBTEST_1(nomalloc(Matrix<float, 1, 1>()));
  CALL_SUBTEST_2(nomalloc(Matrix4d()));
  CALL_SUBTEST_3(nomalloc(Matrix<float, 32, 32>()));

  // Check decomposition modules with dynamic matrices that have a known compile-time max size (ctms)
  CALL_SUBTEST_4(ctms_decompositions<float>());
  CALL_SUBTEST_9(selfadjoint_eigensolver_large_fixed_no_malloc<float>());
  CALL_SUBTEST_10(selfadjoint_eigensolver_large_fixed_no_malloc<double>());
  CALL_SUBTEST_14((bunch_kaufman_fixed_no_malloc<double, Upper, ColMajor>()));
  CALL_SUBTEST_14((bunch_kaufman_fixed_no_malloc<double, Lower, RowMajor>()));
  CALL_SUBTEST_14((bunch_kaufman_fixed_no_malloc<std::complex<float>, Upper, ColMajor>()));
  CALL_SUBTEST_14((bunch_kaufman_fixed_no_malloc<std::complex<float>, Lower, ColMajor>()));

  CALL_SUBTEST_5(test_zerosized());
  CALL_SUBTEST_13(gemv_static_buffer());
  CALL_SUBTEST_12(selfadjoint_direct_operands_no_malloc<float>());
  CALL_SUBTEST_12(selfadjoint_direct_operands_no_malloc<double>());
  CALL_SUBTEST_12(selfadjoint_direct_operands_no_malloc<std::complex<float>>());
  CALL_SUBTEST_12(selfadjoint_direct_operands_no_malloc<std::complex<double>>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<float>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<double>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<std::complex<float>>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<std::complex<double>>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<half>());
  CALL_SUBTEST_11(is_orthogonal_no_malloc<bfloat16>());

  CALL_SUBTEST_6(test_reference(Matrix<float, 32, 32>()));
  CALL_SUBTEST_7(test_reference(R1));
  CALL_SUBTEST_8(Ref<MatrixXd> R2 = M1.topRows<2>(); test_reference(R2));

  // freeing is now possible
  Eigen::internal::set_is_malloc_allowed(true);
}
