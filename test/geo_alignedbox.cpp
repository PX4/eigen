// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_RUNTIME_NO_MALLOC

#include "main.h"
#include <Eigen/Geometry>

using namespace std;

// NOTE the following workaround was needed on some 32 bits builds to kill extra precision of x87 registers.
// It seems that it is not needed anymore, but let's keep it here, just in case...

template <typename T>
EIGEN_DONT_INLINE void kill_extra_precision(T& /* x */) {
  // This one worked but triggered a warning:
  /* eigen_assert((void*)(&x) != (void*)0); */
  // An alternative could be:
  /* volatile T tmp = x; */
  /* x = tmp; */
}

template <typename BoxType>
void alignedbox(const BoxType& box) {
  /* this test covers the following files:
     AlignedBox.h
  */
  using Scalar = typename BoxType::Scalar;
  using ScalarTraits = NumTraits<Scalar>;
  using RealScalar = typename ScalarTraits::Real;
  using VectorType = Matrix<Scalar, BoxType::AmbientDimAtCompileTime, 1>;

  const Index dim = box.dim();

  VectorType p0 = VectorType::Random(dim) / Scalar(2);
  VectorType p1 = VectorType::Random(dim) / Scalar(2);
  while (p1 == p0) {
    p1 = VectorType::Random(dim) / Scalar(2);
  }
  RealScalar s1 = internal::random<RealScalar>(0, 1);

  BoxType b0(dim);
  BoxType b1(VectorType::Random(dim), VectorType::Random(dim));
  BoxType b2;

  kill_extra_precision(b1);
  kill_extra_precision(p0);
  kill_extra_precision(p1);

  VERIFY(numext::equal_strict(b0.volume(), Scalar(0)));

  const VectorType aliasMin = VectorType::Ones(dim);
  const VectorType aliasMax = Scalar(2) * aliasMin;
  BoxType aliasBox(aliasMin, aliasMax);
  internal::set_is_malloc_allowed(false);
  aliasBox.translate((aliasBox.min)());
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_EQUAL((aliasBox.min)(), aliasMin + aliasMin);
  VERIFY_IS_EQUAL((aliasBox.max)(), aliasMax + aliasMin);

  aliasBox = BoxType(aliasMin, aliasMax);
  const MatrixBase<VectorType>& baseMin = (aliasBox.min)();
  aliasBox.translate(baseMin);
  VERIFY_IS_EQUAL((aliasBox.min)(), aliasMin + aliasMin);
  VERIFY_IS_EQUAL((aliasBox.max)(), aliasMax + aliasMin);

  aliasBox = BoxType(aliasMin, aliasMax);
  internal::set_is_malloc_allowed(false);
  aliasBox.translate((aliasBox.max)());
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_EQUAL((aliasBox.min)(), aliasMin + aliasMax);
  VERIFY_IS_EQUAL((aliasBox.max)(), aliasMax + aliasMax);

  aliasBox = BoxType(aliasMin, aliasMax);
  internal::set_is_malloc_allowed(false);
  aliasBox.translate(aliasMin);
  internal::set_is_malloc_allowed(true);
  VERIFY_IS_EQUAL((aliasBox.min)(), aliasMin + aliasMin);
  VERIFY_IS_EQUAL((aliasBox.max)(), aliasMax + aliasMin);

  const VectorType varyingMin = VectorType::LinSpaced(dim, Scalar(1), Scalar(dim));
  const VectorType varyingMax = varyingMin + VectorType::Constant(dim, Scalar(2));
  const VectorType reversedMin = varyingMin.reverse();
  aliasBox = BoxType(varyingMin, varyingMax);
  aliasBox.translate((aliasBox.min)().reverse());
  VERIFY_IS_EQUAL((aliasBox.min)(), varyingMin + reversedMin);
  VERIFY_IS_EQUAL((aliasBox.max)(), varyingMax + reversedMin);

  const VectorType combined = varyingMin + varyingMax.reverse();
  aliasBox = BoxType(varyingMin, varyingMax);
  aliasBox.translate((aliasBox.min)() + (aliasBox.max)().reverse());
  VERIFY_IS_EQUAL((aliasBox.min)(), varyingMin + combined);
  VERIFY_IS_EQUAL((aliasBox.max)(), varyingMax + combined);

  aliasBox = BoxType(varyingMin, varyingMax);
  const BoxType translatedBox = aliasBox.translated((aliasBox.min)().reverse());
  VERIFY_IS_EQUAL((translatedBox.min)(), varyingMin + reversedMin);
  VERIFY_IS_EQUAL((translatedBox.max)(), varyingMax + reversedMin);
  VERIFY_IS_EQUAL((aliasBox.min)(), varyingMin);
  VERIFY_IS_EQUAL((aliasBox.max)(), varyingMax);

  b0.extend(p0);
  b0.extend(p1);
  VERIFY(b0.contains(p0 * s1 + (Scalar(1) - s1) * p1));
  VERIFY(b0.contains(b0.center()));
  VERIFY_IS_APPROX(b0.center(), (p0 + p1) / Scalar(2));

  (b2 = b0).extend(b1);
  VERIFY(b2.contains(b0));
  VERIFY(b2.contains(b1));
  VERIFY_IS_APPROX(b2.clamp(b0), b0);

  // intersection
  BoxType box1(VectorType::Random(dim));
  box1.extend(VectorType::Random(dim));
  BoxType box2(VectorType::Random(dim));
  box2.extend(VectorType::Random(dim));

  VERIFY(box1.intersects(box2) == !box1.intersection(box2).isEmpty());

  // alignment -- make sure there is no memory alignment assertion
  BoxType* bp0 = new BoxType(dim);
  BoxType* bp1 = new BoxType(dim);
  bp0->extend(*bp1);
  delete bp0;
  delete bp1;

  // sampling
  for (int i = 0; i < 10; ++i) {
    VectorType r = b0.sample();
    VERIFY(b0.contains(r));
  }
}

template <typename BoxType>
void alignedboxTranslatable(const BoxType& box) {
  using Scalar = typename BoxType::Scalar;
  using VectorType = Matrix<Scalar, BoxType::AmbientDimAtCompileTime, 1>;
  using IsometryTransform = Transform<Scalar, BoxType::AmbientDimAtCompileTime, Isometry>;
  using AffineTransform = Transform<Scalar, BoxType::AmbientDimAtCompileTime, Affine>;

  alignedbox(box);

  const VectorType Ones = VectorType::Ones();
  const VectorType UnitX = VectorType::UnitX();
  const Index dim = box.dim();

  // box((-1, -1, -1), (1, 1, 1))
  BoxType a(-Ones, Ones);

  VERIFY_IS_APPROX(a.sizes(), Ones * Scalar(2));

  BoxType b = a;
  VectorType translate = Ones;
  translate[0] = Scalar(2);
  b.translate(translate);
  // translate by (2, 1, 1) -> box((1, 0, 0), (3, 2, 2))

  VERIFY_IS_APPROX(b.sizes(), Ones * Scalar(2));
  VERIFY_IS_APPROX((b.min)(), UnitX);
  VERIFY_IS_APPROX((b.max)(), Ones * Scalar(2) + UnitX);

  // Test transform

  IsometryTransform tf = IsometryTransform::Identity();
  tf.translation() = -translate;

  BoxType c = b.transformed(tf);
  // translate by (-2, -1, -1) -> box((-1, -1, -1), (1, 1, 1))
  VERIFY_IS_APPROX(c.sizes(), a.sizes());
  VERIFY_IS_APPROX((c.min)(), (a.min)());
  VERIFY_IS_APPROX((c.max)(), (a.max)());

  c.transform(tf);
  // translate by (-2, -1, -1) -> box((-3, -2, -2), (-1, 0, 0))
  VERIFY_IS_APPROX(c.sizes(), a.sizes());
  VERIFY_IS_APPROX((c.min)(), Ones * Scalar(-2) - UnitX);
  VERIFY_IS_APPROX((c.max)(), -UnitX);

  c.transform(Translation<Scalar, BoxType::AmbientDimAtCompileTime>(translate));
  VERIFY_IS_APPROX((c.min)(), -Ones);
  VERIFY_IS_APPROX((c.max)(), Ones);
  c.transform(tf);

  // Scaling

  AffineTransform atf = AffineTransform::Identity();
  atf.scale(Scalar(3));
  c.transform(atf);
  // scale by 3 -> box((-9, -6, -6), (-3, 0, 0))
  VERIFY_IS_APPROX(c.sizes(), Scalar(3) * a.sizes());
  VERIFY_IS_APPROX((c.min)(), Ones * Scalar(-6) - UnitX * Scalar(3));
  VERIFY_IS_APPROX((c.max)(), UnitX * Scalar(-3));

  atf = AffineTransform::Identity();
  atf.scale(Scalar(-3));
  c.transform(atf);
  // scale by -3 -> box((27, 18, 18), (9, 0, 0))
  VERIFY_IS_APPROX(c.sizes(), Scalar(9) * a.sizes());
  VERIFY_IS_APPROX((c.min)(), UnitX * Scalar(9));
  VERIFY_IS_APPROX((c.max)(), Ones * Scalar(18) + UnitX * Scalar(9));

  // Check identity transform within numerical precision.
  BoxType transformedC = c.transformed(IsometryTransform::Identity());
  VERIFY_IS_APPROX(transformedC, c);

  for (size_t i = 0; i < 10; ++i) {
    VectorType minCorner;
    VectorType maxCorner;
    for (Index d = 0; d < dim; ++d) {
      minCorner[d] = internal::random<Scalar>(-10, 10);
      maxCorner[d] = minCorner[d] + internal::random<Scalar>(0, 10);
    }

    c = BoxType(minCorner, maxCorner);

    translate = VectorType::Random();
    c.translate(translate);

    VERIFY_IS_APPROX((c.min)(), minCorner + translate);
    VERIFY_IS_APPROX((c.max)(), maxCorner + translate);
  }
}

template <typename Scalar, typename Rotation>
Rotation rotate2D(Scalar angle) {
  return Rotation2D<Scalar>(angle);
}

template <typename Scalar, typename Rotation>
Rotation rotate2DIntegral(typename NumTraits<Scalar>::NonInteger angle) {
  using NonInteger = typename NumTraits<Scalar>::NonInteger;
  return Rotation2D<NonInteger>(angle).toRotationMatrix().template cast<Scalar>();
}

template <typename Scalar, typename Rotation>
Rotation rotate3DZAxis(Scalar angle) {
  return AngleAxis<Scalar>(angle, Matrix<Scalar, 3, 1>(0, 0, 1));
}

template <typename Scalar, typename Rotation>
Rotation rotate3DZAxisIntegral(typename NumTraits<Scalar>::NonInteger angle) {
  using NonInteger = typename NumTraits<Scalar>::NonInteger;
  return AngleAxis<NonInteger>(angle, Matrix<NonInteger, 3, 1>(0, 0, 1)).toRotationMatrix().template cast<Scalar>();
}

template <typename Scalar, typename Rotation>
Rotation rotate4DZWAxis(Scalar angle) {
  Rotation result = Matrix<Scalar, 4, 4>::Identity();
  result.block(0, 0, 3, 3) = rotate3DZAxis<Scalar, AngleAxisd>(angle).toRotationMatrix();
  return result;
}

template <typename MatrixType>
MatrixType randomRotationMatrix() {
  // algorithm from
  // https://www.isprs-ann-photogramm-remote-sens-spatial-inf-sci.net/III-7/103/2016/isprs-annals-III-7-103-2016.pdf
  const MatrixType rand = MatrixType::Random();
  const MatrixType q = rand.householderQr().householderQ();
  const JacobiSVD<MatrixType, ComputeFullU | ComputeFullV> svd(q);
  const typename MatrixType::Scalar det = (svd.matrixU() * svd.matrixV().transpose()).determinant();
  MatrixType diag = rand.Identity();
  diag(MatrixType::RowsAtCompileTime - 1, MatrixType::ColsAtCompileTime - 1) = det;
  const MatrixType rotation = svd.matrixU() * diag * svd.matrixV().transpose();
  return rotation;
}

template <typename Scalar, int Dim>
Matrix<Scalar, Dim, (1 << Dim)> boxGetCorners(const Matrix<Scalar, Dim, 1>& min_, const Matrix<Scalar, Dim, 1>& max_) {
  Matrix<Scalar, Dim, (1 << Dim)> result;
  for (Index i = 0; i < (1 << Dim); ++i) {
    for (Index j = 0; j < Dim; ++j) result(j, i) = (i & (Index(1) << j)) ? min_(j) : max_(j);
  }
  return result;
}

template <typename BoxType, typename Rotation>
void alignedboxRotatable(const BoxType& box,
                         Rotation (*rotate)(typename NumTraits<typename BoxType::Scalar>::NonInteger /*_angle*/)) {
  alignedboxTranslatable(box);

  using Scalar = typename BoxType::Scalar;
  using NonInteger = typename NumTraits<Scalar>::NonInteger;
  using VectorType = Matrix<Scalar, BoxType::AmbientDimAtCompileTime, 1>;
  using IsometryTransform = Transform<Scalar, BoxType::AmbientDimAtCompileTime, Isometry>;
  using AffineTransform = Transform<Scalar, BoxType::AmbientDimAtCompileTime, Affine>;

  const VectorType Zero = VectorType::Zero();
  const VectorType Ones = VectorType::Ones();
  const VectorType UnitX = VectorType::UnitX();
  const VectorType UnitY = VectorType::UnitY();
  // this is vector (0, 0, -1, -1, -1, ...), i.e. with zeros at first and second dimensions
  const VectorType UnitZ = Ones - UnitX - UnitY;

  // in this kind of comments the 3D case values will be illustrated
  // box((-1, -1, -1), (1, 1, 1))
  BoxType a(-Ones, Ones);

  // to allow templating this test for both 2D and 3D cases, we always set all
  // but the first coordinate to the same value; so basically 3D case works as
  // if you were looking at the scene from top

  VectorType minPoint = -2 * Ones;
  minPoint[0] = -3;
  VectorType maxPoint = Zero;
  maxPoint[0] = -1;
  BoxType c(minPoint, maxPoint);
  // box((-3, -2, -2), (-1, 0, 0))

  IsometryTransform tf2 = IsometryTransform::Identity();
  // The following statement must be separate from the rotate call below,
  // otherwise precision problems arise.
  Rotation rot = rotate(NonInteger(EIGEN_PI));
  tf2.rotate(rot);

  c.transform(tf2);
  // rotate by 180 deg around origin -> box((1, 0, -2), (3, 2, 0))

  VERIFY_IS_APPROX(c.sizes(), a.sizes());
  VERIFY_IS_APPROX((c.min)(), UnitX - UnitZ * Scalar(2));
  VERIFY_IS_APPROX((c.max)(), UnitX * Scalar(3) + UnitY * Scalar(2));

  rot = rotate(NonInteger(EIGEN_PI / 2));
  tf2.setIdentity();
  tf2.rotate(rot);

  c.transform(tf2);
  // rotate by 90 deg around origin ->  box((-2, 1, -2), (0, 3, 0))

  VERIFY_IS_APPROX(c.sizes(), a.sizes());
  VERIFY_IS_APPROX((c.min)(), Ones * Scalar(-2) + UnitY * Scalar(3));
  VERIFY_IS_APPROX((c.max)(), UnitY * Scalar(3));

  // box((-1, -1, -1), (1, 1, 1))
  AffineTransform atf = AffineTransform::Identity();
  atf.linearExt()(0, 1) = Scalar(1);
  c = BoxType(-Ones, Ones);
  c.transform(atf);
  // 45 deg shear in x direction -> box((-2, -1, -1), (2, 1, 1))

  VERIFY_IS_APPROX(c.sizes(), Ones * Scalar(2) + UnitX * Scalar(2));
  VERIFY_IS_APPROX((c.min)(), -Ones - UnitX);
  VERIFY_IS_APPROX((c.max)(), Ones + UnitX);
}

template <typename BoxType, typename Rotation>
void alignedboxNonIntegralRotatable(
    const BoxType& box, Rotation (*rotate)(typename NumTraits<typename BoxType::Scalar>::NonInteger /*_angle*/)) {
  alignedboxRotatable(box, rotate);

  using Scalar = typename BoxType::Scalar;
  using NonInteger = typename NumTraits<Scalar>::NonInteger;
  enum { Dim = BoxType::AmbientDimAtCompileTime };
  using VectorType = Matrix<Scalar, Dim, 1>;
  using CornersType = Matrix<Scalar, Dim, (1 << Dim)>;
  using IsometryTransform = Transform<Scalar, Dim, Isometry>;
  using AffineTransform = Transform<Scalar, Dim, Affine>;

  const Index dim = box.dim();
  const VectorType Zero = VectorType::Zero();
  const VectorType Ones = VectorType::Ones();

  VectorType minPoint = -2 * Ones;
  minPoint[1] = 1;
  VectorType maxPoint = Zero;
  maxPoint[1] = 3;
  BoxType c(minPoint, maxPoint);
  // ((-2, 1, -2), (0, 3, 0))

  VectorType cornerBL = (c.min)();
  VectorType cornerTR = (c.max)();
  VectorType cornerBR = (c.min)();
  cornerBR[0] = cornerTR[0];
  VectorType cornerTL = (c.max)();
  cornerTL[0] = cornerBL[0];

  NonInteger angle = NonInteger(EIGEN_PI / 3);
  Rotation rot = rotate(angle);
  IsometryTransform tf2;
  tf2.setIdentity();
  tf2.rotate(rot);

  c.transform(tf2);
  // rotate by 60 deg ->  box((-3.59, -1.23, -2), (-0.86, 1.5, 0))

  cornerBL = tf2 * cornerBL;
  cornerBR = tf2 * cornerBR;
  cornerTL = tf2 * cornerTL;
  cornerTR = tf2 * cornerTR;

  VectorType minCorner = Ones * Scalar(-2);
  VectorType maxCorner = Zero;
  minCorner[0] = (min)((min)(cornerBL[0], cornerBR[0]), (min)(cornerTL[0], cornerTR[0]));
  maxCorner[0] = (max)((max)(cornerBL[0], cornerBR[0]), (max)(cornerTL[0], cornerTR[0]));
  minCorner[1] = (min)((min)(cornerBL[1], cornerBR[1]), (min)(cornerTL[1], cornerTR[1]));
  maxCorner[1] = (max)((max)(cornerBL[1], cornerBR[1]), (max)(cornerTL[1], cornerTR[1]));

  for (Index d = 2; d < dim; ++d) VERIFY_IS_APPROX(c.sizes()[d], Scalar(2));

  VERIFY_IS_APPROX((c.min)(), minCorner);
  VERIFY_IS_APPROX((c.max)(), maxCorner);

  VectorType minCornerValue = Ones * Scalar(-2);
  VectorType maxCornerValue = Zero;
  minCornerValue[0] = Scalar(Scalar(-sqrt(2 * 2 + 3 * 3)) * Scalar(cos(Scalar(atan(2.0 / 3.0)) - angle / 2)));
  minCornerValue[1] = Scalar(Scalar(-sqrt(1 * 1 + 2 * 2)) * Scalar(sin(Scalar(atan(2.0 / 1.0)) - angle / 2)));
  maxCornerValue[0] = Scalar(-sin(angle));
  maxCornerValue[1] = Scalar(3 * cos(angle));
  VERIFY_IS_APPROX((c.min)(), minCornerValue);
  VERIFY_IS_APPROX((c.max)(), maxCornerValue);

  // randomized test - translate and rotate the box and compare to a box made of transformed vertices
  for (size_t i = 0; i < 10; ++i) {
    for (Index d = 0; d < dim; ++d) {
      minCorner[d] = internal::random<Scalar>(-10, 10);
      maxCorner[d] = minCorner[d] + internal::random<Scalar>(0, 10);
    }

    c = BoxType(minCorner, maxCorner);

    CornersType corners = boxGetCorners(minCorner, maxCorner);

    typename AffineTransform::LinearMatrixType rotation =
        randomRotationMatrix<typename AffineTransform::LinearMatrixType>();

    tf2.setIdentity();
    tf2.rotate(rotation);
    tf2.translate(VectorType::Random());

    c.transform(tf2);
    corners = tf2 * corners;

    minCorner = corners.rowwise().minCoeff();
    maxCorner = corners.rowwise().maxCoeff();

    VERIFY_IS_APPROX((c.min)(), minCorner);
    VERIFY_IS_APPROX((c.max)(), maxCorner);
  }

  // randomized test - transform the box with a random affine matrix and compare to a box made of transformed vertices
  for (size_t i = 0; i < 10; ++i) {
    for (Index d = 0; d < dim; ++d) {
      minCorner[d] = internal::random<Scalar>(-10, 10);
      maxCorner[d] = minCorner[d] + internal::random<Scalar>(0, 10);
    }

    c = BoxType(minCorner, maxCorner);

    CornersType corners = boxGetCorners(minCorner, maxCorner);

    AffineTransform atf = AffineTransform::Identity();
    atf.linearExt() = AffineTransform::LinearPart::Random();
    atf.translate(VectorType::Random());

    c.transform(atf);
    corners = atf * corners;

    minCorner = corners.rowwise().minCoeff();
    maxCorner = corners.rowwise().maxCoeff();

    VERIFY_IS_APPROX((c.min)(), minCorner);
    VERIFY_IS_APPROX((c.max)(), maxCorner);
  }
}

template <typename BoxType>
void alignedboxCastTests(const BoxType& box) {
  // casting
  using Scalar = typename BoxType::Scalar;
  using VectorType = Matrix<Scalar, BoxType::AmbientDimAtCompileTime, 1>;

  const Index dim = box.dim();

  VectorType p0 = VectorType::Random(dim);
  VectorType p1 = VectorType::Random(dim);

  BoxType b0(dim);

  VERIFY(numext::equal_strict(b0.volume(), Scalar(0)));

  b0.extend(p0);
  b0.extend(p1);

  const int Dim = BoxType::AmbientDimAtCompileTime;
  using OtherScalar = typename GetDifferentType<Scalar>::type;
  AlignedBox<OtherScalar, Dim> hp1f = b0.template cast<OtherScalar>();
  VERIFY_IS_APPROX(hp1f.template cast<Scalar>(), b0);
  AlignedBox<Scalar, Dim> hp1d = b0.template cast<Scalar>();
  VERIFY_IS_APPROX(hp1d.template cast<Scalar>(), b0);
}

// Casting keeps an empty box empty, also when the extreme values are not representable in the target type.
template <typename To, typename From>
void alignedboxEmptyCastTo(Index dim) {
  const From empty(dim);
  const To converted(empty);
  VERIFY(converted.isEmpty());
}

template <int Dim>
void alignedboxEmptyCast(Index dim) {
  using Boxf = AlignedBox<float, Dim>;
  using Boxd = AlignedBox<double, Dim>;
  using Boxi = AlignedBox<int, Dim>;
  alignedboxEmptyCastTo<Boxf, Boxd>(dim);
  alignedboxEmptyCastTo<Boxd, Boxf>(dim);
  alignedboxEmptyCastTo<Boxi, Boxf>(dim);
  alignedboxEmptyCastTo<Boxi, Boxd>(dim);
  alignedboxEmptyCastTo<Boxf, Boxi>(dim);
  alignedboxEmptyCastTo<Boxd, Boxi>(dim);
}

// A default-constructed box is empty (min = highest, max = lowest) and must stay empty, with its corners untouched,
// under translation and transformation. The other methods either keep an empty box empty or are documented as
// undefined for it.
template <typename BoxType>
void alignedboxEmpty(const BoxType& box) {
  using Scalar = typename BoxType::Scalar;
  using VectorType = Matrix<Scalar, BoxType::AmbientDimAtCompileTime, 1>;
  const int Dim = BoxType::AmbientDimAtCompileTime;
  const Index dim = box.dim();

  const BoxType empty(dim);
  VERIFY(empty.isEmpty());
  VERIFY_IS_EQUAL((empty.min)(), VectorType::Constant(dim, NumTraits<Scalar>::highest()).eval());
  VERIFY_IS_EQUAL((empty.max)(), VectorType::Constant(dim, NumTraits<Scalar>::lowest()).eval());

  auto verify_still_empty = [&](const BoxType& b) {
    VERIFY(b.isEmpty());
    VERIFY_IS_EQUAL((b.min)(), (empty.min)());
    VERIFY_IS_EQUAL((b.max)(), (empty.max)());
  };

  // Translation by a nonzero vector in either direction (integers would overflow at the extremes).
  for (int sign = -1; sign <= 1; sign += 2) {
    const VectorType t = VectorType::Constant(dim, Scalar(sign));
    BoxType b = empty;
    b.translate(t);
    verify_still_empty(b);
    verify_still_empty(empty.translated(t));
    b = empty;
    b.transform(Translation<Scalar, Dim>(t));
    verify_still_empty(b);
  }

  // Affine transforms: the identity, a translation-only transform, and a transform with zero and nonzero entries.
  Transform<Scalar, Dim, Affine> identity = Transform<Scalar, Dim, Affine>::Identity();
  Transform<Scalar, Dim, Affine> general = Transform<Scalar, Dim, Affine>::Identity();
  general.linear().setIdentity();
  general.linear().coeffRef(0, dim - 1) = Scalar(2);
  general.translation() = VectorType::Constant(dim, Scalar(1));
  Transform<Scalar, Dim, Isometry> isometry = Transform<Scalar, Dim, Isometry>::Identity();
  isometry.translation() = VectorType::Constant(dim, Scalar(1));
  BoxType b = empty;
  b.transform(identity);
  verify_still_empty(b);
  verify_still_empty(empty.transformed(identity));
  verify_still_empty(empty.transformed(general));
  verify_still_empty(empty.transformed(isometry));

  // A box that is empty in some dimensions only (min > max there) counts as empty: it is left unchanged by translate()
  // and transform(), and cast() turns it into the canonical empty box.
  if (dim >= 2) {
    BoxType partial(VectorType::Zero(dim), VectorType::Ones(dim));
    (partial.min)()[0] = Scalar(5);
    VERIFY(partial.isEmpty());
    const BoxType original = partial;
    partial.translate((partial.min)());
    VERIFY_IS_EQUAL((partial.min)(), (original.min)());
    VERIFY_IS_EQUAL((partial.max)(), (original.max)());
    partial.translate((partial.min)().reverse());
    VERIFY_IS_EQUAL((partial.min)(), (original.min)());
    VERIFY_IS_EQUAL((partial.max)(), (original.max)());
    partial.translate(VectorType::Constant(dim, Scalar(1)));
    VERIFY_IS_EQUAL((partial.min)(), (original.min)());
    VERIFY_IS_EQUAL((partial.max)(), (original.max)());
    partial.transform(general);
    VERIFY_IS_EQUAL((partial.min)(), (original.min)());
    VERIFY_IS_EQUAL((partial.max)(), (original.max)());
    using Other = typename std::conditional<std::is_same<Scalar, double>::value, float, double>::type;
    const AlignedBox<Other, Dim> converted(original);
    VERIFY(converted.isEmpty());
    using OtherVector = Matrix<Other, Dim, 1>;
    VERIFY_IS_EQUAL((converted.min)(), OtherVector::Constant(dim, NumTraits<Other>::highest()).eval());
    VERIFY_IS_EQUAL((converted.max)(), OtherVector::Constant(dim, NumTraits<Other>::lowest()).eval());
  }

  // Methods that are well defined on an empty box.
  VERIFY_IS_EQUAL(empty.volume(), Scalar(0));
  VERIFY_IS_EQUAL(empty.center(), VectorType::Zero(dim).eval());
  verify_still_empty(empty.intersection(empty));
  verify_still_empty(BoxType(empty).clamp(empty));
  verify_still_empty(empty.merged(empty));
  const VectorType p = VectorType::Constant(dim, Scalar(3));
  BoxType single = empty;
  single.extend(p);
  VERIFY(!single.isEmpty());
  VERIFY_IS_EQUAL((single.min)(), p);
  VERIFY_IS_EQUAL((single.max)(), p);
  BoxType unchanged = single;
  unchanged.extend(empty);
  VERIFY_IS_EQUAL((unchanged.min)(), p);
  VERIFY_IS_EQUAL((unchanged.max)(), p);
  VERIFY(single.intersection(empty).isEmpty());
  VERIFY(!empty.intersects(single) && !single.intersects(empty));
  VERIFY(!empty.contains(p));
}

void specificTest1() {
  Vector2f m;
  m << -1.0f, -2.0f;
  Vector2f M;
  M << 1.0f, 5.0f;

  using BoxType = AlignedBox2f;
  BoxType box(m, M);

  Vector2f sides = M - m;
  VERIFY_IS_APPROX(sides, box.sizes());
  VERIFY_IS_APPROX(sides[1], box.sizes()[1]);
  VERIFY_IS_APPROX(sides[1], box.sizes().maxCoeff());
  VERIFY_IS_APPROX(sides[0], box.sizes().minCoeff());

  VERIFY_IS_APPROX(14.0f, box.volume());
  VERIFY_IS_APPROX(53.0f, box.diagonal().squaredNorm());
  VERIFY_IS_APPROX(std::sqrt(53.0f), box.diagonal().norm());

  VERIFY_IS_APPROX(m, box.corner(BoxType::BottomLeft));
  VERIFY_IS_APPROX(M, box.corner(BoxType::TopRight));
  Vector2f bottomRight;
  bottomRight << M[0], m[1];
  Vector2f topLeft;
  topLeft << m[0], M[1];
  VERIFY_IS_APPROX(bottomRight, box.corner(BoxType::BottomRight));
  VERIFY_IS_APPROX(topLeft, box.corner(BoxType::TopLeft));
}

void specificTest2() {
  Vector3i m;
  m << -1, -2, 0;
  Vector3i M;
  M << 1, 5, 3;

  using BoxType = AlignedBox3i;
  BoxType box(m, M);

  Vector3i sides = M - m;
  VERIFY_IS_APPROX(sides, box.sizes());
  VERIFY_IS_APPROX(sides[1], box.sizes()[1]);
  VERIFY_IS_APPROX(sides[1], box.sizes().maxCoeff());
  VERIFY_IS_APPROX(sides[0], box.sizes().minCoeff());

  VERIFY_IS_APPROX(42, box.volume());
  VERIFY_IS_APPROX(62, box.diagonal().squaredNorm());

  VERIFY_IS_APPROX(m, box.corner(BoxType::BottomLeftFloor));
  VERIFY_IS_APPROX(M, box.corner(BoxType::TopRightCeil));
  Vector3i bottomRightFloor;
  bottomRightFloor << M[0], m[1], m[2];
  Vector3i topLeftFloor;
  topLeftFloor << m[0], M[1], m[2];
  VERIFY_IS_APPROX(bottomRightFloor, box.corner(BoxType::BottomRightFloor));
  VERIFY_IS_APPROX(topLeftFloor, box.corner(BoxType::TopLeftFloor));

  AlignedBox<int, Dynamic> dynBox(m, M);
  VERIFY_IS_EQUAL(VectorXi(bottomRightFloor), dynBox.corner(AlignedBox<int, Dynamic>::BottomRightFloor));
}

EIGEN_DECLARE_TEST(geo_alignedbox) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1((alignedboxNonIntegralRotatable<AlignedBox2f, Rotation2Df>(AlignedBox2f(), &rotate2D)));
    CALL_SUBTEST_2(alignedboxCastTests(AlignedBox2f()));

    CALL_SUBTEST_3((alignedboxNonIntegralRotatable<AlignedBox3f, AngleAxisf>(AlignedBox3f(), &rotate3DZAxis)));
    CALL_SUBTEST_4(alignedboxCastTests(AlignedBox3f()));

    CALL_SUBTEST_5((alignedboxNonIntegralRotatable<AlignedBox4d, Matrix4d>(AlignedBox4d(), &rotate4DZWAxis)));
    CALL_SUBTEST_6(alignedboxCastTests(AlignedBox4d()));

    CALL_SUBTEST_7(alignedboxTranslatable(AlignedBox1d()));
    CALL_SUBTEST_8(alignedboxCastTests(AlignedBox1d()));

    CALL_SUBTEST_9(alignedboxTranslatable(AlignedBox1i()));
    CALL_SUBTEST_10((alignedboxRotatable<AlignedBox2i, Matrix2i>(AlignedBox2i(), &rotate2DIntegral<int, Matrix2i>)));
    CALL_SUBTEST_11(
        (alignedboxRotatable<AlignedBox3i, Matrix3i>(AlignedBox3i(), &rotate3DZAxisIntegral<int, Matrix3i>)));

    CALL_SUBTEST_14(alignedbox(AlignedBox<double, Dynamic>(4)));
  }
  CALL_SUBTEST_12(alignedboxEmpty(AlignedBox3i()));
  CALL_SUBTEST_12(alignedboxEmpty(AlignedBox1i()));
  CALL_SUBTEST_12(alignedboxEmpty(AlignedBox3f()));
  CALL_SUBTEST_12(alignedboxEmpty(AlignedBox2d()));
  CALL_SUBTEST_12(alignedboxEmptyCast<3>(3));
  CALL_SUBTEST_12(alignedboxEmptyCast<Dynamic>(4));
  CALL_SUBTEST_12(specificTest1());
  CALL_SUBTEST_13(specificTest2());
}
