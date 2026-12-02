// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
// Copyright (C) 2008-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2011 Jitse Niesen <jitse@maths.leeds.ac.uk>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_PRODUCTEVALUATORS_H
#define EIGEN_PRODUCTEVALUATORS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

// C4804: unsafe use of type 'bool' in operation. Unavoidable in generic code
// instantiated with bool scalars (e.g. += and * on bool).
#if EIGEN_COMP_MSVC
#pragma warning(push)
#pragma warning(disable : 4804)
#endif

namespace Eigen {

namespace internal {

/** \internal
 * Evaluator of a product expression.
 * Since products require special treatments to handle all possible cases,
 * we simply defer the evaluation logic to a product_evaluator class
 * which offers more partial specialization possibilities.
 *
 * \sa class product_evaluator
 */
template <typename Lhs, typename Rhs, int Options>
struct evaluator<Product<Lhs, Rhs, Options>> : public product_evaluator<Product<Lhs, Rhs, Options>> {
  using XprType = Product<Lhs, Rhs, Options>;
  using Base = product_evaluator<XprType>;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit evaluator(const XprType& xpr) : Base(xpr) {}
};

// A scalar factor cannot be folded into a unit diagonal or a permutation.
template <typename Lhs, typename Shape = typename evaluator_traits<Lhs>::Shape>
struct product_can_fold_scalar
    : bool_constant<std::is_same<Shape, DenseShape>::value || std::is_same<Shape, SparseShape>::value ||
                    std::is_same<Shape, DiagonalShape>::value || std::is_same<Shape, SelfAdjointShape>::value> {};

template <typename Lhs>
struct product_can_fold_scalar<Lhs, TriangularShape> : bool_constant<(int(Lhs::Mode) & int(UnitDiag)) == 0> {};

template <typename Lhs, typename Rhs, typename LhsShape = typename evaluator_traits<Lhs>::Shape,
          typename RhsShape = typename evaluator_traits<Rhs>::Shape>
struct product_can_scale_unit_triangle : std::false_type {};

// The kernel must accept a commuting outer scale without combining it with extracted operand factors.
template <typename Lhs, typename Rhs>
struct product_can_scale_unit_triangle<Lhs, Rhs, TriangularShape, DenseShape>
    : bool_constant<
          (int(Lhs::Mode) & int(UnitDiag)) != 0 && std::is_same<typename Lhs::Scalar, typename Rhs::Scalar>::value &&
          (std::is_floating_point<typename Lhs::Scalar>::value ||
           (std::is_same<typename Lhs::Scalar, std::complex<typename NumTraits<typename Lhs::Scalar>::Real>>::value &&
            std::is_floating_point<typename NumTraits<typename Lhs::Scalar>::Real>::value)) &&
          !blas_traits<typename Lhs::MatrixType>::HasScalarFactor && !blas_traits<Rhs>::HasScalarFactor> {};

template <typename Lhs, typename Rhs>
struct product_can_scale_unit_triangle<Lhs, Rhs, TriangularShape, DiagonalShape>
    : product_can_scale_unit_triangle<Lhs, Rhs, TriangularShape, DenseShape> {};

// Folding s into a structured lhs forms s * lhs, which those views define only for their own Scalar.
template <typename Factor, typename Lhs, typename Shape = typename evaluator_traits<Lhs>::Shape>
struct product_can_fold_scalar_factor : product_can_fold_scalar<Lhs, Shape> {};

template <typename Factor, typename Lhs>
struct product_can_fold_scalar_factor<Factor, Lhs, TriangularShape>
    : bool_constant<product_can_fold_scalar<Lhs>::value && std::is_convertible<Factor, typename Lhs::Scalar>::value> {};

template <typename Factor, typename Lhs>
struct product_can_fold_scalar_factor<Factor, Lhs, SelfAdjointShape>
    : bool_constant<product_can_fold_scalar<Lhs>::value && std::is_convertible<Factor, typename Lhs::Scalar>::value> {};

// The lazy selfadjoint/diagonal evaluator would conjugate a folded complex factor.
template <typename Factor, typename Lhs, typename Rhs>
struct product_evaluator_can_fold_scalar
    : bool_constant<product_can_fold_scalar_factor<Factor, Lhs>::value &&
                    !(std::is_same<typename evaluator_traits<Lhs>::Shape, SelfAdjointShape>::value &&
                      std::is_same<typename evaluator_traits<Rhs>::Shape, DiagonalShape>::value)> {};

template <typename Xpr, bool Fold = product_evaluator_can_fold_scalar<typename Xpr::Lhs::Scalar, typename Xpr::Rhs::Lhs,
                                                                      typename Xpr::Rhs::Rhs>::value>
struct scaled_product_evaluator_type {
  // The assignment kernel extracts selfadjoint factors; materializing also protects nested aliases.
  using type =
      std::conditional_t<product_can_fold_scalar_factor<typename Xpr::Lhs::Scalar, typename Xpr::Rhs::Lhs>::value,
                         evaluator<EvalToTemp<Xpr>>, binary_evaluator<Xpr>>;
};

template <typename Xpr>
struct scaled_product_evaluator_type<Xpr, true> {
  using type =
      evaluator<remove_all_t<decltype((std::declval<Xpr>().lhs().functor().m_other * std::declval<Xpr>().rhs().lhs()) *
                                      std::declval<Xpr>().rhs().rhs())>>;
};

// Catch "scalar * ( A * B )" and transform it to "(scalar*A) * B"
// TODO: we should apply that rule only if that's really helpful
template <typename Lhs, typename Rhs, typename Scalar1, typename Scalar2, typename Plain1>
struct evaluator_assume_aliasing<CwiseBinaryOp<internal::scalar_product_op<Scalar1, Scalar2>,
                                               const CwiseNullaryOp<internal::scalar_constant_op<Scalar1>, Plain1>,
                                               const Product<Lhs, Rhs, DefaultProduct>>> : std::true_type {};
template <typename Lhs, typename Rhs, typename Scalar1, typename Scalar2, typename Plain1>
struct evaluator<CwiseBinaryOp<internal::scalar_product_op<Scalar1, Scalar2>,
                               const CwiseNullaryOp<internal::scalar_constant_op<Scalar1>, Plain1>,
                               const Product<Lhs, Rhs, DefaultProduct>>>
    : scaled_product_evaluator_type<CwiseBinaryOp<internal::scalar_product_op<Scalar1, Scalar2>,
                                                  const CwiseNullaryOp<internal::scalar_constant_op<Scalar1>, Plain1>,
                                                  const Product<Lhs, Rhs, DefaultProduct>>>::type {
  using XprType = CwiseBinaryOp<internal::scalar_product_op<Scalar1, Scalar2>,
                                const CwiseNullaryOp<internal::scalar_constant_op<Scalar1>, Plain1>,
                                const Product<Lhs, Rhs, DefaultProduct>>;
  using Base = typename scaled_product_evaluator_type<XprType>::type;

  template <bool Fold = product_evaluator_can_fold_scalar<Scalar1, Lhs, Rhs>::value, std::enable_if_t<Fold, int> = 0>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit evaluator(const XprType& xpr)
      : Base(xpr.lhs().functor().m_other * xpr.rhs().lhs() * xpr.rhs().rhs()) {}

  template <bool Fold = product_evaluator_can_fold_scalar<Scalar1, Lhs, Rhs>::value, std::enable_if_t<!Fold, int> = 0>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit evaluator(const XprType& xpr) : Base(xpr) {}
};

template <typename Lhs, typename Rhs, int DiagIndex>
struct evaluator<Diagonal<const Product<Lhs, Rhs, DefaultProduct>, DiagIndex>>
    : public evaluator<Diagonal<const Product<Lhs, Rhs, LazyProduct>, DiagIndex>> {
  using XprType = Diagonal<const Product<Lhs, Rhs, DefaultProduct>, DiagIndex>;
  using Base = evaluator<Diagonal<const Product<Lhs, Rhs, LazyProduct>, DiagIndex>>;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit evaluator(const XprType& xpr)
      : Base(Diagonal<const Product<Lhs, Rhs, LazyProduct>, DiagIndex>(
            Product<Lhs, Rhs, LazyProduct>(xpr.nestedExpression().lhs(), xpr.nestedExpression().rhs()), xpr.index())) {}
};

// Helper class to perform a matrix product with the destination at hand.
// Depending on the sizes of the factors, there are different evaluation strategies
// as controlled by internal::product_type.
template <typename Lhs, typename Rhs, typename LhsShape = typename evaluator_traits<Lhs>::Shape,
          typename RhsShape = typename evaluator_traits<Rhs>::Shape,
          int ProductType = internal::product_type<Lhs, Rhs>::value>
struct generic_product_impl;

template <typename Lhs, typename Rhs>
struct evaluator_assume_aliasing<Product<Lhs, Rhs, DefaultProduct>> : std::true_type {};

// This is the default evaluator implementation for products:
// It creates a temporary and call generic_product_impl
template <typename Lhs, typename Rhs, int Options, int ProductTag, typename LhsShape, typename RhsShape>
struct product_evaluator<Product<Lhs, Rhs, Options>, ProductTag, LhsShape, RhsShape>
    : public evaluator<typename Product<Lhs, Rhs, Options>::PlainObject> {
  using XprType = Product<Lhs, Rhs, Options>;
  using PlainObject = typename XprType::PlainObject;
  using Base = evaluator<PlainObject>;
  enum { Flags = Base::Flags | EvalBeforeNestingBit };

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit product_evaluator(const XprType& xpr)
      : m_result(xpr.rows(), xpr.cols()) {
    internal::construct_at<Base>(this, m_result);

    // FIXME shall we handle nested_eval here?,
    // if so, then we must take care at removing the call to nested_eval in the specializations (e.g., in
    // permutation_matrix_product, transposition_matrix_product, etc.)
    //     typedef typename internal::nested_eval<Lhs,Rhs::ColsAtCompileTime>::type LhsNested;
    //     typedef typename internal::nested_eval<Rhs,Lhs::RowsAtCompileTime>::type RhsNested;
    //     typedef internal::remove_all_t<LhsNested> LhsNestedCleaned;
    //     typedef internal::remove_all_t<RhsNested> RhsNestedCleaned;
    //
    //     const LhsNested lhs(xpr.lhs());
    //     const RhsNested rhs(xpr.rhs());
    //
    //     generic_product_impl<LhsNestedCleaned, RhsNestedCleaned>::evalTo(m_result, lhs, rhs);

    generic_product_impl<Lhs, Rhs, LhsShape, RhsShape, ProductTag>::evalTo(m_result, xpr.lhs(), xpr.rhs());
  }

 protected:
  PlainObject m_result;
};

// The following three shortcuts are enabled only if the scalar types match exactly.
// TODO: we could enable them for different scalar types when the product is not vectorized.

// Dense = Product
template <typename DstXprType, typename Lhs, typename Rhs, int Options, typename Scalar>
struct Assignment<DstXprType, Product<Lhs, Rhs, Options>, internal::assign_op<Scalar, Scalar>, Dense2Dense,
                  std::enable_if_t<(Options == DefaultProduct || Options == AliasFreeProduct)>> {
  using SrcXprType = Product<Lhs, Rhs, Options>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstXprType& dst, const SrcXprType& src,
                                                        const internal::assign_op<Scalar, Scalar>& func) {
    resize_if_allowed(dst, src, func);
    // FIXME shall we handle nested_eval here?
    generic_product_impl<Lhs, Rhs>::evalTo(dst, src.lhs(), src.rhs());
  }
};

// Dense += Product
template <typename DstXprType, typename Lhs, typename Rhs, int Options, typename Scalar>
struct Assignment<DstXprType, Product<Lhs, Rhs, Options>, internal::add_assign_op<Scalar, Scalar>, Dense2Dense,
                  std::enable_if_t<(Options == DefaultProduct || Options == AliasFreeProduct)>> {
  using SrcXprType = Product<Lhs, Rhs, Options>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstXprType& dst, const SrcXprType& src,
                                                        const internal::add_assign_op<Scalar, Scalar>&) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(dst, src);
    // FIXME shall we handle nested_eval here?
    generic_product_impl<Lhs, Rhs>::addTo(dst, src.lhs(), src.rhs());
  }
};

// Dense -= Product
template <typename DstXprType, typename Lhs, typename Rhs, int Options, typename Scalar>
struct Assignment<DstXprType, Product<Lhs, Rhs, Options>, internal::sub_assign_op<Scalar, Scalar>, Dense2Dense,
                  std::enable_if_t<(Options == DefaultProduct || Options == AliasFreeProduct)>> {
  using SrcXprType = Product<Lhs, Rhs, Options>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstXprType& dst, const SrcXprType& src,
                                                        const internal::sub_assign_op<Scalar, Scalar>&) {
    EIGEN_INTERNAL_ASSERT_SAME_SHAPE(dst, src);
    // FIXME shall we handle nested_eval here?
    generic_product_impl<Lhs, Rhs>::subTo(dst, src.lhs(), src.rhs());
  }
};

// Dense ?= scalar * Product
// TODO: we should apply that rule if that's really helpful
// for instance, this is not good for inner products
template <typename DstXprType, typename Lhs, typename Rhs, typename AssignFunc, typename Scalar, typename ScalarBis,
          typename Plain>
struct Assignment<DstXprType,
                  CwiseBinaryOp<internal::scalar_product_op<ScalarBis, Scalar>,
                                const CwiseNullaryOp<internal::scalar_constant_op<ScalarBis>, Plain>,
                                const Product<Lhs, Rhs, DefaultProduct>>,
                  AssignFunc, Dense2Dense, std::enable_if_t<product_can_fold_scalar_factor<ScalarBis, Lhs>::value>> {
  using SrcXprType = CwiseBinaryOp<internal::scalar_product_op<ScalarBis, Scalar>,
                                   const CwiseNullaryOp<internal::scalar_constant_op<ScalarBis>, Plain>,
                                   const Product<Lhs, Rhs, DefaultProduct>>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstXprType& dst, const SrcXprType& src,
                                                        const AssignFunc& func) {
    call_assignment_no_alias(dst, (src.lhs().functor().m_other * src.rhs().lhs()) * src.rhs().rhs(), func);
  }
};

// Follow BLAS zero-scale semantics: clear overwrites, but leave compound updates unchanged without reading operands.
template <typename Dst, typename Lhs, typename Rhs, typename Func, typename Scalar, typename Scale, typename Plain>
struct Assignment<
    Dst,
    CwiseBinaryOp<scalar_product_op<Scale, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scale>, Plain>,
                  const Product<Lhs, Rhs, DefaultProduct>>,
    Func, Dense2Dense,
    std::enable_if_t<
        product_can_scale_unit_triangle<Lhs, Rhs>::value && std::is_same<Scale, Scalar>::value &&
        std::is_same<typename Lhs::Scalar, Scalar>::value && std::is_same<typename Dst::Scalar, Scalar>::value &&
        std::is_same<typename traits<Dst>::XprKind, MatrixXpr>::value && ((int(Dst::Flags) & DirectAccessBit) != 0) &&
        (Rhs::ColsAtCompileTime != 1 || Dst::IsVectorAtCompileTime) &&
        (std::is_same<Func, assign_op<Scalar, Scalar>>::value ||
         std::is_same<Func, add_assign_op<Scalar, Scalar>>::value ||
         std::is_same<Func, sub_assign_op<Scalar, Scalar>>::value)>> {
  using Src = CwiseBinaryOp<scalar_product_op<Scale, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scale>, Plain>,
                            const Product<Lhs, Rhs, DefaultProduct>>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dst& dst, const Src& src, const Func& func) {
    Scalar alpha = src.lhs().functor().m_other;
    resize_if_allowed(dst, src, func);
    EIGEN_IF_CONSTEXPR ((std::is_same<Func, assign_op<Scalar, Scalar>>::value)) dst.setZero();
    if (numext::is_exactly_zero(alpha)) return;
    EIGEN_IF_CONSTEXPR ((std::is_same<Func, sub_assign_op<Scalar, Scalar>>::value)) alpha = -alpha;
    generic_product_impl<Lhs, Rhs>::scaleAndAddTo(dst, src.rhs().lhs(), src.rhs().rhs(), alpha);
  }
};

//----------------------------------------
// Catch "Dense ?= xpr + Product<>" expression to save one temporary
// FIXME: consider enabling these rules for all product types, not only Dense and DefaultProduct.

template <typename OtherXpr, typename Lhs, typename Rhs>
struct evaluator_assume_aliasing<
    CwiseBinaryOp<
        internal::scalar_sum_op<typename OtherXpr::Scalar, typename Product<Lhs, Rhs, DefaultProduct>::Scalar>,
        const OtherXpr, const Product<Lhs, Rhs, DefaultProduct>>,
    DenseShape> : std::true_type {};

template <typename OtherXpr, typename Lhs, typename Rhs>
struct evaluator_assume_aliasing<
    CwiseBinaryOp<
        internal::scalar_difference_op<typename OtherXpr::Scalar, typename Product<Lhs, Rhs, DefaultProduct>::Scalar>,
        const OtherXpr, const Product<Lhs, Rhs, DefaultProduct>>,
    DenseShape> : std::true_type {};

template <typename DstXprType, typename OtherXpr, typename ProductType, typename Func1, typename Func2>
struct assignment_from_xpr_op_product {
  template <typename SrcXprType, typename InitialFunc>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstXprType& dst, const SrcXprType& src,
                                                        const InitialFunc& /*func*/) {
    call_assignment_no_alias(dst, src.lhs(), Func1());
    call_assignment_no_alias(dst, src.rhs(), Func2());
  }
};

#define EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(ASSIGN_OP, BINOP, ASSIGN_OP2)                             \
  template <typename DstXprType, typename OtherXpr, typename Lhs, typename Rhs, typename DstScalar, \
            typename SrcScalar, typename OtherScalar, typename ProdScalar>                          \
  struct Assignment<DstXprType,                                                                     \
                    CwiseBinaryOp<internal::BINOP<OtherScalar, ProdScalar>, const OtherXpr,         \
                                  const Product<Lhs, Rhs, DefaultProduct>>,                         \
                    internal::ASSIGN_OP<DstScalar, SrcScalar>, Dense2Dense>                         \
      : assignment_from_xpr_op_product<DstXprType, OtherXpr, Product<Lhs, Rhs, DefaultProduct>,     \
                                       internal::ASSIGN_OP<DstScalar, OtherScalar>,                 \
                                       internal::ASSIGN_OP2<DstScalar, ProdScalar>> {}

EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(assign_op, scalar_sum_op, add_assign_op);
EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(add_assign_op, scalar_sum_op, add_assign_op);
EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(sub_assign_op, scalar_sum_op, sub_assign_op);

EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(assign_op, scalar_difference_op, sub_assign_op);
EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(add_assign_op, scalar_difference_op, sub_assign_op);
EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT(sub_assign_op, scalar_difference_op, add_assign_op);

//----------------------------------------

template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, InnerProduct> {
  using impl = inner_product_dispatch<Lhs, Rhs, false>;
  template <typename Dst>
  static EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE void evalTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.coeffRef(0, 0) = impl::run(lhs, rhs);
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE void addTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.coeffRef(0, 0) += impl::run(lhs, rhs);
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE void subTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.coeffRef(0, 0) -= impl::run(lhs, rhs);
  }
};

/***********************************************************************
 *  Implementation of outer dense * dense vector product
 ***********************************************************************/

// Column major result
template <typename Dst, typename Lhs, typename Rhs, typename Func>
void EIGEN_DEVICE_FUNC outer_product_selector_run(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Func& func,
                                                  const std::false_type&) {
  evaluator<Rhs> rhsEval(rhs);
  ei_declare_local_nested_eval(Lhs, lhs, Rhs::SizeAtCompileTime, actual_lhs);
  // FIXME if cols is large enough, then it might be useful to make sure that lhs is sequentially stored
  // FIXME not very good if rhs is real and lhs complex while alpha is real too
  const Index cols = dst.cols();
  for (Index j = 0; j < cols; ++j) func(dst.col(j), actual_lhs * rhsEval.coeff(Index(0), j));
}

// Row major result
template <typename Dst, typename Lhs, typename Rhs, typename Func>
void EIGEN_DEVICE_FUNC outer_product_selector_run(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Func& func,
                                                  const std::true_type&) {
  evaluator<Lhs> lhsEval(lhs);
  ei_declare_local_nested_eval(Rhs, rhs, Lhs::SizeAtCompileTime, actual_rhs);
  // FIXME if rows is large enough, then it might be useful to make sure that rhs is sequentially stored
  // FIXME not very good if lhs is real and rhs complex while alpha is real too
  const Index rows = dst.rows();
  for (Index i = 0; i < rows; ++i) func(dst.row(i), lhsEval.coeff(i, Index(0)) * actual_rhs);
}

template <typename Dst>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool outer_product_use_small_assignment(const Dst& dst) {
  return dst.rows() <= 16 && dst.cols() <= 16;
}

template <bool ApplyScale = true, typename Dst, typename Lhs, typename Rhs, typename Func, typename Scalar>
void EIGEN_DEVICE_FUNC outer_product_selector_run_small(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Func& func,
                                                        const Scalar& alpha, const std::false_type&) {
  evaluator<Rhs> rhsEval(rhs);
  ei_declare_local_nested_eval(Lhs, lhs, Rhs::SizeAtCompileTime, actual_lhs);
  const Index rows = dst.rows();
  const Index cols = dst.cols();
  for (Index j = 0; j < cols; ++j) {
    const typename Rhs::Scalar rhs_j = rhsEval.coeff(Index(0), j);
    for (Index i = 0; i < rows; ++i) {
      EIGEN_IF_CONSTEXPR (ApplyScale) {
        func.assignCoeff(dst.coeffRef(i, j), internal::mul(alpha, internal::mul(actual_lhs.coeff(i, Index(0)), rhs_j)));
      } else {
        func.assignCoeff(dst.coeffRef(i, j), internal::mul(actual_lhs.coeff(i, Index(0)), rhs_j));
      }
    }
  }
}

template <bool ApplyScale = true, typename Dst, typename Lhs, typename Rhs, typename Func, typename Scalar>
void EIGEN_DEVICE_FUNC outer_product_selector_run_small(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Func& func,
                                                        const Scalar& alpha, const std::true_type&) {
  evaluator<Lhs> lhsEval(lhs);
  ei_declare_local_nested_eval(Rhs, rhs, Lhs::SizeAtCompileTime, actual_rhs);
  const Index rows = dst.rows();
  const Index cols = dst.cols();
  for (Index i = 0; i < rows; ++i) {
    const typename Lhs::Scalar lhs_i = lhsEval.coeff(i, Index(0));
    for (Index j = 0; j < cols; ++j) {
      EIGEN_IF_CONSTEXPR (ApplyScale) {
        func.assignCoeff(dst.coeffRef(i, j), internal::mul(alpha, internal::mul(lhs_i, actual_rhs.coeff(Index(0), j))));
      } else {
        func.assignCoeff(dst.coeffRef(i, j), internal::mul(lhs_i, actual_rhs.coeff(Index(0), j)));
      }
    }
  }
}

template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, OuterProduct> {
  template <typename T>
  struct is_row_major : bool_constant<(int(T::Flags) & RowMajorBit)> {};
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  // TODO: it would be nice to be able to exploit our *_assign_op functors for that purpose
  struct set {
    template <typename Dst, typename Src>
    EIGEN_DEVICE_FUNC void operator()(const Dst& dst, const Src& src) const {
      dst.const_cast_derived() = src;
    }
  };
  struct add {
    /** Add to dst. */
    template <typename Dst, typename Src>
    EIGEN_DEVICE_FUNC void operator()(const Dst& dst, const Src& src) const {
      dst.const_cast_derived() += src;
    }
  };
  struct sub {
    template <typename Dst, typename Src>
    EIGEN_DEVICE_FUNC void operator()(const Dst& dst, const Src& src) const {
      dst.const_cast_derived() -= src;
    }
  };
  /** Scaled add. */
  struct adds {
    Scalar m_scale;
    /** Constructor */
    EIGEN_DEVICE_FUNC explicit adds(const Scalar& s) : m_scale(s) {}
    /** Scaled add to dst. */
    template <typename Dst, typename Src>
    void EIGEN_DEVICE_FUNC operator()(const Dst& dst, const Src& src) const {
      dst.const_cast_derived() += m_scale * src;
    }
  };

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (internal::outer_product_use_small_assignment(dst)) {
      internal::outer_product_selector_run_small<false>(
          dst, lhs, rhs, internal::assign_op<typename Dst::Scalar, Scalar>(), Scalar(1), is_row_major<Dst>());
    } else {
      internal::outer_product_selector_run(dst, lhs, rhs, set(), is_row_major<Dst>());
    }
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (internal::outer_product_use_small_assignment(dst)) {
      internal::outer_product_selector_run_small<false>(
          dst, lhs, rhs, internal::add_assign_op<typename Dst::Scalar, Scalar>(), Scalar(1), is_row_major<Dst>());
    } else {
      internal::outer_product_selector_run(dst, lhs, rhs, add(), is_row_major<Dst>());
    }
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void subTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (internal::outer_product_use_small_assignment(dst)) {
      internal::outer_product_selector_run_small<false>(
          dst, lhs, rhs, internal::sub_assign_op<typename Dst::Scalar, Scalar>(), Scalar(1), is_row_major<Dst>());
    } else {
      internal::outer_product_selector_run(dst, lhs, rhs, sub(), is_row_major<Dst>());
    }
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dst& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    if (internal::outer_product_use_small_assignment(dst)) {
      internal::outer_product_selector_run_small(dst, lhs, rhs, internal::add_assign_op<typename Dst::Scalar, Scalar>(),
                                                 alpha, is_row_major<Dst>());
    } else {
      internal::outer_product_selector_run(dst, lhs, rhs, adds(alpha), is_row_major<Dst>());
    }
  }
};

// This base class provides default implementations for evalTo, addTo, subTo, in terms of scaleAndAddTo
template <typename Lhs, typename Rhs, typename Derived>
struct generic_product_impl_base {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    dst.setZero();
    scaleAndAddTo(dst, lhs, rhs, Scalar(1));
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    scaleAndAddTo(dst, lhs, rhs, Scalar(1));
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void subTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    scaleAndAddTo(dst, lhs, rhs, Scalar(-1));
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dst& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    Derived::scaleAndAddTo(dst, lhs, rhs, alpha);
  }
};

template <typename Lhs, typename Rhs, typename Scalar>
struct gemv_leading_constant : std::false_type {};

template <typename Plain, typename Nested, typename Rhs, typename Scalar>
struct gemv_leading_constant<
    CwiseBinaryOp<scalar_product_op<Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>, Nested>, Rhs,
    Scalar> : bool_constant<std::is_same<typename Rhs::Scalar, Scalar>::value && has_layout_of<Plain, Nested>::value> {
  using Inner = remove_all_t<Nested>;
};

// Seed all sums from their first term without requiring a default-constructible scalar.
// Inline initialization so the compiler can keep the accumulator array in registers.
template <typename Scalar, int Count>
struct gemv_ordered_accumulators {
  Scalar values[Count];
  template <typename Term, int... Indices>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit gemv_ordered_accumulators(const Term& term, Index offset,
                                                                           std::integer_sequence<int, Indices...>)
      : values{term(offset + Indices, 0)...} {}
};

// dst += alpha * P, where accumulate(P) adds the unscaled product into a zeroed P. Never inlined: a stack buffer lives
// until the function that declared it returns, so a caller that inlines it into a loop grows the stack each iteration.
template <typename Plain, typename Dest, typename Scalar, typename Accumulate>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE void gemv_add_scaled_product(Dest& dst, const Scalar& alpha,
                                                                 const Accumulate& accumulate) {
  ei_declare_aligned_stack_constructed_variable(Scalar, buffer, dst.size(), nullptr);
  Map<Plain> product(buffer, dst.rows(), dst.cols());
  product.setZero();
  accumulate(product);
  for (Index j = 0; j < dst.cols(); ++j)
    for (Index i = 0; i < dst.rows(); ++i) dst.coeffRef(i, j) += alpha * product.coeff(i, j);
}

template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, GemvProduct>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, GemvProduct>> {
  using LhsNested = typename nested_eval<Lhs, 1>::type;
  using RhsNested = typename nested_eval<Rhs, 1>::type;
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  enum { Side = Lhs::IsVectorAtCompileTime ? OnTheLeft : OnTheRight };
  // A class constant, not a local of run_ordered(): MSVC in C++17 mode does not accept a constexpr local that a
  // lambda captures by reference as the condition of an if constexpr inside that lambda (C2131).
  static constexpr bool OnRight = int(Side) == int(OnTheRight);
  using MatrixType = internal::remove_all_t<std::conditional_t<int(Side) == OnTheRight, LhsNested, RhsNested>>;

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    run(dst, lhs, rhs, alpha, blas_product_is_commutative<typename Lhs::Scalar, typename Rhs::Scalar>());
  }

 private:
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha,
                                                        std::false_type) {
    if (lhs.cols() == 0 || numext::is_exactly_zero(alpha) || blas_traits<Lhs>::hasZeroScalarFactor(lhs) ||
        blas_traits<Rhs>::hasZeroScalarFactor(rhs))
      return;
    run_ordered(dst, lhs, rhs, alpha, gemv_leading_constant<Lhs, Rhs, Scalar>());
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_ordered(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                const Scalar& alpha, std::true_type) {
    const Scalar scale = lhs.lhs().functor().m_other;
    // A zero that is part of a constant expression must still multiply its coefficients and propagate NaNs.
    if (numext::is_exactly_zero(scale)) return run_ordered(dst, lhs, rhs, alpha, std::false_type());
    using Inner = typename gemv_leading_constant<Lhs, Rhs, Scalar>::Inner;
    using Impl = generic_product_impl<Inner, Rhs, DenseShape, DenseShape, GemvProduct>;
    if (numext::is_exactly_one(alpha)) return Impl::scaleAndAddTo(dst, lhs.rhs(), rhs, scale);
    // Keep alpha * (scale * sum) separate: forming alpha * scale can underflow or overflow.
    gemv_add_scaled_product<typename Product<Lhs, Rhs>::PlainObject>(
        dst, alpha, [&](auto& product) { Impl::scaleAndAddTo(product, lhs.rhs(), rhs, scale); });
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_ordered(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                const Scalar& alpha, std::false_type) {
    // Factor extraction and alpha folding need not preserve the written scalar order.
    LhsNested actual_lhs(lhs);
    RhsNested actual_rhs(rhs);
    const bool unit_alpha = numext::is_exactly_one(alpha);
    const Index size = OnRight ? lhs.rows() : rhs.cols();
    const Index depth = lhs.cols();
    const auto out = [&](Index i) -> decltype(auto) { return OnRight ? dst.coeffRef(i, 0) : dst.coeffRef(0, i); };
    EIGEN_IF_CONSTEXPR (OnRight == !(MatrixType::Flags & RowMajorBit)) {
      const auto accumulate = [&](const auto& at) {
        for (Index k = 0; k < depth; ++k) {
          EIGEN_IF_CONSTEXPR (OnRight) {
            const typename Rhs::Scalar value = actual_rhs.coeff(k, 0);
            for (Index i = 0; i < size; ++i) at(i) += actual_lhs.coeff(i, k) * value;
          } else {
            const typename Lhs::Scalar value = actual_lhs.coeff(0, k);
            for (Index i = 0; i < size; ++i) at(i) += value * actual_rhs.coeff(k, i);
          }
        }
      };
      if (unit_alpha) {
        accumulate(out);
      } else {
        gemv_add_scaled_product<typename Product<Lhs, Rhs>::PlainObject>(
            dst, alpha, [&](auto& product) { accumulate([&](Index i) -> Scalar& { return product.coeffRef(i); }); });
      }
      return;
    }
    const auto term = [&](Index i, Index k) -> Scalar {
      return OnRight ? Scalar(actual_lhs.coeff(i, k) * actual_rhs.coeff(k, 0))
                     : Scalar(actual_lhs.coeff(0, k) * actual_rhs.coeff(k, i));
    };
    // Keep independent ordered sums in flight, sharing each vector coefficient across the block.
    constexpr int Block = sizeof(Scalar) <= 16 ? 8 : 4;
    Index i = 0;
    for (; size - i >= Block; i += Block) {
      gemv_ordered_accumulators<Scalar, Block> sums(term, i, std::make_integer_sequence<int, Block>{});
      for (Index k = 1; k < depth; ++k) {
        EIGEN_IF_CONSTEXPR (OnRight) {
          const typename Rhs::Scalar value = actual_rhs.coeff(k, 0);
          EIGEN_UNROLL_LOOP
          for (int r = 0; r < Block; ++r) sums.values[r] += actual_lhs.coeff(i + r, k) * value;
        } else {
          const typename Lhs::Scalar value = actual_lhs.coeff(0, k);
          EIGEN_UNROLL_LOOP
          for (int r = 0; r < Block; ++r) sums.values[r] += value * actual_rhs.coeff(k, i + r);
        }
      }
      EIGEN_UNROLL_LOOP
      for (int r = 0; r < Block; ++r) out(i + r) += unit_alpha ? sums.values[r] : alpha * sums.values[r];
    }
    constexpr int OutputSize = OnRight ? int(traits<Lhs>::RowsAtCompileTime) : int(traits<Rhs>::ColsAtCompileTime);
    EIGEN_IF_CONSTEXPR (OutputSize == Dynamic || OutputSize % Block != 0) {
      for (; i < size; ++i) {
        Scalar sum = term(i, 0);
        for (Index k = 1; k < depth; ++k) sum += term(i, k);
        out(i) += unit_alpha ? sum : alpha * sum;
      }
    }
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha,
                                                        std::true_type) {
    // Fallback to inner product if both the lhs and rhs is a runtime vector.
    if (lhs.rows() == 1 && rhs.cols() == 1) {
      // Same zero-factor contract as the kernels below: a zero must not multiply the operands.
      if (numext::is_exactly_zero(alpha) || blas_traits<Lhs>::hasZeroScalarFactor(lhs) ||
          blas_traits<Rhs>::hasZeroScalarFactor(rhs))
        return;
      dst.coeffRef(0, 0) += alpha * lhs.row(0).conjugate().dot(rhs.col(0));
      return;
    }
    LhsNested actual_lhs(lhs);
    RhsNested actual_rhs(rhs);
    internal::gemv_dense_selector<Side, (int(MatrixType::Flags) & RowMajorBit) ? RowMajor : ColMajor,
                                  bool(internal::blas_traits<MatrixType>::HasUsableDirectAccess)>::run(actual_lhs,
                                                                                                       actual_rhs, dst,
                                                                                                       alpha);
  }
};

// Packet-cascade assignment for small fixed-size coefficient-based products
// (dst = / += / -= lhs * rhs). The generic assignment path types the product's
// packet via find_best_packet -- the widest packet that *exactly divides* the
// vectorized extent, leaving no tail. For odd/non-power-of-two extents that
// overshoots: with no exact divisor it falls back to a narrow packet, or all
// the way to scalars (e.g. 3x3 double becomes scalar, ~3x slower than it needs
// to be). find_largest_packet instead picks the widest packet that *fits*
// (size <= extent) and we emit an explicit cascade -- full packet(s), then the
// half packet, ... then a scalar tail -- so e.g. 3x3 double does one Packet2d
// plus one scalar per column, and 6x6 double does one Packet4d plus one Packet2d
// instead of three Packet2d. See find_largest_packet in XprHelper.h.

// Emit the inner segment [begin, end) for a single outer index, cascading from
// `Packet` down through its half packets to a scalar tail. `ColMajor` selects
// whether the contiguous inner index is the row (true) or the column (false).
// The bool `Terminal` partial specialization stops the recursion at the
// narrowest packet without requiring C++17 `if constexpr`.
template <typename Packet, bool ColMajor,
          bool Terminal = std::is_same<typename unpacket_traits<Packet>::half, Packet>::value>
struct product_packet_cascade {
  template <typename Func, typename Dst, typename ProdEval>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Func& func, Dst& dst, const ProdEval& prod, Index outer,
                                                        Index begin, Index end) {
    constexpr int PacketSize = unpacket_traits<Packet>::size;
    Index pktEnd = begin + numext::round_down(end - begin, PacketSize);
    Index i = begin;
    EIGEN_IF_CONSTEXPR (ProdEval::MixedRealComplex) {
      if (pktEnd - begin == PacketSize && pktEnd < end) {
        // Read the tail before storing the full packet so their real-factor broadcasts can be shared.
        Index r = ColMajor ? begin : outer, c = ColMajor ? outer : begin;
        const Packet result = prod.template packet<Unaligned, Packet>(r, c);
        product_packet_cascade<typename unpacket_traits<Packet>::half, ColMajor>::run(func, dst, prod, outer, pktEnd,
                                                                                      end);
        func.template assignPacket<Unaligned, Packet>(&dst.coeffRef(r, c), result);
        return;
      }
    }
    for (; i < pktEnd; i += PacketSize) {
      Index r = ColMajor ? i : outer, c = ColMajor ? outer : i;
      func.template assignPacket<Unaligned, Packet>(&dst.coeffRef(r, c), prod.template packet<Unaligned, Packet>(r, c));
    }
    // Fall back to the half packet for the remainder [i, end).
    product_packet_cascade<typename unpacket_traits<Packet>::half, ColMajor>::run(func, dst, prod, outer, i, end);
  }
};

// Narrowest packet in the chain: lay down its full packets, then a scalar tail.
template <typename Packet, bool ColMajor>
struct product_packet_cascade<Packet, ColMajor, /*Terminal=*/true> {
  template <typename Func, typename Dst, typename ProdEval>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Func& func, Dst& dst, const ProdEval& prod, Index outer,
                                                        Index begin, Index end) {
    constexpr int PacketSize = unpacket_traits<Packet>::size;
    Index pktEnd = begin + numext::round_down(end - begin, PacketSize);
    Index i = begin;
    for (; i < pktEnd; i += PacketSize) {
      Index r = ColMajor ? i : outer, c = ColMajor ? outer : i;
      func.template assignPacket<Unaligned, Packet>(&dst.coeffRef(r, c), prod.template packet<Unaligned, Packet>(r, c));
    }
    EIGEN_IF_CONSTEXPR (ProdEval::MixedRealComplex &&
                        (ColMajor ? bool(NumTraits<typename ProdEval::LhsScalar>::IsComplex)
                                  : bool(NumTraits<typename ProdEval::RhsScalar>::IsComplex))) {
      if (i > begin && i < end) {
        // Overlap complex loads to avoid scalar tail reductions; duplicating real lanes again is more expensive.
        // Store only new lanes so compound assignments visit each coefficient once.
        const Index start = end - PacketSize;
        const Index r = ColMajor ? start : outer, c = ColMajor ? outer : start;
        const Packet result = prod.template packet<Unaligned, Packet>(r, c);
        func.template assignPacketSegment<Unaligned, Packet>(&dst.coeffRef(r, c), result, i - start, end - i);
        return;
      }
    }
    for (; i < end; ++i) {
      Index r = ColMajor ? i : outer, c = ColMajor ? outer : i;
      func.assignCoeff(dst.coeffRef(r, c), prod.coeff(r, c));
    }
  }
};

// Largest packet size in the (halving) chain that *exactly divides* Size, or 1
// if none does. This is what the generic InnerVectorized assignment path can
// actually use -- unlike find_best_packet, whose stop condition returns the
// terminal (non-dividing) packet when the chain bottoms out above size 1 (on
// x86 the chain ends at Packet2d / Packet4f, not a size-1 packet), so e.g.
// find_best_packet<double,3> reports Packet2d even though 3 % 2 != 0.
template <typename Packet, int Size,
          bool Terminal = std::is_same<typename unpacket_traits<Packet>::half, Packet>::value>
struct largest_exact_divisor_size {  // recurse into the narrower half packet
  static constexpr int s = unpacket_traits<Packet>::size;
  static constexpr int value =
      (Size % s == 0) ? s : largest_exact_divisor_size<typename unpacket_traits<Packet>::half, Size>::value;
};
template <typename Packet, int Size>
struct largest_exact_divisor_size<Packet, Size, /*Terminal=*/true> {  // narrowest packet in the chain
  static constexpr int s = unpacket_traits<Packet>::size;
  static constexpr int value = (Size % s == 0) ? s : 1;
};

// When is the cascade worth diverging from the generic assignment path, and
// along which axis? Only for fixed-size products where the widest packet that
// fits the vectorized extent (find_largest_packet) is strictly wider than the
// widest that exactly divides it -- i.e. the extent is not a clean packet
// multiple, so the generic path is forced down to a narrower packet or scalars.
// Exact-fit sizes (2, 4, 8, ...) keep the proven generic path, as do dynamic
// sizes (GEMM / generic kernels) and extents too small to hold even one packet
// (e.g. 3-row float). Complex is included: the generic path scalarizes odd
// extents (find_best<complex<double>,3> == Packet1cd), so the cascade's
// Packet2cd/Packet4cf tail is a sizeable win there too.
//
// The destination must also store the vectorized axis contiguously
// (DirectAccessBit and InnerStrideAtCompileTime == 1): the cascade writes whole
// packets with a single unaligned store, so a strided destination such as
// `m.row(i)` of a column-major matrix would clobber neighbouring coefficients.
// The generic assignment path makes this check along with MightVectorize and
// EIGEN_UNALIGNED_VECTORIZE; here we must replicate them since we bypass that path.
template <typename ProdEval, typename Dst, typename Func>
struct product_packet_cascade_traits {
  using Scalar = typename ProdEval::Scalar;
  using DstEval = evaluator<Dst>;
  static constexpr int Rows = ProdEval::RowsAtCompileTime;
  static constexpr int Cols = ProdEval::ColsAtCompileTime;
  static constexpr bool DstRowMajor = bool(Dst::IsRowMajor);
  static constexpr bool DstContiguous =
      (int(DstEval::Flags) & DirectAccessBit) != 0 && int(Dst::InnerStrideAtCompileTime) == 1;
  // The product's packets run along its storage order. The cascade axis must match
  // it -- and so must the destination's storage order, so the contiguous packet
  // store lands on contiguous coefficients.
  static constexpr bool ProdRowMajor = (int(ProdEval::Flags) & RowMajorBit) != 0;
  static constexpr bool VecLhs =  // column-major product & dst: vectorize down each column
      bool(ProdEval::Vectorize) && !ProdRowMajor && !DstRowMajor && Rows != Dynamic;
  static constexpr bool VecRhs =  // row-major product & dst: vectorize along each row
      bool(ProdEval::Vectorize) && ProdRowMajor && DstRowMajor && Cols != Dynamic;
  static constexpr int Extent = VecLhs ? Rows : VecRhs ? Cols : 1;
  using Packet = typename find_largest_packet<Scalar, Extent>::type;
  static constexpr int LargestSize = unpacket_traits<Packet>::size;
  static constexpr int GenericSize = largest_exact_divisor_size<typename packet_traits<Scalar>::type, Extent>::value;
  static constexpr bool MightVectorize =
      bool(EIGEN_UNALIGNED_VECTORIZE) &&
      (int(DstEval::Flags) & int(ProdEval::Flags) & int(ActualPacketAccessBit)) != 0 &&
      bool(functor_traits<Func>::PacketAccess);
  static constexpr bool Enable = (ProdEval::SameType || ProdEval::MixedRealComplex) && (VecLhs || VecRhs) &&
                                 DstContiguous && MightVectorize && (LargestSize <= Extent) &&
                                 (LargestSize > GenericSize);
};

// Run the cascade over every outer index of dst. Traits::VecLhs is a compile-time
// constant, so it folds the bounds away and selects the cascade's ColMajor axis,
// instantiating only the active orientation (no dead branch on either axis).
template <typename Traits, typename Func, typename Dst, typename ProdEval>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void product_run_packet_cascade(const Func& func, Dst& dst,
                                                                      const ProdEval& prod) {
  using Packet = typename Traits::Packet;
  Index rows = dst.rows(), cols = dst.cols();
  Index outerCount = Traits::VecLhs ? cols : rows;
  Index innerEnd = Traits::VecLhs ? rows : cols;
  for (Index outer = 0; outer < outerCount; ++outer)
    product_packet_cascade<Packet, Traits::VecLhs>::run(func, dst, prod, outer, 0, innerEnd);
}

// Product assignment: take the packet cascade when the traits enable
// it, otherwise the generic assignment path. Dispatch on a bool tag (rather than
// a plain `if`) so the cascade is only *instantiated* for the vectorizable
// fixed-size case -- a runtime branch would instantiate it for every product,
// including scalar types with no packet support.
template <typename Lhs, typename Rhs, bool EvalToRowMajor>
struct coeff_based_product_evaluator;

// The coefficient-based evaluator of lhs * rhs with packets along dst's storage order.
template <typename Lhs, typename Rhs, typename Dst>
using dst_ordered_product_evaluator = coeff_based_product_evaluator<Lhs, Rhs, bool(Dst::IsRowMajor)>;

template <typename Func, typename Dst, typename Lhs, typename Rhs>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void product_packet_assign(std::true_type, const Func& func, Dst& dst,
                                                                 const Lhs& lhs, const Rhs& rhs) {
  using ProdEval = dst_ordered_product_evaluator<Lhs, Rhs, Dst>;
  using Traits = product_packet_cascade_traits<ProdEval, Dst, Func>;
  const ProdEval prodEval(lhs, rhs);
  product_run_packet_cascade<Traits>(func, dst, prodEval);
}
template <typename Func, typename Dst, typename Lhs, typename Rhs>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void product_packet_assign(std::false_type, const Func& func, Dst& dst,
                                                                 const Lhs& lhs, const Rhs& rhs) {
  call_assignment_no_alias(dst, lhs.lazyProduct(rhs), func);
}

template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, CoeffBasedProductMode> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    // Same as: dst.noalias() = lhs.lazyProduct(rhs);
    // but easier on the compiler side.
    // NB: same-scalar plain assignment stays on the generic path.
    // The packet cascade is a measured win for the compound (+=, -=) case, but
    // for plain assignment the generic InnerVectorized path is already well
    // tuned -- the cascade was at best neutral there and could regress float
    // (whose packet half-chain bottoms out at Packet4f, so odd-size tails fall
    // to scalars). Mixed products also use the cascade when it widens their packets.
    using ProdEval = dst_ordered_product_evaluator<Lhs, Rhs, Dst>;
    using Func = internal::assign_op<typename Dst::Scalar, Scalar>;
    using Traits = product_packet_cascade_traits<ProdEval, Dst, Func>;
    product_packet_assign(bool_constant<(ProdEval::MixedRealComplex && Traits::Enable)>(), Func(), dst, lhs, rhs);
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    // dst.noalias() += lhs.lazyProduct(rhs);
    using ProdEval = dst_ordered_product_evaluator<Lhs, Rhs, Dst>;
    using Func = internal::add_assign_op<typename Dst::Scalar, Scalar>;
    using Traits = product_packet_cascade_traits<ProdEval, Dst, Func>;
    product_packet_assign(bool_constant<Traits::Enable>(), Func(), dst, lhs, rhs);
  }

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void subTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    // dst.noalias() -= lhs.lazyProduct(rhs);
    using ProdEval = dst_ordered_product_evaluator<Lhs, Rhs, Dst>;
    using Func = internal::sub_assign_op<typename Dst::Scalar, Scalar>;
    using Traits = product_packet_cascade_traits<ProdEval, Dst, Func>;
    product_packet_assign(bool_constant<Traits::Enable>(), Func(), dst, lhs, rhs);
  }

  // This is a special evaluation path called from generic_product_impl<...,GemmProduct> in file GeneralMatrixMatrix.h
  // This variant tries to extract scalar multiples from both the LHS and RHS and factor them out. For instance:
  //   dst {,+,-}= (s1*A)*(B*s2)
  // will be rewritten as:
  //   dst {,+,-}= (s1*s2) * (A.lazyProduct(B))
  // There are at least four benefits of doing so:
  //  1 - huge performance gain for heap-allocated matrix types as it save costly allocations.
  //  2 - it is faster than simply by-passing the heap allocation through stack allocation.
  //  3 - it makes this fallback consistent with the heavy GEMM routine.
  //  4 - it fully by-passes huge stack allocation attempts when multiplying huge fixed-size matrices.
  //      (see https://stackoverflow.com/questions/54738495)
  // For small fixed sizes matrices, however, the gains are less obvious, it is sometimes x2 faster, but sometimes x3
  // slower, and the behavior depends also a lot on the compiler... This is why this re-writing strategy is currently
  // enabled only when falling back from the main GEMM.
  template <typename Dst, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void eval_dynamic(Dst& dst, const Lhs& lhs, const Rhs& rhs,
                                                                 const Func& func) {
    enum {
      HasScalarFactor = blas_traits<Lhs>::HasScalarFactor || blas_traits<Rhs>::HasScalarFactor,
      ConjLhs = blas_traits<Lhs>::NeedToConjugate,
      ConjRhs = blas_traits<Rhs>::NeedToConjugate
    };
    // FIXME: this should be auto, and extractScalarFactor should also return auto
    //        this is important for real*complex_mat
    Scalar actualAlpha = combine_scalar_factors<Scalar>(lhs, rhs);

    eval_dynamic_impl(dst, blas_traits<Lhs>::extract(lhs).template conjugateIf<ConjLhs>(),
                      blas_traits<Rhs>::extract(rhs).template conjugateIf<ConjRhs>(), func, actualAlpha,
                      bool_constant<HasScalarFactor>());
  }

 protected:
  template <typename Dst, typename LhsT, typename RhsT, typename Func, typename Scalar>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void eval_dynamic_impl(Dst& dst, const LhsT& lhs, const RhsT& rhs,
                                                                      const Func& func, const Scalar& s /* == 1 */,
                                                                      std::false_type) {
    EIGEN_UNUSED_VARIABLE(s);
    eigen_internal_assert(numext::is_exactly_one(s));
    call_restricted_packet_assignment_no_alias(dst, lhs.lazyProduct(rhs), func);
  }

  template <typename Dst, typename LhsT, typename RhsT, typename Func, typename Scalar>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void eval_dynamic_impl(Dst& dst, const LhsT& lhs, const RhsT& rhs,
                                                                      const Func& func, const Scalar& s,
                                                                      std::true_type) {
    call_restricted_packet_assignment_no_alias(dst, s * lhs.lazyProduct(rhs), func);
  }
};

// This specialization enforces the use of a coefficient-based evaluation strategy
template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, LazyCoeffBasedProductMode>
    : generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, CoeffBasedProductMode> {};

template <typename Packet, typename Scalar, typename ResultScalar = typename unpacket_traits<Packet>::type,
          bool Real = std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value>
struct product_operand_packet {
  using type = Packet;
};

// Preserve real operands: promoting them to complex would introduce artificial 0*inf terms.
template <typename Packet, typename Real>
struct product_operand_packet<Packet, Real, std::complex<Real>, true> {
  using type = typename unpacket_traits<Packet>::as_real;
};

template <typename Packet, typename Scalar>
using product_operand_packet_t = typename product_operand_packet<Packet, Scalar>::type;

// ploaddup reads half a real packet. Only contiguous, addressable coefficients may use it.
template <typename Xpr>
struct product_real_packet_access {
  using CoeffReturnType = decltype(std::declval<const evaluator<Xpr>&>().coeff(Index(0), Index(0)));
  static constexpr bool value =
      (evaluator<Xpr>::Flags & DirectAccessBit) != 0 && Xpr::InnerStrideAtCompileTime == 1 &&
      std::is_same<std::remove_const_t<std::remove_reference_t<CoeffReturnType>>, typename Xpr::Scalar>::value &&
      std::is_lvalue_reference<CoeffReturnType>::value;
};

template <typename Xpr>
struct product_real_packet_evaluator {
  using Base = evaluator<Xpr>;
  const Base& m_base;
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit product_real_packet_evaluator(const Base& base) : m_base(base) {}

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE decltype(auto) coeff(Index row, Index col) const {
    return m_base.coeff(row, col);
  }

  template <int LoadMode, typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE typename unpacket_traits<Packet>::as_real packet(Index row, Index col) const {
    return ploaddup<typename unpacket_traits<Packet>::as_real>(&m_base.coeff(row, col));
  }

  template <int LoadMode, typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE typename unpacket_traits<Packet>::as_real packetSegment(Index row, Index col,
                                                                                                Index begin,
                                                                                                Index count) const {
    // The product evaluator handles partial packets before loading either operand.
    EIGEN_UNUSED_VARIABLE(begin);
    EIGEN_UNUSED_VARIABLE(count);
    eigen_internal_assert(begin == 0 && count == unpacket_traits<Packet>::size);
    return packet<LoadMode, Packet>(row, col);
  }
};

template <int StorageOrder, int UnrollingIndex, typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl;

// Coefficient-based evaluator of lhs * rhs whose packets run along rows if EvalToRowMajor_, else along columns.
template <typename Lhs, typename Rhs, bool EvalToRowMajor_>
struct coeff_based_product_evaluator : evaluator_base<Product<Lhs, Rhs, LazyProduct>> {
  using XprType = Product<Lhs, Rhs, LazyProduct>;
  using Scalar = typename XprType::Scalar;
  using CoeffReturnType = typename XprType::CoeffReturnType;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit coeff_based_product_evaluator(const XprType& xpr)
      : coeff_based_product_evaluator(xpr.lhs(), xpr.rhs()) {}

  // Also construct directly from the product operands so packet-cascade callers
  // do not have to materialize a temporary Product expression first.
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE coeff_based_product_evaluator(const Lhs& lhs, const Rhs& rhs)
      : m_lhs(lhs), m_rhs(rhs), m_lhsImpl(m_lhs), m_rhsImpl(m_rhs), m_innerDim(lhs.cols()) {
    EIGEN_INTERNAL_CHECK_COST_VALUE(NumTraits<Scalar>::MulCost);
    EIGEN_INTERNAL_CHECK_COST_VALUE(NumTraits<Scalar>::AddCost);
    EIGEN_INTERNAL_CHECK_COST_VALUE(CoeffReadCost);
  }

  // Everything below here is taken from CoeffBasedProduct.h

  using LhsNested = typename internal::nested_eval<Lhs, Rhs::ColsAtCompileTime>::type;
  using RhsNested = typename internal::nested_eval<Rhs, Lhs::RowsAtCompileTime>::type;

  using LhsNestedCleaned = internal::remove_all_t<LhsNested>;
  using RhsNestedCleaned = internal::remove_all_t<RhsNested>;

  using LhsScalar = typename LhsNestedCleaned::Scalar;
  using RhsScalar = typename RhsNestedCleaned::Scalar;

  using LhsEtorType = evaluator<LhsNestedCleaned>;
  using RhsEtorType = evaluator<RhsNestedCleaned>;

  enum {
    RowsAtCompileTime = LhsNestedCleaned::RowsAtCompileTime,
    ColsAtCompileTime = RhsNestedCleaned::ColsAtCompileTime,
    InnerSize = min_size_prefer_fixed(LhsNestedCleaned::ColsAtCompileTime, RhsNestedCleaned::RowsAtCompileTime),
    MaxRowsAtCompileTime = LhsNestedCleaned::MaxRowsAtCompileTime,
    MaxColsAtCompileTime = RhsNestedCleaned::MaxColsAtCompileTime
  };

  using LhsVecPacketType = typename find_best_packet<Scalar, RowsAtCompileTime>::type;
  using RhsVecPacketType = typename find_best_packet<Scalar, ColsAtCompileTime>::type;

  static constexpr int LhsCoeffReadCost = LhsEtorType::CoeffReadCost;
  static constexpr int RhsCoeffReadCost = RhsEtorType::CoeffReadCost;
  static constexpr int CoeffReadCost =
      InnerSize == 0 ? NumTraits<Scalar>::ReadCost
      : InnerSize == Dynamic
          ? HugeCost
          : InnerSize * (NumTraits<Scalar>::MulCost + int(LhsCoeffReadCost) + int(RhsCoeffReadCost)) +
                (InnerSize - 1) * NumTraits<Scalar>::AddCost;

  static constexpr bool Unroll = CoeffReadCost <= EIGEN_UNROLLING_LIMIT;

  static constexpr int LhsFlags = LhsEtorType::Flags;
  static constexpr int RhsFlags = RhsEtorType::Flags;

  static constexpr int LhsRowMajor = LhsFlags & RowMajorBit;
  static constexpr int RhsRowMajor = RhsFlags & RowMajorBit;

  static constexpr int LhsVecPacketSize = unpacket_traits<LhsVecPacketType>::size;
  static constexpr int RhsVecPacketSize = unpacket_traits<RhsVecPacketType>::size;

  // Here, we don't care about alignment larger than the usable packet size.
  static constexpr int LhsAlignment =
      plain_enum_min(LhsEtorType::Alignment, LhsVecPacketSize* int(sizeof(typename LhsNestedCleaned::Scalar)));
  static constexpr int RhsAlignment =
      plain_enum_min(RhsEtorType::Alignment, RhsVecPacketSize* int(sizeof(typename RhsNestedCleaned::Scalar)));

  static constexpr bool SameType =
      std::is_same<typename LhsNestedCleaned::Scalar, typename RhsNestedCleaned::Scalar>::value;

  static constexpr bool CanVectorizeRhs = bool(RhsRowMajor) && (RhsFlags & PacketAccessBit) && (ColsAtCompileTime != 1);
  static constexpr bool CanVectorizeLhs = (!LhsRowMajor) && (LhsFlags & PacketAccessBit) && (RowsAtCompileTime != 1);

  // Only the operand that is contiguous along the packets' axis can vectorize the product.
  static constexpr bool EvalToRowMajor = EvalToRowMajor_;
  using RealScalar = typename NumTraits<Scalar>::Real;
  static constexpr bool LhsIsReal = std::is_same<LhsScalar, RealScalar>::value;
  static constexpr bool RhsIsReal = std::is_same<RhsScalar, RealScalar>::value;
  static constexpr bool MixedScalarTypes =
      std::is_same<Scalar, std::complex<RealScalar>>::value &&
      (std::is_same<RealScalar, float>::value || std::is_same<RealScalar, double>::value) &&
      ((LhsIsReal && std::is_same<RhsScalar, Scalar>::value) || (RhsIsReal && std::is_same<LhsScalar, Scalar>::value));
  static constexpr bool RealPacketLhs = LhsIsReal && product_real_packet_access<LhsNestedCleaned>::value;
  static constexpr bool RealPacketRhs = RhsIsReal && product_real_packet_access<RhsNestedCleaned>::value;
  static constexpr bool PacketOperandVectorizable = EvalToRowMajor ? CanVectorizeRhs : CanVectorizeLhs;
  // Expression and evaluator storage orders must agree for consumers that index product packets.
  static constexpr bool MixedRealComplex =
      MixedScalarTypes && packet_traits<Scalar>::Vectorizable && PacketOperandVectorizable &&
      (EvalToRowMajor ? (!RhsIsReal || RealPacketRhs) : (!LhsIsReal || RealPacketLhs)) &&
      (bool(int(traits<XprType>::Flags) & RowMajorBit) == bool(EvalToRowMajor));

  static constexpr bool Vectorize = (SameType && PacketOperandVectorizable) || MixedRealComplex;
  static constexpr int Flags = ((int(LhsFlags) | int(RhsFlags)) & HereditaryBits & ~RowMajorBit) |
                               (EvalToRowMajor ? RowMajorBit : 0) | (Vectorize ? PacketAccessBit : 0) |
                               (XprType::IsVectorAtCompileTime ? LinearAccessBit : 0);
  static constexpr bool WrapRealLhs = MixedRealComplex && RealPacketLhs && !EvalToRowMajor;
  static constexpr bool WrapRealRhs = MixedRealComplex && RealPacketRhs && EvalToRowMajor;
  using LhsPacketEtorType =
      std::conditional_t<WrapRealLhs, product_real_packet_evaluator<LhsNestedCleaned>, LhsEtorType>;
  using RhsPacketEtorType =
      std::conditional_t<WrapRealRhs, product_real_packet_evaluator<RhsNestedCleaned>, RhsEtorType>;

  static constexpr bool SingleTermCoeff = InnerSize == 1;

  static constexpr int LhsOuterStrideBytes =
      int(LhsNestedCleaned::OuterStrideAtCompileTime) * int(sizeof(typename LhsNestedCleaned::Scalar));
  static constexpr int RhsOuterStrideBytes =
      int(RhsNestedCleaned::OuterStrideAtCompileTime) * int(sizeof(typename RhsNestedCleaned::Scalar));

  // Packets come from the operand that vectorizes the product, at its outer index k.
  static constexpr int VecOuterStrideBytes = EvalToRowMajor ? RhsOuterStrideBytes : LhsOuterStrideBytes;
  static constexpr int VecAlignment = EvalToRowMajor ? RhsAlignment : LhsAlignment;
  static constexpr int Alignment =
      (Vectorize && VecOuterStrideBytes > 0 && VecOuterStrideBytes % plain_enum_max(1, VecAlignment) == 0)
          ? VecAlignment
          : 0;

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const CoeffReturnType coeff(Index row, Index col) const {
    return coeff_impl(row, col, bool_constant<SingleTermCoeff>());
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE CoeffReturnType coeff_impl(Index row, Index col,
                                                                             std::true_type) const {
    return fast_mult_op<LhsScalar, RhsScalar>()(m_lhsImpl.coeff(row, Index(0)), m_rhsImpl.coeff(Index(0), col));
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE CoeffReturnType coeff_impl(Index row, Index col,
                                                                             std::false_type) const {
    return coeff_reduced(row, col, bool_constant<MixedRealComplex>());
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE CoeffReturnType coeff_reduced(Index row, Index col, std::true_type) const {
    using SinglePacket = typename find_best_packet<Scalar, 1>::type;
    EIGEN_IF_CONSTEXPR (unpacket_traits<SinglePacket>::size == 1) {
      return pfirst(packetSegment<Unaligned, SinglePacket>(row, col, 0, 1));
    }
    return coeff_reduced(row, col, std::false_type());
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE CoeffReturnType coeff_reduced(Index row, Index col,
                                                                                std::false_type) const {
    // fast_mult_op is cwiseProduct's scalar_product_op with a pmul-based scalar path, so the
    // reduction (and its precision) is unchanged but complex scalars avoid std::complex::operator*
    // (the slow libgcc __mul?c3). See fast_mult_op.
    return m_lhs.row(row).transpose().binaryExpr(m_rhs.col(col), fast_mult_op<LhsScalar, RhsScalar>()).sum();
  }

  /* Allow index-based non-packet access. It is impossible though to allow index-based packed access,
   * which is why we don't set the LinearAccessBit.
   * TODO: this seems possible when the result is a vector
   */
  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const CoeffReturnType coeff(Index index) const {
    const Index row = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? 0 : index;
    const Index col = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? index : 0;
    return coeff(row, col);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const LhsEtorType& lhsPacketEvaluator(std::false_type) const {
    return m_lhsImpl;
  }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE LhsPacketEtorType lhsPacketEvaluator(std::true_type) const {
    return LhsPacketEtorType(m_lhsImpl);
  }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const RhsEtorType& rhsPacketEvaluator(std::false_type) const {
    return m_rhsImpl;
  }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RhsPacketEtorType rhsPacketEvaluator(std::true_type) const {
    return RhsPacketEtorType(m_rhsImpl);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const PacketType packet(Index row, Index col) const {
    PacketType res;
    using PacketImpl = etor_product_packet_impl<bool(int(Flags) & RowMajorBit) ? RowMajor : ColMajor,
                                                Unroll ? int(InnerSize) : Dynamic, LhsPacketEtorType, RhsPacketEtorType,
                                                PacketType, LoadMode>;
    PacketImpl::run(row, col, lhsPacketEvaluator(bool_constant<WrapRealLhs>()),
                    rhsPacketEvaluator(bool_constant<WrapRealRhs>()), m_innerDim, res);
    return res;
  }

  template <int LoadMode, typename PacketType>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const PacketType packet(Index index) const {
    const Index row = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? 0 : index;
    const Index col = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? index : 0;
    return packet<LoadMode, PacketType>(row, col);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const PacketType packetSegment(Index row, Index col, Index begin,
                                                                       Index count) const {
    EIGEN_IF_CONSTEXPR (MixedRealComplex) {
      if (count == 0) return pset1<PacketType>(Scalar(0));
    }
    EIGEN_IF_CONSTEXPR (MixedRealComplex && (EvalToRowMajor ? RealPacketRhs : RealPacketLhs) &&
                        unpacket_traits<PacketType>::size > 1) {
      if (count != unpacket_traits<PacketType>::size) {
        // The real-packet adapter's ploaddup requires a full source half-packet; a partial load could overread.
        Scalar values[unpacket_traits<PacketType>::size] = {};
        for (Index i = begin; i < begin + count; ++i) {
          values[i] = coeff_reduced(row + (EvalToRowMajor ? 0 : i), col + (EvalToRowMajor ? i : 0), std::false_type());
        }
        return ploadu<PacketType>(values);
      }
    }
    PacketType res;
    using PacketImpl = etor_product_packet_impl<bool(int(Flags) & RowMajorBit) ? RowMajor : ColMajor,
                                                Unroll ? int(InnerSize) : Dynamic, LhsPacketEtorType, RhsPacketEtorType,
                                                PacketType, LoadMode>;
    PacketImpl::run_segment(row, col, lhsPacketEvaluator(bool_constant<WrapRealLhs>()),
                            rhsPacketEvaluator(bool_constant<WrapRealRhs>()), m_innerDim, res, begin, count);
    return res;
  }

  template <int LoadMode, typename PacketType>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const PacketType packetSegment(Index index, Index begin, Index count) const {
    const Index row = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? 0 : index;
    const Index col = (RowsAtCompileTime == 1 || MaxRowsAtCompileTime == 1) ? index : 0;
    return packetSegment<LoadMode, PacketType>(row, col, begin, count);
  }

 protected:
  add_const_on_value_type_t<LhsNested> m_lhs;
  add_const_on_value_type_t<RhsNested> m_rhs;

  // Unconditionally store operand evaluators so layout is ODR-invariant
  // across EIGEN_VECTORIZE settings.
  LhsEtorType m_lhsImpl;
  RhsEtorType m_rhsImpl;

  variable_if_dynamic<Index, InnerSize> m_innerDim;
};

// Evaluate in the storage order the expression reports, which consumers such as Reverse, Redux, Block and FindCoeff
// use to index packets and size their loops.
template <typename Lhs, typename Rhs, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, LazyProduct>, ProductTag, DenseShape, DenseShape>
    : coeff_based_product_evaluator<Lhs, Rhs, (int(traits<Product<Lhs, Rhs, LazyProduct>>::Flags) & RowMajorBit) != 0> {
  using XprType = Product<Lhs, Rhs, LazyProduct>;
  using Base =
      coeff_based_product_evaluator<Lhs, Rhs, (int(traits<Product<Lhs, Rhs, LazyProduct>>::Flags) & RowMajorBit) != 0>;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit product_evaluator(const XprType& xpr) : Base(xpr) {}
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE product_evaluator(const Lhs& lhs, const Rhs& rhs) : Base(lhs, rhs) {}
};

// A dense assignment reads its source only through the evaluator, so it may evaluate a coefficient-based product
// along the destination's storage order unconditionally, keeping the source evaluator type ODR-invariant across
// EIGEN_VECTORIZE settings while clearing PacketAccessBit when that order does not vectorize.
template <typename DstEvaluatorType, typename Lhs, typename Rhs>
struct dense_assignment_source_evaluator<
    DstEvaluatorType, Product<Lhs, Rhs, LazyProduct>,
    std::enable_if_t<std::is_same<typename evaluator_traits<Lhs>::Shape, DenseShape>::value &&
                     std::is_same<typename evaluator_traits<Rhs>::Shape, DenseShape>::value>> {
  using type = coeff_based_product_evaluator<Lhs, Rhs, (int(DstEvaluatorType::Flags) & RowMajorBit) != 0>;
};

template <typename Lhs, typename Rhs>
struct product_evaluator<Product<Lhs, Rhs, DefaultProduct>, LazyCoeffBasedProductMode, DenseShape, DenseShape>
    : product_evaluator<Product<Lhs, Rhs, LazyProduct>, CoeffBasedProductMode, DenseShape, DenseShape> {
  using XprType = Product<Lhs, Rhs, DefaultProduct>;
  using BaseProduct = Product<Lhs, Rhs, LazyProduct>;
  using Base = product_evaluator<BaseProduct, CoeffBasedProductMode, DenseShape, DenseShape>;
  static_assert((int(traits<XprType>::Flags) & RowMajorBit) == (int(Base::Flags) & RowMajorBit),
                "the evaluator must use the storage order its expression reports");
  enum { Flags = Base::Flags | EvalBeforeNestingBit };
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit product_evaluator(const XprType& xpr)
      : Base(BaseProduct(xpr.lhs(), xpr.rhs())) {}
};

/****************************************
*** Coeff based product, Packet path  ***
****************************************/

template <int UnrollingIndex, typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<RowMajor, UnrollingIndex, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Lhs&>().coeff(0, 0))>>;
  using ValuePacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Rhs&>().coeff(0, 0))>>;
  using Op = conj_helper<FactorPacket, ValuePacket, false, false>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                        Index innerDim, Packet& res) {
    etor_product_packet_impl<RowMajor, UnrollingIndex - 1, Lhs, Rhs, Packet, LoadMode>::run(row, col, lhs, rhs,
                                                                                            innerDim, res);
    res = Op().pmadd(pset1<FactorPacket>(lhs.coeff(row, Index(UnrollingIndex - 1))),
                     rhs.template packet<LoadMode, Packet>(Index(UnrollingIndex - 1), col), res);
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index innerDim, Packet& res, Index begin, Index count) {
    etor_product_packet_impl<RowMajor, UnrollingIndex - 1, Lhs, Rhs, Packet, LoadMode>::run_segment(
        row, col, lhs, rhs, innerDim, res, begin, count);
    res = Op().pmadd(pset1<FactorPacket>(lhs.coeff(row, Index(UnrollingIndex - 1))),
                     rhs.template packetSegment<LoadMode, Packet>(Index(UnrollingIndex - 1), col, begin, count), res);
  }
};

template <int UnrollingIndex, typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<ColMajor, UnrollingIndex, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Rhs&>().coeff(0, 0))>>;
  using ValuePacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Lhs&>().coeff(0, 0))>>;
  using Op = conj_helper<ValuePacket, FactorPacket, false, false>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                        Index innerDim, Packet& res) {
    etor_product_packet_impl<ColMajor, UnrollingIndex - 1, Lhs, Rhs, Packet, LoadMode>::run(row, col, lhs, rhs,
                                                                                            innerDim, res);
    res = Op().pmadd(lhs.template packet<LoadMode, Packet>(row, Index(UnrollingIndex - 1)),
                     pset1<FactorPacket>(rhs.coeff(Index(UnrollingIndex - 1), col)), res);
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index innerDim, Packet& res, Index begin, Index count) {
    etor_product_packet_impl<ColMajor, UnrollingIndex - 1, Lhs, Rhs, Packet, LoadMode>::run_segment(
        row, col, lhs, rhs, innerDim, res, begin, count);
    res = Op().pmadd(lhs.template packetSegment<LoadMode, Packet>(row, Index(UnrollingIndex - 1), begin, count),
                     pset1<FactorPacket>(rhs.coeff(Index(UnrollingIndex - 1), col)), res);
  }
};

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<RowMajor, 1, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Lhs&>().coeff(0, 0))>>;
  using ValuePacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Rhs&>().coeff(0, 0))>>;
  using Op = conj_helper<FactorPacket, ValuePacket, false, false>;
  static EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                  Index /*innerDim*/, Packet& res) {
    res =
        Op().pmul(pset1<FactorPacket>(lhs.coeff(row, Index(0))), rhs.template packet<LoadMode, Packet>(Index(0), col));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index /*innerDim*/, Packet& res, Index begin,
                                                                Index count) {
    res = Op().pmul(pset1<FactorPacket>(lhs.coeff(row, Index(0))),
                    rhs.template packetSegment<LoadMode, Packet>(Index(0), col, begin, count));
  }
};

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<ColMajor, 1, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Rhs&>().coeff(0, 0))>>;
  using ValuePacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Lhs&>().coeff(0, 0))>>;
  using Op = conj_helper<ValuePacket, FactorPacket, false, false>;
  static EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                  Index /*innerDim*/, Packet& res) {
    res =
        Op().pmul(lhs.template packet<LoadMode, Packet>(row, Index(0)), pset1<FactorPacket>(rhs.coeff(Index(0), col)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index /*innerDim*/, Packet& res, Index begin,
                                                                Index count) {
    res = Op().pmul(lhs.template packetSegment<LoadMode, Packet>(row, Index(0), begin, count),
                    pset1<FactorPacket>(rhs.coeff(Index(0), col)));
  }
};

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<RowMajor, 0, Lhs, Rhs, Packet, LoadMode> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index /*row*/, Index /*col*/, const Lhs& /*lhs*/,
                                                        const Rhs& /*rhs*/, Index /*innerDim*/, Packet& res) {
    res = pset1<Packet>(typename unpacket_traits<Packet>::type(0));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index /*row*/, Index /*col*/, const Lhs& /*lhs*/,
                                                                const Rhs& /*rhs*/, Index /*innerDim*/, Packet& res,
                                                                Index /*begin*/, Index /*count*/) {
    res = pset1<Packet>(typename unpacket_traits<Packet>::type(0));
  }
};

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<ColMajor, 0, Lhs, Rhs, Packet, LoadMode> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index /*row*/, Index /*col*/, const Lhs& /*lhs*/,
                                                        const Rhs& /*rhs*/, Index /*innerDim*/, Packet& res) {
    res = pset1<Packet>(typename unpacket_traits<Packet>::type(0));
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index /*row*/, Index /*col*/, const Lhs& /*lhs*/,
                                                                const Rhs& /*rhs*/, Index /*innerDim*/, Packet& res,
                                                                Index /*begin*/, Index /*count*/) {
    res = pset1<Packet>(typename unpacket_traits<Packet>::type(0));
  }
};

template <typename Packet, typename ReadLhs, typename ReadRhs>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet product_packet_accumulate(Index innerDim, const ReadLhs& lhs,
                                                                       const ReadRhs& rhs) {
  using LhsPacket = decltype(lhs(Index(0)));
  using RhsPacket = decltype(rhs(Index(0)));
  const conj_helper<LhsPacket, RhsPacket, false, false> op;
  Packet res = pset1<Packet>(typename unpacket_traits<Packet>::type(0));
  Index i = 0;
  // Seeding mixed products from their first term preserves single-term signed zeros.
  EIGEN_IF_CONSTEXPR ((!std::is_same<LhsPacket, RhsPacket>::value)) {
    if (innerDim > 0) {
      res = op.pmul(lhs(0), rhs(0));
      i = 1;
    }
  }
  for (; i < innerDim; ++i) res = op.pmadd(lhs(i), rhs(i), res);
  return res;
}

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<RowMajor, Dynamic, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Lhs&>().coeff(0, 0))>>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                        Index innerDim, Packet& res) {
    res = product_packet_accumulate<Packet>(
        innerDim, [&](Index i) { return pset1<FactorPacket>(lhs.coeff(row, i)); },
        [&](Index i) { return rhs.template packet<LoadMode, Packet>(i, col); });
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index innerDim, Packet& res, Index begin, Index count) {
    res = product_packet_accumulate<Packet>(
        innerDim, [&](Index i) { return pset1<FactorPacket>(lhs.coeff(row, i)); },
        [&](Index i) { return rhs.template packetSegment<LoadMode, Packet>(i, col, begin, count); });
  }
};

template <typename Lhs, typename Rhs, typename Packet, int LoadMode>
struct etor_product_packet_impl<ColMajor, Dynamic, Lhs, Rhs, Packet, LoadMode> {
  using FactorPacket = product_operand_packet_t<Packet, remove_all_t<decltype(std::declval<const Rhs&>().coeff(0, 0))>>;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                        Index innerDim, Packet& res) {
    res = product_packet_accumulate<Packet>(
        innerDim, [&](Index i) { return lhs.template packet<LoadMode, Packet>(row, i); },
        [&](Index i) { return pset1<FactorPacket>(rhs.coeff(i, col)); });
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run_segment(Index row, Index col, const Lhs& lhs, const Rhs& rhs,
                                                                Index innerDim, Packet& res, Index begin, Index count) {
    res = product_packet_accumulate<Packet>(
        innerDim, [&](Index i) { return lhs.template packetSegment<LoadMode, Packet>(row, i, begin, count); },
        [&](Index i) { return pset1<FactorPacket>(rhs.coeff(i, col)); });
  }
};

/***************************************************************************
 * Triangular products
 ***************************************************************************/
template <int Mode, bool LhsIsTriangular, typename Lhs, bool LhsIsVector, typename Rhs, bool RhsIsVector>
struct triangular_product_impl;

template <int ProductOrder>
struct diagonal_product_segment_impl;

template <>
struct diagonal_product_segment_impl<OnTheLeft> {
  // The segment as a column, which the segments of dst and coeffs are: the diagonal can be a row vector.
  template <typename DiagonalType, std::enable_if_t<DiagonalType::ColsAtCompileTime == 1, int> = 0>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE auto column(const DiagonalType& diagonal, Index begin, Index size) {
    return diagonal.segment(begin, size);
  }
  template <typename DiagonalType, std::enable_if_t<DiagonalType::ColsAtCompileTime != 1, int> = 0>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE auto column(const DiagonalType& diagonal, Index begin, Index size) {
    return diagonal.segment(begin, size).transpose();
  }
  template <typename DstSegment, typename Coeffs, typename DiagonalType, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstSegment& dst, const Coeffs& coeffs,
                                                        const DiagonalType& diagonal, Index begin, Index /*col*/,
                                                        const Alpha& alpha) {
    dst += alpha * column(diagonal, begin, dst.size()).cwiseProduct(coeffs);
  }
  template <typename DstSegment, typename Coeffs, typename DiagonalType>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void runOverwrite(DstSegment& dst, const Coeffs& coeffs,
                                                                 const DiagonalType& diagonal, Index begin,
                                                                 Index /*col*/) {
    dst = column(diagonal, begin, dst.size()).cwiseProduct(coeffs);
  }
};

template <>
struct diagonal_product_segment_impl<OnTheRight> {
  template <typename DstSegment, typename Coeffs, typename DiagonalType, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(DstSegment& dst, const Coeffs& coeffs,
                                                        const DiagonalType& diagonal, Index /*begin*/, Index col,
                                                        const Alpha& alpha) {
    dst += alpha * (coeffs * vector_evaluator<DiagonalType>(diagonal).coeff(col));
  }
  template <typename DstSegment, typename Coeffs, typename DiagonalType>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void runOverwrite(DstSegment& dst, const Coeffs& coeffs,
                                                                 const DiagonalType& diagonal, Index /*begin*/,
                                                                 Index col) {
    dst = coeffs * vector_evaluator<DiagonalType>(diagonal).coeff(col);
  }
};

template <int Mode, int ProductOrder, typename MatrixType, typename DiagonalType>
struct triangular_diagonal_product_impl {
  using MatrixScalar = typename MatrixType::Scalar;

  template <typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const MatrixType& matrix,
                                                        const DiagonalType& diagonal, const Alpha& alpha) {
    EIGEN_INTERNAL_ASSERT_SIZE_MATCHES_AXIS_MSG(diagonal, matrix, ProductOrder == OnTheLeft, "invalid matrix product");

    const Index rows = matrix.rows();
    const Index cols = matrix.cols();
    for (Index col = 0; col < cols; ++col) {
      EIGEN_IF_CONSTEXPR ((Mode & Upper) == Upper) {
        const Index end = (std::min)(rows, ((Mode & (UnitDiag | ZeroDiag)) ? col : col + 1));
        addStoredSegment(dst, matrix, diagonal, 0, end, col, alpha);
      } else {
        const Index begin = ((Mode & (UnitDiag | ZeroDiag)) ? col + 1 : col);
        addStoredSegment(dst, matrix, diagonal, begin, rows - begin, col, alpha);
      }

      EIGEN_IF_CONSTEXPR ((Mode & UnitDiag) == UnitDiag) {
        if (col < rows) addUnitCoeff(dst, diagonal, col, alpha);
      }
    }
  }

 private:
  template <typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addStoredSegment(Dest& dst, const MatrixType& matrix,
                                                                     const DiagonalType& diagonal, Index begin,
                                                                     Index size, Index col, const Alpha& alpha) {
    if (size <= 0) return;
    auto dstSegment = dst.col(col).segment(begin, size);
    diagonal_product_segment_impl<ProductOrder>::run(dstSegment, matrix.col(col).segment(begin, size), diagonal, begin,
                                                     col, alpha);
  }

  template <typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addUnitCoeff(Dest& dst, const DiagonalType& diagonal, Index index,
                                                                 const Alpha& alpha) {
    EIGEN_IF_CONSTEXPR (ProductOrder == OnTheLeft) {
      dst.coeffRef(index, index) += alpha * (vector_evaluator<DiagonalType>(diagonal).coeff(index) * MatrixScalar(1));
    } else {
      dst.coeffRef(index, index) += alpha * (MatrixScalar(1) * vector_evaluator<DiagonalType>(diagonal).coeff(index));
    }
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, TriangularShape, DenseShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, TriangularShape, DenseShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    triangular_product_impl<Lhs::Mode, true, typename Lhs::MatrixType, false, Rhs, Rhs::ColsAtCompileTime == 1>::run(
        dst, lhs.nestedExpression(), rhs, alpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, DenseShape, TriangularShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, TriangularShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    triangular_product_impl<Rhs::Mode, false, Lhs, Lhs::RowsAtCompileTime == 1, typename Rhs::MatrixType, false>::run(
        dst, lhs, rhs.nestedExpression(), alpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, TriangularShape, DiagonalShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, TriangularShape, DiagonalShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    triangular_diagonal_product_impl<Lhs::Mode, OnTheRight, typename Lhs::MatrixType,
                                     typename Rhs::DiagonalVectorType>::run(dst, lhs.nestedExpression(), rhs.diagonal(),
                                                                            alpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, DiagonalShape, TriangularShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DiagonalShape, TriangularShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    triangular_diagonal_product_impl<Rhs::Mode, OnTheLeft, typename Rhs::MatrixType,
                                     typename Lhs::DiagonalVectorType>::run(dst, rhs.nestedExpression(), lhs.diagonal(),
                                                                            alpha);
  }
};

/***************************************************************************
 * SelfAdjoint products
 ***************************************************************************/
template <typename Lhs, int LhsMode, bool LhsIsVector, typename Rhs, int RhsMode, bool RhsIsVector>
struct selfadjoint_product_impl;

template <int Mode, int ProductOrder, typename MatrixType, typename DiagonalType>
struct selfadjoint_diagonal_product_impl {
  // Accumulating: dst += alpha * (matrix.selfadjointView<Mode>() * diagonal[asDiagonal])
  // (with the diagonal on the right or left as ProductOrder dictates).
  template <typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const MatrixType& matrix,
                                                        const DiagonalType& diagonal, const Alpha& alpha) {
    runImpl<true>(dst, matrix, diagonal, alpha);
  }

  // Overwriting: dst = matrix.selfadjointView<Mode>() * diagonal[asDiagonal].
  // Each output entry is written exactly once, so the caller can skip the
  // dst.setZero() pass that generic_product_impl_base::evalTo would do.
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void runOverwrite(Dest& dst, const MatrixType& matrix,
                                                                 const DiagonalType& diagonal) {
    using Scalar = typename traits<MatrixType>::Scalar;
    runImpl<false>(dst, matrix, diagonal, Scalar(1));
  }

 private:
  // Tile size for the blocked mirror pass. Tuned so that one BlockSize x
  // BlockSize source tile fits comfortably in L1 across common scalar / SIMD
  // combinations: 32x32 of double = 8 KB, of complex<double> = 16 KB, both
  // well under typical 32 KB L1. Smaller tiles leave SIMD work on the table
  // for AVX/AVX-512; larger tiles spill out of L1 on machines with smaller
  // caches.
  static constexpr Index BlockSize = 32;

  // The mirror half writes the strict-other-triangle of dst. The naive
  // per-column form reads matrix.row(col).segment(...) which has stride =
  // leading dimension, so on an N x N source it streams cold cache lines.
  // We walk the mirror in BlockSize x BlockSize tiles instead: off-diagonal
  // tiles use a blocked conjugate-transpose, and the small diagonal tile
  // falls back to the per-column row-strided loop where the working set is
  // L1-hot.
  template <bool Accumulate, typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void runImpl(Dest& dst, const MatrixType& matrix,
                                                            const DiagonalType& diagonal, const Alpha& alpha) {
    EIGEN_INTERNAL_ASSERT_SQUARE_MSG(matrix, "SelfAdjointView is only for squared matrices");
    EIGEN_INTERNAL_ASSERT_SIZE_MATCHES_ROWS_MSG(diagonal, matrix, "invalid matrix product");

    const Index size = matrix.rows();

    // Stored half: one column-strided segment per output column.
    for (Index col = 0; col < size; ++col) {
      EIGEN_IF_CONSTEXPR ((Mode & Upper) == Upper) {
        storedSegment<Accumulate>(dst, matrix, diagonal, 0, col + 1, col, alpha);
      } else {
        storedSegment<Accumulate>(dst, matrix, diagonal, col, size - col, col, alpha);
      }
    }

    // Mirror half.
    for (Index ib = 0; ib < size; ib += BlockSize) {
      const Index ib_end = numext::mini(size, ib + BlockSize);
      const Index br = ib_end - ib;
      EIGEN_IF_CONSTEXPR ((Mode & Upper) == Upper) {
        // Off-diagonal: write strict-lower of dst from strict-upper of source.
        for (Index jb = 0; jb < ib; jb += BlockSize) {
          const Index bc = numext::mini(jb + BlockSize, ib) - jb;
          mirrorBlock<Accumulate>(dst, matrix, diagonal, ib, jb, br, bc, alpha);
        }
        // Diagonal tile: in-tile strict-lower mirror.
        for (Index col = ib; col < ib_end; ++col)
          conjugateSegment<Accumulate>(dst, matrix, diagonal, col + 1, ib_end - col - 1, col, alpha);
      } else {
        // Off-diagonal: write strict-upper of dst from strict-lower of source.
        for (Index jb = ib_end; jb < size; jb += BlockSize) {
          const Index bc = numext::mini(size, jb + BlockSize) - jb;
          mirrorBlock<Accumulate>(dst, matrix, diagonal, ib, jb, br, bc, alpha);
        }
        // Diagonal tile: in-tile strict-upper mirror.
        for (Index col = ib; col < ib_end; ++col)
          conjugateSegment<Accumulate>(dst, matrix, diagonal, ib, col - ib, col, alpha);
      }
    }
  }

  template <bool Accumulate, typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void storedSegment(Dest& dst, const MatrixType& matrix,
                                                                  const DiagonalType& diagonal, Index begin, Index size,
                                                                  Index col, const Alpha& alpha) {
    if (size <= 0) return;
    auto dstSegment = dst.col(col).segment(begin, size);
    auto srcSegment = matrix.col(col).segment(begin, size);
    EIGEN_IF_CONSTEXPR (Accumulate) {
      diagonal_product_segment_impl<ProductOrder>::run(dstSegment, srcSegment, diagonal, begin, col, alpha);
    } else {
      diagonal_product_segment_impl<ProductOrder>::runOverwrite(dstSegment, srcSegment, diagonal, begin, col);
    }
  }

  template <bool Accumulate, typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void conjugateSegment(Dest& dst, const MatrixType& matrix,
                                                                     const DiagonalType& diagonal, Index begin,
                                                                     Index size, Index col, const Alpha& alpha) {
    if (size <= 0) return;
    auto dstSegment = dst.col(col).segment(begin, size);
    auto srcSegment = matrix.row(col).segment(begin, size).conjugate().transpose();
    EIGEN_IF_CONSTEXPR (Accumulate) {
      diagonal_product_segment_impl<ProductOrder>::run(dstSegment, srcSegment, diagonal, begin, col, alpha);
    } else {
      diagonal_product_segment_impl<ProductOrder>::runOverwrite(dstSegment, srcSegment, diagonal, begin, col);
    }
  }

  // dst.block(ib, jb, br, bc) [+= alpha *] matrix.block(jb, ib, bc, br).adjoint() * <diag>,
  // where <diag> scales each output column (OnTheRight) or row (OnTheLeft).
  // Loop bounds in runImpl guarantee br > 0 && bc > 0.
  template <bool Accumulate, typename Dest, typename Alpha>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void mirrorBlock(Dest& dst, const MatrixType& matrix,
                                                                const DiagonalType& diagonal, Index ib, Index jb,
                                                                Index br, Index bc, const Alpha& alpha) {
    auto dstBlock = dst.block(ib, jb, br, bc);
    auto srcAdjoint = matrix.block(jb, ib, bc, br).adjoint();
    EIGEN_IF_CONSTEXPR (ProductOrder == OnTheRight) {
      auto scaled = srcAdjoint * diagonal.segment(jb, bc).asDiagonal();
      EIGEN_IF_CONSTEXPR (Accumulate) {
        dstBlock += alpha * scaled;
      } else {
        dstBlock = scaled;
      }
    } else {
      auto scaled = diagonal.segment(ib, br).asDiagonal() * srcAdjoint;
      EIGEN_IF_CONSTEXPR (Accumulate) {
        dstBlock += alpha * scaled;
      } else {
        dstBlock = scaled;
      }
    }
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, SelfAdjointShape, DenseShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, SelfAdjointShape, DenseShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    selfadjoint_product_impl<typename Lhs::MatrixType, Lhs::Mode, false, Rhs, 0, Rhs::ColsAtCompileTime == 1>::run(
        dst, lhs.nestedExpression(), rhs, alpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, DenseShape, SelfAdjointShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, SelfAdjointShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    selfadjoint_product_impl<Lhs, 0, Lhs::RowsAtCompileTime == 1, typename Rhs::MatrixType, Rhs::Mode, false>::run(
        dst, lhs, rhs.nestedExpression(), alpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, SelfAdjointShape, DiagonalShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, SelfAdjointShape, DiagonalShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  // The "Dense ?= scalar * Product" rewriting rule folds an outer alpha into the
  // SelfAdjointView via SelfAdjointView::operator*(scalar), whose nested
  // expression becomes (matrix * alpha). For complex alpha this is no longer
  // Hermitian — the mirror half of our kernel would produce conj(alpha) on the
  // off-triangle. Strip the scalar factor with blas_traits and re-fold it into
  // the kernel's alpha so the same scalar multiplies every output entry.
  using LhsBlasTraits = blas_traits<typename Lhs::MatrixType>;
  // A named constant, not bool(...): nvcc's front end re-emits that cast as a function type MSVC rejects.
  static constexpr bool ConjLhs = LhsBlasTraits::NeedToConjugate;
  // conjugateIf<false> returns a reference to its argument, which dangles when extract returns by value.
  using ActualLhsMatrixXpr =
      decltype(LhsBlasTraits::extract(std::declval<const typename Lhs::MatrixType&>()).template conjugateIf<ConjLhs>());
  using ActualLhsMatrix = std::conditional_t<std::is_reference<typename LhsBlasTraits::ExtractType>::value,
                                             ActualLhsMatrixXpr, remove_all_t<ActualLhsMatrixXpr>>;
  using ActualLhsMatrixType = remove_all_t<ActualLhsMatrix>;
  using Kernel =
      selfadjoint_diagonal_product_impl<Lhs::Mode, OnTheRight, ActualLhsMatrixType, typename Rhs::DiagonalVectorType>;

  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE ActualLhsMatrix actualLhsMatrix(const typename Lhs::MatrixType& matrix) {
    return LhsBlasTraits::extract(matrix).template conjugateIf<ConjLhs>();
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    EIGEN_IF_CONSTEXPR (LhsBlasTraits::HasScalarFactor) {
      // Folded scalar factor present: zero dst then accumulate at the extracted alpha.
      Scalar factor = LhsBlasTraits::extractScalarFactor(lhs.nestedExpression());
      dst.setZero();
      Kernel::run(dst, actualLhsMatrix(lhs.nestedExpression()), rhs.diagonal(), factor);
    } else {
      // No scalar factor: kernel writes every entry exactly once, skip setZero.
      Kernel::runOverwrite(dst, actualLhsMatrix(lhs.nestedExpression()), rhs.diagonal());
    }
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    Scalar combinedAlpha = alpha * LhsBlasTraits::extractScalarFactor(lhs.nestedExpression());
    Kernel::run(dst, actualLhsMatrix(lhs.nestedExpression()), rhs.diagonal(), combinedAlpha);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, DiagonalShape, SelfAdjointShape, ProductTag>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DiagonalShape, SelfAdjointShape, ProductTag>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  // See note on the SelfAdjointShape, DiagonalShape specialization above for why
  // we extract the scalar factor with blas_traits.
  using RhsBlasTraits = blas_traits<typename Rhs::MatrixType>;
  static constexpr bool ConjRhs = RhsBlasTraits::NeedToConjugate;
  // conjugateIf<false> returns a reference to its argument, which dangles when extract returns by value.
  using ActualRhsMatrixXpr =
      decltype(RhsBlasTraits::extract(std::declval<const typename Rhs::MatrixType&>()).template conjugateIf<ConjRhs>());
  using ActualRhsMatrix = std::conditional_t<std::is_reference<typename RhsBlasTraits::ExtractType>::value,
                                             ActualRhsMatrixXpr, remove_all_t<ActualRhsMatrixXpr>>;
  using ActualRhsMatrixType = remove_all_t<ActualRhsMatrix>;
  using Kernel =
      selfadjoint_diagonal_product_impl<Rhs::Mode, OnTheLeft, ActualRhsMatrixType, typename Lhs::DiagonalVectorType>;

  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE ActualRhsMatrix actualRhsMatrix(const typename Rhs::MatrixType& matrix) {
    return RhsBlasTraits::extract(matrix).template conjugateIf<ConjRhs>();
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    EIGEN_IF_CONSTEXPR (RhsBlasTraits::HasScalarFactor) {
      Scalar factor = RhsBlasTraits::extractScalarFactor(rhs.nestedExpression());
      dst.setZero();
      Kernel::run(dst, actualRhsMatrix(rhs.nestedExpression()), lhs.diagonal(), factor);
    } else {
      Kernel::runOverwrite(dst, actualRhsMatrix(rhs.nestedExpression()), lhs.diagonal());
    }
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                                  const Scalar& alpha) {
    Scalar combinedAlpha = alpha * RhsBlasTraits::extractScalarFactor(rhs.nestedExpression());
    Kernel::run(dst, actualRhsMatrix(rhs.nestedExpression()), lhs.diagonal(), combinedAlpha);
  }
};

/***************************************************************************
 * Products of two triangular or self-adjoint views
 ***************************************************************************/

/** \internal
 * Evaluates a triangular or self-adjoint view into a plain matrix as the product kernels read it, and returns
 * the scalar factor to apply. A factor folded into a self-adjoint view, as in (alpha * A).selfadjointView<Lower>(),
 * would be conjugated on the mirrored triangle by evalTo, so it is extracted first with blas_traits, exactly as
 * the SYMM kernel does. A triangular view densifies exactly and returns 1.
 */
template <typename View, typename Shape = typename evaluator_traits<View>::Shape>
struct densified_view_operand {
  using Scalar = typename View::Scalar;
  template <typename Dense>
  static Scalar run(Dense& dense, const View& view) {
    dense = view;
    return Scalar(1);
  }
};

template <typename View>
struct densified_view_operand<View, SelfAdjointShape> {
  using Scalar = typename View::Scalar;
  using BlasTraits = blas_traits<typename View::MatrixType>;
  static constexpr unsigned int UpLo = unsigned(int(View::Mode) & int(Upper | Lower));
  template <typename Dense>
  static Scalar run(Dense& dense, const View& view) {
    dense = BlasTraits::extract(view.nestedExpression())
                .template conjugateIf<bool(BlasTraits::NeedToConjugate)>()
                .template selfadjointView<UpLo>();
    return BlasTraits::extractScalarFactor(view.nestedExpression());
  }
};

/** \internal
 * Products of two views: one factor is evaluated into a plain dense matrix and the product is re-dispatched to
 * the kernel that keeps the other one structured. The triangular factor is the one kept whenever there is one
 * (TRMM is n^3/2 where SYMM is n^3), so a self-adjoint view is densified when it meets a triangular one, and
 * the right factor is densified otherwise. The structure of the result (Upper * Upper is upper triangular) is
 * not tracked.
 */
template <typename Lhs, typename Rhs, typename LhsShape, typename RhsShape, int ProductTag, bool DensifyRhs>
struct structured_view_product_impl;

template <typename Lhs, typename Rhs, typename LhsShape, typename RhsShape, int ProductTag>
struct structured_view_product_impl<Lhs, Rhs, LhsShape, RhsShape, ProductTag, true>
    : generic_product_impl_base<Lhs, Rhs,
                                structured_view_product_impl<Lhs, Rhs, LhsShape, RhsShape, ProductTag, true>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  using RhsDenseType = typename Rhs::DenseMatrixType;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    RhsDenseType rhsDense(rhs.rows(), rhs.cols());
    const Scalar factor = densified_view_operand<Rhs>::run(rhsDense, rhs);
    generic_product_impl<Lhs, RhsDenseType, LhsShape, DenseShape, ProductTag>::scaleAndAddTo(dst, lhs, rhsDense,
                                                                                             alpha * factor);
  }
};

template <typename Lhs, typename Rhs, typename LhsShape, typename RhsShape, int ProductTag>
struct structured_view_product_impl<Lhs, Rhs, LhsShape, RhsShape, ProductTag, false>
    : generic_product_impl_base<Lhs, Rhs,
                                structured_view_product_impl<Lhs, Rhs, LhsShape, RhsShape, ProductTag, false>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  using LhsDenseType = typename Lhs::DenseMatrixType;

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    LhsDenseType lhsDense(lhs.rows(), lhs.cols());
    const Scalar factor = densified_view_operand<Lhs>::run(lhsDense, lhs);
    generic_product_impl<LhsDenseType, Rhs, DenseShape, RhsShape, ProductTag>::scaleAndAddTo(dst, lhsDense, rhs,
                                                                                             alpha * factor);
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, TriangularShape, TriangularShape, ProductTag>
    : structured_view_product_impl<Lhs, Rhs, TriangularShape, TriangularShape, ProductTag, true> {};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, TriangularShape, SelfAdjointShape, ProductTag>
    : structured_view_product_impl<Lhs, Rhs, TriangularShape, SelfAdjointShape, ProductTag, true> {};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, SelfAdjointShape, TriangularShape, ProductTag>
    : structured_view_product_impl<Lhs, Rhs, SelfAdjointShape, TriangularShape, ProductTag, false> {};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, SelfAdjointShape, SelfAdjointShape, ProductTag>
    : structured_view_product_impl<Lhs, Rhs, SelfAdjointShape, SelfAdjointShape, ProductTag, true> {};

/***************************************************************************
 * Diagonal products
 ***************************************************************************/

template <typename MatrixType, typename DiagonalType, typename Derived, int ProductOrder>
struct diagonal_product_evaluator_base : evaluator_base<Derived> {
  using Scalar = typename Derived::Scalar;

 public:
  enum {
    CoeffReadCost = int(NumTraits<Scalar>::MulCost) + int(evaluator<MatrixType>::CoeffReadCost) +
                    int(evaluator<DiagonalType>::CoeffReadCost),

    MatrixFlags = evaluator<MatrixType>::Flags,
    DiagFlags = vector_evaluator<DiagonalType>::Flags,

    StorageOrder_ = (Derived::MaxRowsAtCompileTime == 1 && Derived::MaxColsAtCompileTime != 1)   ? RowMajor
                    : (Derived::MaxColsAtCompileTime == 1 && Derived::MaxRowsAtCompileTime != 1) ? ColMajor
                    : MatrixFlags & RowMajorBit                                                  ? RowMajor
                                                                                                 : ColMajor,
    SameStorageOrder_ = int(StorageOrder_) == ((MatrixFlags & RowMajorBit) ? RowMajor : ColMajor),

    ScalarAccessOnDiag_ = !((int(StorageOrder_) == ColMajor && int(ProductOrder) == OnTheLeft) ||
                            (int(StorageOrder_) == RowMajor && int(ProductOrder) == OnTheRight)),
    SameTypes_ = std::is_same<typename MatrixType::Scalar, typename DiagonalType::Scalar>::value,
    // FIXME currently we need same types, but in the future the next rule should be the one
    // Vectorizable_ = bool(int(MatrixFlags)&PacketAccessBit) && ((!_PacketOnDiag) || (SameTypes_ &&
    // bool(int(DiagFlags)&PacketAccessBit))),
    Vectorizable_ = bool(int(MatrixFlags) & PacketAccessBit) && SameTypes_ &&
                    (SameStorageOrder_ || (MatrixFlags & LinearAccessBit) == LinearAccessBit) &&
                    (ScalarAccessOnDiag_ || (bool(int(DiagFlags) & PacketAccessBit))),
    LinearAccessMask_ =
        (MatrixType::RowsAtCompileTime == 1 || MatrixType::ColsAtCompileTime == 1) ? LinearAccessBit : 0,
    // The packets run along StorageOrder_, the order the product expression reports. It is not the order of the matrix
    // when a diagonal of maximum size 1 makes the product a vector.
    Flags = ((HereditaryBits | LinearAccessMask_) & ~RowMajorBit & static_cast<unsigned int>(MatrixFlags)) |
            (int(StorageOrder_) == RowMajor ? RowMajorBit : 0) | (Vectorizable_ ? PacketAccessBit : 0),
    Alignment = evaluator<MatrixType>::Alignment,

    AsScalarProduct =
        (DiagonalType::SizeAtCompileTime == 1) ||
        (DiagonalType::SizeAtCompileTime == Dynamic && MatrixType::RowsAtCompileTime == 1 &&
         ProductOrder == OnTheLeft) ||
        (DiagonalType::SizeAtCompileTime == Dynamic && MatrixType::ColsAtCompileTime == 1 && ProductOrder == OnTheRight)
  };

  EIGEN_DEVICE_FUNC diagonal_product_evaluator_base(const MatrixType& mat, const DiagonalType& diag)
      : m_diagImpl(diag), m_matImpl(mat) {
    EIGEN_INTERNAL_CHECK_COST_VALUE(NumTraits<Scalar>::MulCost);
    EIGEN_INTERNAL_CHECK_COST_VALUE(CoeffReadCost);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const Scalar coeff(Index idx) const {
    using DiagonalFirst = bool_constant<
        ProductOrder == OnTheLeft ||
        functor_is_commutative<scalar_product_op<typename MatrixType::Scalar, typename DiagonalType::Scalar>>::value>;
    return coeff_impl(idx, DiagonalFirst());
  }

 protected:
  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar coeff_impl(Index idx, std::true_type) const {
    EIGEN_IF_CONSTEXPR (AsScalarProduct)
      return m_diagImpl.coeff(0) * m_matImpl.coeff(idx);
    else
      return m_diagImpl.coeff(idx) * m_matImpl.coeff(idx);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar coeff_impl(Index idx, std::false_type) const {
    EIGEN_IF_CONSTEXPR (AsScalarProduct)
      return m_matImpl.coeff(idx) * m_diagImpl.coeff(0);
    else
      return m_matImpl.coeff(idx) * m_diagImpl.coeff(idx);
  }

  // The matrix packets run along the product's order. Where that is not the order of the matrix (Vectorizable_ then
  // requires linear access), the matrix is read by linear index: its two-index packet runs along its own order, and
  // an expression that checks bounds, such as a cast, rejects it.
  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType mat_packet(Index row, Index col, std::true_type) const {
    return m_matImpl.template packet<LoadMode, PacketType>(row, col);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType mat_packet(Index row, Index col, std::false_type) const {
    return m_matImpl.template packet<LoadMode, PacketType>(int(StorageOrder_) == RowMajor ? col : row);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType mat_packet_segment(Index row, Index col, Index begin, Index count,
                                                    std::true_type) const {
    return m_matImpl.template packetSegment<LoadMode, PacketType>(row, col, begin, count);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType mat_packet_segment(Index row, Index col, Index begin, Index count,
                                                    std::false_type) const {
    return m_matImpl.template packetSegment<LoadMode, PacketType>(int(StorageOrder_) == RowMajor ? col : row, begin,
                                                                  count);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet_impl(Index row, Index col, Index id, std::true_type) const {
    return internal::pmul(mat_packet<LoadMode, PacketType>(row, col, bool_constant<bool(SameStorageOrder_)>()),
                          internal::pset1<PacketType>(m_diagImpl.coeff(id)));
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet_impl(Index row, Index col, Index id, std::false_type) const {
    enum { DiagonalPacketLoadMode = plain_enum_min(LoadMode, int(evaluator<DiagonalType>::Alignment)) };
    return internal::pmul(mat_packet<LoadMode, PacketType>(row, col, bool_constant<bool(SameStorageOrder_)>()),
                          m_diagImpl.template packet<DiagonalPacketLoadMode, PacketType>(id));
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet_segment_impl(Index row, Index col, Index id, Index begin, Index count,
                                                     std::true_type) const {
    return internal::pmul(
        mat_packet_segment<LoadMode, PacketType>(row, col, begin, count, bool_constant<bool(SameStorageOrder_)>()),
        internal::pset1<PacketType>(m_diagImpl.coeff(id)));
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet_segment_impl(Index row, Index col, Index id, Index begin, Index count,
                                                     std::false_type) const {
    enum { DiagonalPacketLoadMode = plain_enum_min(LoadMode, int(evaluator<DiagonalType>::Alignment)) };
    return internal::pmul(
        mat_packet_segment<LoadMode, PacketType>(row, col, begin, count, bool_constant<bool(SameStorageOrder_)>()),
        m_diagImpl.template packetSegment<DiagonalPacketLoadMode, PacketType>(id, begin, count));
  }

  vector_evaluator<DiagonalType> m_diagImpl;
  evaluator<MatrixType> m_matImpl;
};

// diagonal * dense
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, DiagonalShape, DenseShape>
    : diagonal_product_evaluator_base<Rhs, typename Lhs::DiagonalVectorType, Product<Lhs, Rhs, LazyProduct>,
                                      OnTheLeft> {
  using Base =
      diagonal_product_evaluator_base<Rhs, typename Lhs::DiagonalVectorType, Product<Lhs, Rhs, LazyProduct>, OnTheLeft>;
  using Base::coeff;
  using Base::m_diagImpl;
  using Base::m_matImpl;
  using Scalar = typename Base::Scalar;

  using XprType = Product<Lhs, Rhs, ProductKind>;
  using PlainObject = typename XprType::PlainObject;

  static constexpr int StorageOrder = Base::StorageOrder_;
  using IsRowMajor_t = bool_constant<StorageOrder == RowMajor>;

  EIGEN_DEVICE_FUNC constexpr explicit product_evaluator(const XprType& xpr) : Base(xpr.rhs(), xpr.lhs().diagonal()) {}

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const Scalar coeff(Index row, Index col) const {
    return m_diagImpl.coeff(row) * m_matImpl.coeff(row, col);
  }

#ifndef EIGEN_GPUCC
  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet(Index row, Index col) const {
    // FIXME: NVCC used to complain about the template keyword, but we have to check whether this is still the case.
    // See also similar calls below.
    return this->template packet_impl<LoadMode, PacketType>(row, col, row, IsRowMajor_t());
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet(Index idx) const {
    return packet<LoadMode, PacketType>(int(StorageOrder) == ColMajor ? idx : 0,
                                        int(StorageOrder) == ColMajor ? 0 : idx);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packetSegment(Index row, Index col, Index begin, Index count) const {
    // FIXME: NVCC used to complain about the template keyword, but we have to check whether this is still the case.
    // See also similar calls below.
    return this->template packet_segment_impl<LoadMode, PacketType>(row, col, row, begin, count, IsRowMajor_t());
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packetSegment(Index idx, Index begin, Index count) const {
    return packetSegment<LoadMode, PacketType>(StorageOrder == ColMajor ? idx : 0, StorageOrder == ColMajor ? 0 : idx,
                                               begin, count);
  }
#endif
};

// dense * diagonal
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, DenseShape, DiagonalShape>
    : diagonal_product_evaluator_base<Lhs, typename Rhs::DiagonalVectorType, Product<Lhs, Rhs, LazyProduct>,
                                      OnTheRight> {
  using Base = diagonal_product_evaluator_base<Lhs, typename Rhs::DiagonalVectorType, Product<Lhs, Rhs, LazyProduct>,
                                               OnTheRight>;
  using Base::coeff;
  using Base::m_diagImpl;
  using Base::m_matImpl;
  using Scalar = typename Base::Scalar;

  using XprType = Product<Lhs, Rhs, ProductKind>;
  using PlainObject = typename XprType::PlainObject;

  static constexpr int StorageOrder = Base::StorageOrder_;
  using IsColMajor_t = bool_constant<StorageOrder == ColMajor>;

  EIGEN_DEVICE_FUNC constexpr explicit product_evaluator(const XprType& xpr) : Base(xpr.lhs(), xpr.rhs().diagonal()) {}

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const Scalar coeff(Index row, Index col) const {
    return m_matImpl.coeff(row, col) * m_diagImpl.coeff(col);
  }

#ifndef EIGEN_GPUCC
  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet(Index row, Index col) const {
    return this->template packet_impl<LoadMode, PacketType>(row, col, col, IsColMajor_t());
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packet(Index idx) const {
    return packet<LoadMode, PacketType>(StorageOrder == ColMajor ? idx : 0, StorageOrder == ColMajor ? 0 : idx);
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packetSegment(Index row, Index col, Index begin, Index count) const {
    return this->template packet_segment_impl<LoadMode, PacketType>(row, col, col, begin, count, IsColMajor_t());
  }

  template <int LoadMode, typename PacketType>
  EIGEN_STRONG_INLINE PacketType packetSegment(Index idx, Index begin, Index count) const {
    return packetSegment<LoadMode, PacketType>(StorageOrder == ColMajor ? idx : 0, StorageOrder == ColMajor ? 0 : idx,
                                               begin, count);
  }
#endif
};

template <typename MatrixScalar, typename DiagonalScalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE auto diagonal_product_coeff(const MatrixScalar& matrix,
                                                                  const DiagonalScalar& diagonal, true_type)
    -> decltype(diagonal * matrix) {
  return diagonal * matrix;
}

template <typename MatrixScalar, typename DiagonalScalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE auto diagonal_product_coeff(const MatrixScalar& matrix,
                                                                  const DiagonalScalar& diagonal, false_type)
    -> decltype(matrix * diagonal) {
  return matrix * diagonal;
}

// Lazy evaluators for triangular/selfadjoint × diagonal products.
//
// The triangular-assignment dispatcher in TriangularMatrix.h routes
// `triangularView() ?= structured * diagonal` through call_triangular_assignment_loop,
// which constructs an evaluator over the Product expression. Without these
// specializations, evaluator<Product<TriangularView, Diagonal>> falls back to the
// default product_evaluator that materializes a full PlainObject — defeating the
// triangular-aware dispatcher. The kernel reads only the destination's active
// triangle one coefficient at a time, so a coeff()-only evaluator avoids the
// temporary at no loss in functionality.

template <int Mode, int ProductOrder, typename MatrixType, typename DiagonalType, typename ProductXpr>
struct triangular_diagonal_product_lazy_evaluator_base : evaluator_base<ProductXpr> {
  using Scalar = typename ProductXpr::Scalar;
  using DiagonalOnLeft = bool_constant<ProductOrder == OnTheLeft>;
  using MatrixScalar = typename MatrixType::Scalar;

  enum {
    CoeffReadCost = int(NumTraits<Scalar>::MulCost) + int(evaluator<MatrixType>::CoeffReadCost) +
                    int(evaluator<DiagonalType>::CoeffReadCost),
    // The storage order is the one the product expression reports. It is not the order of the matrix when a diagonal
    // of maximum size 1 makes the product a vector.
    Flags = (HereditaryBits & ~RowMajorBit & static_cast<unsigned int>(evaluator<MatrixType>::Flags)) |
            (int(traits<ProductXpr>::Flags) & RowMajorBit),
    Alignment = 0
  };

  EIGEN_DEVICE_FUNC triangular_diagonal_product_lazy_evaluator_base(const MatrixType& mat, const DiagonalType& diag)
      : m_diagImpl(diag), m_matImpl(mat) {}

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar coeff(Index row, Index col) const {
    const bool inActive = ((Mode & Upper) == Upper) ? (row <= col) : (row >= col);
    if (!inActive) return Scalar(0);
    if (row == col) {
      EIGEN_IF_CONSTEXPR ((Mode & UnitDiag) == UnitDiag) {
        return Scalar(diagonal_product_coeff(MatrixScalar(1), m_diagImpl.coeff(row), DiagonalOnLeft()));
      }
      EIGEN_IF_CONSTEXPR ((Mode & ZeroDiag) == ZeroDiag) return Scalar(0);
    }
    return Scalar(diagonal_product_coeff(m_matImpl.coeff(row, col),
                                         m_diagImpl.coeff(ProductOrder == OnTheLeft ? row : col), DiagonalOnLeft()));
  }

 protected:
  vector_evaluator<DiagonalType> m_diagImpl;
  evaluator<MatrixType> m_matImpl;
};

// Triangular × Diagonal
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, TriangularShape, DiagonalShape>
    : triangular_diagonal_product_lazy_evaluator_base<Lhs::Mode, OnTheRight, typename Lhs::MatrixType,
                                                      typename Rhs::DiagonalVectorType,
                                                      Product<Lhs, Rhs, ProductKind>> {
  using XprType = Product<Lhs, Rhs, ProductKind>;
  using Base = triangular_diagonal_product_lazy_evaluator_base<Lhs::Mode, OnTheRight, typename Lhs::MatrixType,
                                                               typename Rhs::DiagonalVectorType, XprType>;

  EIGEN_DEVICE_FUNC explicit product_evaluator(const XprType& xpr)
      : Base(xpr.lhs().nestedExpression(), xpr.rhs().diagonal()) {}
};

// Diagonal × Triangular
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, DiagonalShape, TriangularShape>
    : triangular_diagonal_product_lazy_evaluator_base<Rhs::Mode, OnTheLeft, typename Rhs::MatrixType,
                                                      typename Lhs::DiagonalVectorType,
                                                      Product<Lhs, Rhs, ProductKind>> {
  using XprType = Product<Lhs, Rhs, ProductKind>;
  using Base = triangular_diagonal_product_lazy_evaluator_base<Rhs::Mode, OnTheLeft, typename Rhs::MatrixType,
                                                               typename Lhs::DiagonalVectorType, XprType>;

  EIGEN_DEVICE_FUNC explicit product_evaluator(const XprType& xpr)
      : Base(xpr.rhs().nestedExpression(), xpr.lhs().diagonal()) {}
};

// Dense SelfAdjointView statically rejects the Upper|Lower mode (only one half is stored), so the
// off-stored coefficient is always reconstructed by conjugating its mirror.
template <int Mode, int ProductOrder, typename MatrixType, typename DiagonalType, typename ProductXpr,
          bool Materialize =
              NumTraits<typename MatrixType::Scalar>::IsComplex && blas_traits<MatrixType>::HasScalarFactor>
struct selfadjoint_diagonal_product_lazy_evaluator_base : evaluator_base<ProductXpr> {
  using Scalar = typename ProductXpr::Scalar;
  using MatrixScalar = typename MatrixType::Scalar;
  using DiagonalOnLeft = bool_constant<ProductOrder == OnTheLeft>;

  enum {
    CoeffReadCost = int(NumTraits<Scalar>::MulCost) + int(evaluator<MatrixType>::CoeffReadCost) +
                    int(evaluator<DiagonalType>::CoeffReadCost),
    // The storage order is the one the product expression reports. It is not the order of the matrix when a diagonal
    // of maximum size 1 makes the product a vector.
    Flags = (HereditaryBits & ~RowMajorBit & static_cast<unsigned int>(evaluator<MatrixType>::Flags)) |
            (int(traits<ProductXpr>::Flags) & RowMajorBit),
    Alignment = 0
  };

  EIGEN_DEVICE_FUNC selfadjoint_diagonal_product_lazy_evaluator_base(const ProductXpr&, const MatrixType& mat,
                                                                     const DiagonalType& diag)
      : m_diagImpl(diag), m_matImpl(mat) {}

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar coeff(Index row, Index col) const {
    const bool storedHere = ((Mode & Upper) == Upper) ? (row <= col) : (row >= col);
    const MatrixScalar matCoeff =
        storedHere ? MatrixScalar(m_matImpl.coeff(row, col)) : MatrixScalar(numext::conj(m_matImpl.coeff(col, row)));
    return Scalar(
        diagonal_product_coeff(matCoeff, m_diagImpl.coeff(ProductOrder == OnTheLeft ? row : col), DiagonalOnLeft()));
  }

 protected:
  vector_evaluator<DiagonalType> m_diagImpl;
  evaluator<MatrixType> m_matImpl;
};

// Extract complex factors before conjugating mirrored entries; the temporary also protects nested aliases.
// The parameter is not named XprType: MSVC lets the dependent base's XprType (an EvalToTemp) hide it.
template <int Mode, int ProductOrder, typename MatrixType, typename DiagonalType, typename ProductXpr>
struct selfadjoint_diagonal_product_lazy_evaluator_base<Mode, ProductOrder, MatrixType, DiagonalType, ProductXpr, true>
    : evaluator<EvalToTemp<Product<typename ProductXpr::Lhs, typename ProductXpr::Rhs, DefaultProduct>>> {
  using DefaultProductType = Product<typename ProductXpr::Lhs, typename ProductXpr::Rhs, DefaultProduct>;
  using Base = evaluator<EvalToTemp<DefaultProductType>>;
  EIGEN_DEVICE_FUNC selfadjoint_diagonal_product_lazy_evaluator_base(const ProductXpr& xpr, const MatrixType&,
                                                                     const DiagonalType&)
      : Base(DefaultProductType(xpr.lhs(), xpr.rhs())) {}
};

// SelfAdjoint × Diagonal
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, SelfAdjointShape, DiagonalShape>
    : selfadjoint_diagonal_product_lazy_evaluator_base<Lhs::Mode, OnTheRight, typename Lhs::MatrixType,
                                                       typename Rhs::DiagonalVectorType,
                                                       Product<Lhs, Rhs, ProductKind>> {
  using XprType = Product<Lhs, Rhs, ProductKind>;
  using Base = selfadjoint_diagonal_product_lazy_evaluator_base<Lhs::Mode, OnTheRight, typename Lhs::MatrixType,
                                                                typename Rhs::DiagonalVectorType, XprType>;

  EIGEN_DEVICE_FUNC explicit product_evaluator(const XprType& xpr)
      : Base(xpr, xpr.lhs().nestedExpression(), xpr.rhs().diagonal()) {}
};

// Diagonal × SelfAdjoint
template <typename Lhs, typename Rhs, int ProductKind, int ProductTag>
struct product_evaluator<Product<Lhs, Rhs, ProductKind>, ProductTag, DiagonalShape, SelfAdjointShape>
    : selfadjoint_diagonal_product_lazy_evaluator_base<Rhs::Mode, OnTheLeft, typename Rhs::MatrixType,
                                                       typename Lhs::DiagonalVectorType,
                                                       Product<Lhs, Rhs, ProductKind>> {
  using XprType = Product<Lhs, Rhs, ProductKind>;
  using Base = selfadjoint_diagonal_product_lazy_evaluator_base<Rhs::Mode, OnTheLeft, typename Rhs::MatrixType,
                                                                typename Lhs::DiagonalVectorType, XprType>;

  EIGEN_DEVICE_FUNC explicit product_evaluator(const XprType& xpr)
      : Base(xpr, xpr.rhs().nestedExpression(), xpr.lhs().diagonal()) {}
};

// Fallback for indexed products whose operand shape has no direct accumulator.
template <typename Lhs, typename Rhs, typename Derived>
struct product_accumulate_through_temporary {
  template <typename Dest>
  static EIGEN_DEVICE_FUNC void addTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    typename Product<Lhs, Rhs>::PlainObject tmp(lhs.rows(), rhs.cols());
    Derived::evalTo(tmp, lhs, rhs);
    dst += tmp;
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    typename Product<Lhs, Rhs>::PlainObject tmp(lhs.rows(), rhs.cols());
    Derived::evalTo(tmp, lhs, rhs);
    dst -= tmp;
  }
};

template <typename Lhs, typename Rhs, typename Derived, typename MatrixShape>
struct indexed_product_accumulation : product_accumulate_through_temporary<Lhs, Rhs, Derived> {};

template <typename Lhs, typename Rhs, typename Derived>
struct indexed_product_accumulation<Lhs, Rhs, Derived, DenseShape> {
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void addTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    Derived::accumulate(dst, lhs, rhs, add_assign_op<typename Dest::Scalar, typename Product<Lhs, Rhs>::Scalar>());
  }

  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    Derived::accumulate(dst, lhs, rhs, sub_assign_op<typename Dest::Scalar, typename Product<Lhs, Rhs>::Scalar>());
  }
};

template <typename Lhs, typename Rhs, typename Derived>
struct indexed_product_accumulation<Lhs, Rhs, Derived, TriangularShape>
    : indexed_product_accumulation<Lhs, Rhs, Derived, DenseShape> {};

template <typename Lhs, typename Rhs, typename Derived>
struct indexed_product_accumulation<Lhs, Rhs, Derived, SelfAdjointShape>
    : indexed_product_accumulation<Lhs, Rhs, Derived, DenseShape> {};

template <int Side, bool Transposed, typename Dest, typename Indices, typename Expression, typename Func>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void indexed_matrix_update(Dest& dst, const Indices& indices,
                                                                 const Expression& xpr, const Func& func) {
  using MatrixType = typename nested_eval<Expression, 1>::type;
  using MatrixTypeCleaned = remove_all_t<MatrixType>;
  MatrixType mat(xpr);
  // An inner-dimension permutation reuses its index expression for every outer vector.
  typename nested_eval<Indices, Dynamic>::type actualIndices(indices);
  const Index n = Side == OnTheLeft ? mat.rows() : mat.cols();
  EIGEN_IF_CONSTEXPR (bool(Dest::IsRowMajor) == bool(MatrixTypeCleaned::IsRowMajor) &&
                      bool(Dest::IsRowMajor) == (Side == OnTheRight)) {
    for (Index j = 0; j < (Side == OnTheLeft ? mat.cols() : mat.rows()); ++j) {
      auto target = dst.template subVector < Side == OnTheLeft ? Vertical : Horizontal > (j);
      const auto source = mat.template subVector < Side == OnTheLeft ? Vertical : Horizontal > (j);
      for (Index i = 0; i < n; ++i) {
        const Index p = actualIndices.coeff(i);
        func.assignCoeff(target.coeffRef(((Side == OnTheLeft) ^ Transposed) ? p : i),
                         source.coeff(((Side == OnTheRight) ^ Transposed) ? p : i));
      }
    }
  } else {
    for (Index i = 0; i < n; ++i) {
      const Index p = actualIndices.coeff(i);
      auto target = dst.template subVector < Side == OnTheLeft
                        ? Horizontal
                        : Vertical > (((Side == OnTheLeft) ^ Transposed) ? p : i);
      const auto source = mat.template subVector < Side == OnTheLeft
                              ? Horizontal
                              : Vertical > (((Side == OnTheRight) ^ Transposed) ? p : i);
      call_assignment_no_alias(target, source, func);
    }
  }
}

/***************************************************************************
 * Products with permutation matrices
 ***************************************************************************/

/** \internal
 * \class permutation_matrix_product
 * Internal helper class implementing the product between a permutation matrix and a matrix.
 * This class is specialized for DenseShape, TriangularShape and SelfAdjointShape below and for SparseShape in
 * SparseCore/SparsePermutation.h.
 * The generic_product_impl cells for PermutationShape accept any operand shape, so the primary template
 * turns a missing specialization into a static assertion instead of an incomplete-type error.
 */
template <typename ExpressionType, int Side, bool Transposed, typename ExpressionShape>
struct permutation_matrix_product {
  template <typename Dest, typename PermutationType>
  static EIGEN_DEVICE_FUNC void run(Dest&, const PermutationType&, const ExpressionType&) {
    static_assert(std::is_same<ExpressionShape, DenseShape>::value,
                  "PERMUTATION_PRODUCTS_ARE_NOT_IMPLEMENTED_FOR_THIS_OPERAND_SHAPE");
  }
};

template <typename ExpressionType, int Side, bool Transposed>
struct permutation_matrix_product<ExpressionType, Side, Transposed, DenseShape> {
  using MatrixType = typename nested_eval<ExpressionType, 1>::type;
  using MatrixTypeCleaned = remove_all_t<MatrixType>;

  template <typename Dest, typename Indices, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Indices& indices,
                                                               const ExpressionType& xpr, const Func& func) {
    indexed_matrix_update<Side, Transposed>(dst, indices, xpr, func);
  }

  template <typename Dest, typename PermutationType>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const PermutationType& perm,
                                                        const ExpressionType& xpr) {
    MatrixType mat(xpr);
    const Index n = Side == OnTheLeft ? mat.rows() : mat.cols();
    // FIXME we need an is_same for expression that is not sensitive to constness. For instance
    // is_same_xpr<Block<const Matrix>, Block<Matrix> >::value should be true.
    // if(std::is_same<MatrixTypeCleaned,Dest>::value && extract_data(dst) == extract_data(mat))
    if (is_same_dense(dst, mat)) {
      // apply the permutation inplace
      Matrix<bool, PermutationType::RowsAtCompileTime, 1, 0, PermutationType::MaxRowsAtCompileTime> mask(perm.size());
      mask.fill(false);
      Index r = 0;
      while (r < perm.size()) {
        // search for the next seed
        while (r < perm.size() && mask[r]) r++;
        if (r >= perm.size()) break;
        // we got one, let's follow it until we are back to the seed
        Index k0 = r++;
        Index kPrev = k0;
        mask.coeffRef(k0) = true;
        for (Index k = perm.indices().coeff(k0); k != k0; k = perm.indices().coeff(k)) {
          Block<Dest, Side == OnTheLeft ? 1 : Dest::RowsAtCompileTime,
                Side == OnTheRight ? 1 : Dest::ColsAtCompileTime>(dst, k)
              .swap(Block < Dest, Side == OnTheLeft ? 1 : Dest::RowsAtCompileTime,
                    Side == OnTheRight
                        ? 1
                        : Dest::ColsAtCompileTime > (dst, ((Side == OnTheLeft) ^ Transposed) ? k0 : kPrev));

          mask.coeffRef(k) = true;
          kPrev = k;
        }
      }
    } else {
      for (Index i = 0; i < n; ++i) {
        Block<Dest, Side == OnTheLeft ? 1 : Dest::RowsAtCompileTime, Side == OnTheRight ? 1 : Dest::ColsAtCompileTime>(
            dst, ((Side == OnTheLeft) ^ Transposed) ? perm.indices().coeff(i) : i)

            =

                Block < const MatrixTypeCleaned,
            Side == OnTheLeft ? 1 : MatrixTypeCleaned::RowsAtCompileTime,
            Side == OnTheRight ? 1
                               : MatrixTypeCleaned::ColsAtCompileTime >
                                     (mat, ((Side == OnTheRight) ^ Transposed) ? perm.indices().coeff(i) : i);
      }
    }
  }
};

/** \internal
 * Permutation products with a triangular or self-adjoint operand: the operand is evaluated into a plain dense
 * matrix (its implicit unit diagonal, zeros and mirrored half included) and the dense kernel permutes that into
 * dst. The result is dense; the permuted structure is not tracked.
 */
template <typename ExpressionType, int Side, bool Transposed>
struct permutation_densified_matrix_product {
  using DenseType = typename ExpressionType::DenseMatrixType;

  template <typename Dest, typename Indices, typename Func>
  static EIGEN_DEVICE_FUNC void accumulate(Dest& dst, const Indices& indices, const ExpressionType& xpr,
                                           const Func& func) {
    const DenseType dense(xpr);
    indexed_matrix_update<Side, Transposed>(dst, indices, dense, func);
  }

  template <typename Dest, typename PermutationType>
  static EIGEN_DEVICE_FUNC void run(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    const DenseType dense(xpr);
    permutation_matrix_product<DenseType, Side, Transposed, DenseShape>::run(dst, perm, dense);
  }
};

template <typename ExpressionType, int Side, bool Transposed>
struct permutation_matrix_product<ExpressionType, Side, Transposed, TriangularShape>
    : permutation_densified_matrix_product<ExpressionType, Side, Transposed> {};

// The scalar factor of a self-adjoint view, folded in from s * (A.selfadjointView() * P), scales the whole view as
// in the other self-adjoint products, not only its stored triangle.
template <typename ExpressionType, int Side, bool Transposed>
struct permutation_matrix_product<ExpressionType, Side, Transposed, SelfAdjointShape> {
  using DenseType = typename ExpressionType::DenseMatrixType;

  template <typename Dest, typename Indices, typename Func>
  static void accumulate(Dest& dst, const Indices& indices, const ExpressionType& xpr, const Func& func) {
    DenseType dense(xpr.rows(), xpr.cols());
    const typename ExpressionType::Scalar factor = densified_view_operand<ExpressionType>::run(dense, xpr);
    EIGEN_IF_CONSTEXPR (blas_traits<typename ExpressionType::MatrixType>::HasScalarFactor) dense *= factor;
    indexed_matrix_update<Side, Transposed>(dst, indices, dense, func);
  }

  template <typename Dest, typename PermutationType>
  static void run(Dest& dst, const PermutationType& perm, const ExpressionType& xpr) {
    DenseType dense(xpr.rows(), xpr.cols());
    const typename ExpressionType::Scalar factor = densified_view_operand<ExpressionType>::run(dense, xpr);
    EIGEN_IF_CONSTEXPR (blas_traits<typename ExpressionType::MatrixType>::HasScalarFactor) dense *= factor;
    permutation_matrix_product<DenseType, Side, Transposed, DenseShape>::run(dst, perm, dense);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, PermutationShape, MatrixShape, ProductTag>
    : indexed_product_accumulation<Lhs, Rhs, generic_product_impl<Lhs, Rhs, PermutationShape, MatrixShape, ProductTag>,
                                   MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                               const Func& func) {
    permutation_matrix_product<Rhs, OnTheLeft, false, MatrixShape>::accumulate(dst, lhs.indices(), rhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    permutation_matrix_product<Rhs, OnTheLeft, false, MatrixShape>::run(dst, lhs, rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, MatrixShape, PermutationShape, ProductTag>
    : indexed_product_accumulation<Lhs, Rhs, generic_product_impl<Lhs, Rhs, MatrixShape, PermutationShape, ProductTag>,
                                   MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                               const Func& func) {
    permutation_matrix_product<Lhs, OnTheRight, false, MatrixShape>::accumulate(dst, rhs.indices(), lhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    permutation_matrix_product<Lhs, OnTheRight, false, MatrixShape>::run(dst, rhs, lhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Inverse<Lhs>, Rhs, PermutationShape, MatrixShape, ProductTag>
    : indexed_product_accumulation<Inverse<Lhs>, Rhs,
                                   generic_product_impl<Inverse<Lhs>, Rhs, PermutationShape, MatrixShape, ProductTag>,
                                   MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Inverse<Lhs>& lhs, const Rhs& rhs,
                                                               const Func& func) {
    permutation_matrix_product<Rhs, OnTheLeft, true, MatrixShape>::accumulate(dst, lhs.nestedExpression().indices(),
                                                                              rhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Inverse<Lhs>& lhs, const Rhs& rhs) {
    permutation_matrix_product<Rhs, OnTheLeft, true, MatrixShape>::run(dst, lhs.nestedExpression(), rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Inverse<Rhs>, MatrixShape, PermutationShape, ProductTag>
    : indexed_product_accumulation<Lhs, Inverse<Rhs>,
                                   generic_product_impl<Lhs, Inverse<Rhs>, MatrixShape, PermutationShape, ProductTag>,
                                   MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Inverse<Rhs>& rhs,
                                                               const Func& func) {
    permutation_matrix_product<Lhs, OnTheRight, true, MatrixShape>::accumulate(dst, rhs.nestedExpression().indices(),
                                                                               lhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Inverse<Rhs>& rhs) {
    permutation_matrix_product<Lhs, OnTheRight, true, MatrixShape>::run(dst, rhs.nestedExpression(), lhs);
  }
};

/***************************************************************************
 * Products with transpositions matrices
 ***************************************************************************/

// Overwrite can apply swaps in place; compound updates must preserve the original source.
template <typename Lhs, typename Rhs, typename DstScalar, typename SrcScalar>
struct assignment_assume_aliasing<Product<Lhs, Rhs, AliasFreeProduct>, add_assign_op<DstScalar, SrcScalar>>
    : bool_constant<evaluator_assume_aliasing<Product<Lhs, Rhs, AliasFreeProduct>>::value ||
                    std::is_same<typename evaluator_traits<Lhs>::Shape, TranspositionsShape>::value ||
                    std::is_same<typename evaluator_traits<Rhs>::Shape, TranspositionsShape>::value> {};

template <typename Lhs, typename Rhs, typename DstScalar, typename SrcScalar>
struct assignment_assume_aliasing<Product<Lhs, Rhs, AliasFreeProduct>, sub_assign_op<DstScalar, SrcScalar>>
    : assignment_assume_aliasing<Product<Lhs, Rhs, AliasFreeProduct>, add_assign_op<DstScalar, SrcScalar>> {};

// FIXME: consider unifying Transpositions and Permutation into a single shape.

/** \internal
 * \class transposition_matrix_product
 * Internal helper class implementing the product between a transposition matrix and a matrix.
 */
template <typename ExpressionType, int Side, bool Transposed, typename ExpressionShape>
struct transposition_matrix_product {
  using MatrixType = typename nested_eval<ExpressionType, 1>::type;
  using MatrixTypeCleaned = remove_all_t<MatrixType>;

  template <typename Dest, typename TranspositionType, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const TranspositionType& tr,
                                                               const ExpressionType& xpr, const Func& func) {
    using SourceIndices = typename TranspositionType::IndicesType;
    // Swap partners can fit a narrow StorageIndex even when composed positions do not.
    constexpr bool FitsStack = SourceIndices::MaxSizeAtCompileTime != Dynamic &&
                               (EIGEN_STACK_ALLOCATION_LIMIT == 0 || std::size_t(SourceIndices::MaxSizeAtCompileTime) <=
                                                                         EIGEN_STACK_ALLOCATION_LIMIT / sizeof(Index));
    using Indices = Matrix<Index, FitsStack ? SourceIndices::SizeAtCompileTime : Dynamic, 1, 0,
                           FitsStack ? SourceIndices::MaxSizeAtCompileTime : Dynamic, 1>;
    Indices indices(tr.size());
    for (Index i = 0; i < tr.size(); ++i) indices.coeffRef(i) = i;
    for (Index k = tr.size(); k > 0; --k) numext::swap(indices.coeffRef(k - 1), indices.coeffRef(tr.coeff(k - 1)));
    // Right products apply the swap sequence in the opposite matrix-product order.
    indexed_matrix_update<Side, Transposed ^ (Side == OnTheRight)>(dst, indices, xpr, func);
  }

  template <typename Dest, typename TranspositionType>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Dest& dst, const TranspositionType& tr,
                                                        const ExpressionType& xpr) {
    // The in-place row/column swaps below need a dense operand.
    static_assert(std::is_same<ExpressionShape, DenseShape>::value,
                  "TRANSPOSITIONS_PRODUCTS_ARE_ONLY_IMPLEMENTED_FOR_DENSE_OPERANDS");
    MatrixType mat(xpr);
    using StorageIndex = typename TranspositionType::StorageIndex;
    const Index size = tr.size();

    if (!is_same_dense(dst, mat)) dst = mat;

    for (Index k = (Transposed ? size - 1 : 0); Transposed ? k >= 0 : k < size; Transposed ? --k : ++k) {
      const StorageIndex j = tr.coeff(k);
      if (Index(j) != k) {
        EIGEN_IF_CONSTEXPR (Side == OnTheLeft) {
          dst.row(k).swap(dst.row(j));
        } else EIGEN_IF_CONSTEXPR (Side == OnTheRight) {
          dst.col(k).swap(dst.col(j));
        }
      }
    }
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, TranspositionsShape, MatrixShape, ProductTag>
    : indexed_product_accumulation<
          Lhs, Rhs, generic_product_impl<Lhs, Rhs, TranspositionsShape, MatrixShape, ProductTag>, MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                               const Func& func) {
    transposition_matrix_product<Rhs, OnTheLeft, false, MatrixShape>::accumulate(dst, lhs, rhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    transposition_matrix_product<Rhs, OnTheLeft, false, MatrixShape>::run(dst, lhs, rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, MatrixShape, TranspositionsShape, ProductTag>
    : indexed_product_accumulation<
          Lhs, Rhs, generic_product_impl<Lhs, Rhs, MatrixShape, TranspositionsShape, ProductTag>, MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Rhs& rhs,
                                                               const Func& func) {
    transposition_matrix_product<Lhs, OnTheRight, false, MatrixShape>::accumulate(dst, rhs, lhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    transposition_matrix_product<Lhs, OnTheRight, false, MatrixShape>::run(dst, rhs, lhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Transpose<Lhs>, Rhs, TranspositionsShape, MatrixShape, ProductTag>
    : indexed_product_accumulation<
          Transpose<Lhs>, Rhs, generic_product_impl<Transpose<Lhs>, Rhs, TranspositionsShape, MatrixShape, ProductTag>,
          MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Transpose<Lhs>& lhs, const Rhs& rhs,
                                                               const Func& func) {
    transposition_matrix_product<Rhs, OnTheLeft, true, MatrixShape>::accumulate(dst, lhs.nestedExpression(), rhs, func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Transpose<Lhs>& lhs, const Rhs& rhs) {
    transposition_matrix_product<Rhs, OnTheLeft, true, MatrixShape>::run(dst, lhs.nestedExpression(), rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Transpose<Rhs>, MatrixShape, TranspositionsShape, ProductTag>
    : indexed_product_accumulation<
          Lhs, Transpose<Rhs>, generic_product_impl<Lhs, Transpose<Rhs>, MatrixShape, TranspositionsShape, ProductTag>,
          MatrixShape> {
  template <typename Dest, typename Func>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void accumulate(Dest& dst, const Lhs& lhs, const Transpose<Rhs>& rhs,
                                                               const Func& func) {
    transposition_matrix_product<Lhs, OnTheRight, true, MatrixShape>::accumulate(dst, rhs.nestedExpression(), lhs,
                                                                                 func);
  }
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Transpose<Rhs>& rhs) {
    transposition_matrix_product<Lhs, OnTheRight, true, MatrixShape>::run(dst, rhs.nestedExpression(), lhs);
  }
};

/***************************************************************************
 * skew symmetric products
 * The 3x3 skew-symmetric operand is densified and the product is re-dispatched on the other
 * operand's shape, so shapes whose products with a dense matrix are evaluator-only (DiagonalShape)
 * resolve too.
 ***************************************************************************/
template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, SkewSymmetricShape, MatrixShape, ProductTag> {
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    call_assignment_no_alias(dst, typename Lhs::DenseMatrixType(lhs) * rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, MatrixShape, SkewSymmetricShape, ProductTag> {
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    call_assignment_no_alias(dst, lhs * typename Rhs::DenseMatrixType(rhs));
  }
};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, SkewSymmetricShape, SkewSymmetricShape, ProductTag> {
  template <typename Dest>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    generic_product_impl<typename Lhs::DenseMatrixType, typename Rhs::DenseMatrixType, DenseShape, DenseShape,
                         ProductTag>::evalTo(dst, lhs, rhs);
  }
};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, MatrixShape, HomogeneousShape, ProductTag>
    : generic_product_impl<Lhs, typename Rhs::PlainObject, MatrixShape, DenseShape, ProductTag> {};

template <typename Lhs, typename Rhs, int ProductTag, typename MatrixShape>
struct generic_product_impl<Lhs, Rhs, HomogeneousShape, MatrixShape, ProductTag>
    : generic_product_impl<typename Lhs::PlainObject, Rhs, DenseShape, MatrixShape, ProductTag> {};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, PermutationShape, HomogeneousShape, ProductTag>
    : generic_product_impl<Lhs, Rhs, PermutationShape, DenseShape, ProductTag> {};

template <typename Lhs, typename Rhs, int ProductTag>
struct generic_product_impl<Lhs, Rhs, HomogeneousShape, PermutationShape, ProductTag>
    : generic_product_impl<Lhs, Rhs, DenseShape, PermutationShape, ProductTag> {};

}  // end namespace internal

}  // end namespace Eigen

#if EIGEN_COMP_MSVC
#pragma warning(pop)
#endif

#endif  // EIGEN_PRODUCTEVALUATORS_H
