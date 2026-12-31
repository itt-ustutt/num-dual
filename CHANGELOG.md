# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Changed
- Changed implementation of `hessian` for dynamic arrays to account for symmetry. [#119](https://github.com/itt-ustutt/num-dual/pull/119)

## [0.16.0] - 2026-11-17
### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.30.

## [0.15.1] - 2026-10-05
### Added
- Added `DualNum::scale` which scales a (recursive) dual number with a scalar of its inner type. [#116](https://github.com/itt-ustutt/num-dual/pull/116)

## [0.15.0] - 2026-08-12
### Changed
- Changed the underlying primitive data type of `DualNum` from a type parameter to an associated type. [#115](https://github.com/itt-ustutt/num-dual/pull/115)

### Packaging
- Added `nalgebra` as a default Cargo feature, so that users can opt out and build the library for scalar dual numbers with minimal dependencies. [#115](https://github.com/itt-ustutt/num-dual/pull/115)

## [0.14.2] - 2026-07-28
### Fixed
- Fixed the evaluation of spherical Bessel functions for negative inputs. [#113](https://github.com/itt-ustutt/num-dual/pull/113)

## [0.14.1] - 2026-06-14
### Fixed
- Fixed trait bounds in the `Gradients` trait to cover for certain edge cases.

## [0.14.0] - 2026-06-14
### Changed
- Made inner field of `Derivative` struct public. [#111](https://github.com/itt-ustutt/num-dual/pull/111)
- Changed `DualStruct<T, F>` to `DualStruct<F>` to simplify some trait bounds. [#109](https://github.com/itt-ustutt/num-dual/pull/109)
- Specified `from_py_object` parameter for all `#[pyclass]` objects as this feature became opt-in rather than opt-out in `pyo3` 0.28.

### Packaging
- Updated `nalgebra` dependency to 0.35.
- Updated `simba` dependency to 0.10.
- Updated `pyo3` and `numpy` dependencies to 0.29 and removed deprecated `extension-module` feature.
- Updated `maturin` minimum required version to 1.9.4.
- Updated minimum supported Rust version to 1.89.

## [0.13.7] - 2026-05-21
### Added
- Added `DualNumCopy<F>` trait for dual numbers that have a static size.

### Changed
- Added custom implementations of `ComplexField::signum` for `Dual`, `Dual2`, `DualVec`, and `Dual2Vec`. These implementations delegate to `Signed::signum`, which sets the derivative part to `None` and avoids the floating point errors of the default implementation. [#105](https://github.com/itt-ustutt/num-dual/pull/105)
- Extended the implementation of `ComplexField` and related traits from `nalgebra` to all (non-recursive) dual numbers via macros. [#107](https://github.com/itt-ustutt/num-dual/pull/107)

## [0.13.6] - 2026-03-08
### Fixed
- Fixed a bug around the manylinux and cpython versions in CI that lead to a cp38 wheel being built instead of the correct cp310-abi3 wheel. [#104](https://github.com/itt-ustutt/num-dual/pull/104)

## [0.13.5] - 2026-03-08
### Changed
- Added `PartialOrd` and `PartialOrd<F>` as supertraits to `DualNum<F>`. All comparisons are based on the real part of the generalized (hyper-) dual numbers to ensure that the execution path does not depend on the dual number type. [#103](https://github.com/itt-ustutt/num-dual/pull/103)
- Python: Added `__richcmp__` to allow the comparison between dual numbers of the same type and dual numbers and floats also in Python. [#101](https://github.com/itt-ustutt/num-dual/pull/101)

## [0.13.4] - 2026-02-20
### Added
- Added `partial3` in analogy to `partial` and `partial2`.

## [0.13.3] - 2026-02-20
### Changed
- Extended `implicit_differentiation_sp` to also handle dynamic variable arrays using the `Gradients` trait. [#102](https://github.com/itt-ustutt/num-dual/pull/102)

## [0.13.2] - 2026-01-13
### Added
- Added support for computing Jacobians in Python for arbitrary input sizes and increased the maximum number of variables that uses static allocation to 16 (from 10). [#99](https://github.com/itt-ustutt/num-dual/pull/99)
- Added `implicit_differentiation_sp` for implicit differentiation of stationary points. [#100](https://github.com/itt-ustutt/num-dual/pull/100)

## [0.13.1] - 2025-12-17
### Fixed
- Fixed the calculation of eigenvectors of 2x2 matrices with zeros as elements. [#98](https://github.com/itt-ustutt/num-dual/pull/98)

## [0.13.0] - 2025-12-04
### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.27. [#97](https://github.com/itt-ustutt/num-dual/pull/97)
- Updated `ndarray` dependency to 0.17. [#97](https://github.com/itt-ustutt/num-dual/pull/97)

## [0.12.1] - 2025-10-11
### Added
- Added `derivative` functions for vector dual numbers (`DualVec`, `Dual2Vec`, `HyperDualVec`) analogous to the scalar dual numbers. [#96](https://github.com/itt-ustutt/num-dual/pull/96)

## [0.12.0] - 2025-09-28
### Added
- Added `Real` datatype which can be useful to calculate zeroth derivatives in certain generic cases. [#95](https://github.com/itt-ustutt/num-dual/pull/95)
- Added an interface for implicit differentiation of univariate, bivariate and multivariate functions. [#95](https://github.com/itt-ustutt/num-dual/pull/95)
- Added `partial` and `partial2` functions to pass additional arguments to explicit derivatives. [#95](https://github.com/itt-ustutt/num-dual/pull/95)
- Added the `Gradients` trait that is used to generalize over static and dynamic array types. [#95](https://github.com/itt-ustutt/num-dual/pull/95)

### Changed
- The methods in the linalg module are now based on datastructures from `nalgebra`. [#95](https://github.com/itt-ustutt/num-dual/pull/95)
- The `ndarray` dependency is now optional and includes the `ScalarOperand` trait as supertrait for `DualNum` if activated. [#95](https://github.com/itt-ustutt/num-dual/pull/95)
- The functions for explicit derivatives are more generic regarding the return types. This renders the `try_` versions obsolete. [#95](https://github.com/itt-ustutt/num-dual/pull/95)

### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.26.
- Updated `criterion` dev-dependency to 0.7.
- Updated Rust edition to 2024.
- updated `nalgebra` dependency to 0.34.

## [0.11.2] - 2025-06-24
### Changed
- Changed the implicit function interface to deal more straightforwardly with complex function arguments. [#94](https://github.com/itt-ustutt/num-dual/pull/94)

## [0.11.1] - 2025-04-09
### Added
- Added the functions `implicit_derivative`, `implicit_derivative_unary`, and `implicit_derivative_binary` for the convenient calculation of arbitrary derivatives of implicit functions. [#91](https://github.com/itt-ustutt/num-dual/pull/91)

## [0.11.0] - 2024-12-05
### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.23. [#88](https://github.com/itt-ustutt/num-dual/pull/88)

## [0.10.3] - 2024-11-14
### Added
- Added nalgebra compatibility for `Dual2` and `Dual2Vec`. [#81](https://github.com/itt-ustutt/num-dual/pull/81)
- Added `atan2` to the `DualNum` trait. [#85](https://github.com/itt-ustutt/num-dual/pull/85)

## [0.10.2] - 2024-11-06
### Changed
- Exposed macros for the implementation of the `DualNum` trait publicly. [#83](https://github.com/itt-ustutt/num-dual/pull/83)

## [0.10.1] - 2024-11-05
### Added
- Expose the inner type of a generalized (hyper) dual number in the `DualNum` trait. [#82](https://github.com/itt-ustutt/num-dual/pull/82)

## [0.10.0] - 2024-10-22
### Packaging
- Updated `nalgebra` dependency to 0.33. [#75](https://github.com/itt-ustutt/num-dual/pull/75)
- Updated `simba` dependency to 0.9. [#75](https://github.com/itt-ustutt/num-dual/pull/75)
- Updated `pyo3` and `numpy` dependencies to 0.22. [#80](https://github.com/itt-ustutt/num-dual/pull/80)
- Updated `ndarray` dependency to 0.16. [#80](https://github.com/itt-ustutt/num-dual/pull/80)
- Increased minimum supported Rust version to 1.81. [#77](https://github.com/itt-ustutt/num-dual/pull/77)

## Removed
- Due to limitations in the `numpy` dependency, Python wheels for 32-bit Windows are no longer supported. [#80](https://github.com/itt-ustutt/num-dual/pull/80)

## [0.9.1] - 2024-04-15
### Added
- Added `serde` feature that enables serialization and deserialization of all scalar dual numbers. [#74](https://github.com/itt-ustutt/num-dual/pull/74)

## [0.9.0] - 2024-04-11
### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.21 and adapted to the new `Bound` API.

## [0.8.1] - 2023-10-20
### Packaging
- Un-deprecated the `linalg` module.

## [0.8.0] - 2023-10-15
### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.20.

## [0.7.1] - 2023-05-31
### Fixed
- Added dedicated implementations for scalar dual numbers (`Dual`, `Dual2`, `HyperDual`) to avoid a performance regression introduced in `0.7.0`. [#68](https://github.com/itt-ustutt/num-dual/pull/68)

## [0.7.0] - 2023-05-29
### Added
- Added new `HyerHyperDual` number for the calculation of third partial derivatives. [#51](https://github.com/itt-ustutt/num-dual/pull/51)
- Added new functions `first_derivative`, `gradient`, `jacobian`, `second_derivative`, `hessian`, `third_derivative`, `second_partial_derivative`, `partial_hessian`, `third_partial_derivative` and `third_partial_derivative_vec` that provide a convenient interface for the calculation of derivatives. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Added new functions `try_first_derivative`, `try_gradient`, `try_jacobian`, `try_second_derivative`, `try_hessian`, `try_third_derivative`, `try_second_partial_derivative`, `try_partial_hessian`, `try_third_partial_derivative` and `try_third_partial_derivative_vec` that provide the same functionalities for fallible functions. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Implemented the `RealField` and `ComplexField` traits from `nalgebra` for `DualVec`. [#59](https://github.com/itt-ustutt/num-dual/pull/59)
- Added the `python_macro` feature that provides the `impl_dual_num` macro. [#63](https://github.com/itt-ustutt/num-dual/pull/63)

### Changed
- Renamed `derive*` methods to `derivative*`. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Generalized the implementation of vector dual numbers to use both statically and dynamically sized arrays internally. [#58](https://github.com/itt-ustutt/num-dual/pull/58)
- Removed `Copy`, `Send` and `Sync` as supertraits of `DualNum`. The individual dual number data types still implement the traits if they are statically allocated. [#58](https://github.com/itt-ustutt/num-dual/pull/58)
- Renamed type aliases from, e.g., `DualVec` to `DualSVec` and `DualDVec` for statically and dynamically allocated dual numbers, respectively. [#58](https://github.com/itt-ustutt/num-dual/pull/58)

### Removed
- Removed the `StaticMat` struct in favor of the analogous implementations from `nalgebra`. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Removed the `derive*` methods for vector types due to the change to `nalgebra`. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Removed the `derive*` functions in Python in favor of the aforementioned new functions. [#52](https://github.com/itt-ustutt/num-dual/pull/52)
- Removed the `build_wheel` workspace crate. The main crate is now also used to build the Python package. [#63](https://github.com/itt-ustutt/num-dual/pull/63)

## [0.6.0] - 2023-01-20
### Added
- Publicly exposed all Python classes that are being generated. [#47](https://github.com/itt-ustutt/num-dual/pull/47)
- Exported the `impl_dual_num` macro that implements the arithmetic operators for dual numbers in Python. [#47](https://github.com/itt-ustutt/num-dual/pull/47)

### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.18. [#49](https://github.com/itt-ustutt/num-dual/pull/49)

## [0.5.3] - 2022-11-11
### Added
- Implemented `ScalarOperand` for non-scalar dual numbers. [#46](https://github.com/itt-ustutt/num-dual/pull/46)

## [0.5.2] - 2022-05-23
### Added
- Added method `is_derivative_zero` to check whether all non-real parts of a generalized dual number are zero. [#43](https://github.com/itt-ustutt/num-dual/pull/43)

## [0.5.1] - 2022-03-09
### Fixed
- Removed unused features and added missing `linalg` feature. [#41](https://github.com/itt-ustutt/num-dual/pull/41)

## [0.5.0] - 2022-03-08
### Packaging
- Updated `pyo3` dependency to 0.16. [#39](https://github.com/itt-ustutt/num-dual/pull/39)

### Removed
-  Removed ndarray-linalg feature. [#38](https://github.com/itt-ustutt/num-dual/pull/38)

## [0.4.1] - 2021-12-20
### Added
- Added 0th, 1st and 2nd order Bessel functions of the first kind (`bessel_j0`, `bessel_j1`, `bessel_j2`) for double precision dual numbers. [#36](https://github.com/itt-ustutt/num-dual/pull/36)

## [0.4.0] - 2021-12-16
### Added
- Implementations for LU decomposition and eigendecomposition of symmetric matrices that do not depend on external libraries (BLAS, LAPACK). [#34](https://github.com/itt-ustutt/num-dual/pull/34)

### Packaging
- Updated `pyo3` dependency to 0.15.
