# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

find_library(ARPACK_LIBRARIES NAMES arpack PATHS $ENV{ARPACKDIR} ${LIB_INSTALL_DIR})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ARPACK DEFAULT_MSG ARPACK_LIBRARIES)

mark_as_advanced(ARPACK_LIBRARIES)
