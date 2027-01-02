//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Tools/recursive.hpp"
#include <CortexMind/framework/Types/visit_i32.hpp>

using namespace cortex::_fw;

void cortex::_fw::TensorRecursivePrint(std::ostream &os, const TensorAttribute &attr, const std::int64_t offset, const std::int64_t dim) noexcept {
    visit(attr.dtype(), [&]<tlx::ttype_like T>{
        os << "[";

        const auto size = static_cast<std::size_t>(attr.getShape()[dim]);
        for (std::size_t i = 0; i < size; ++i) {
            if (i > 0) {
                os << ",";
            }

            if (dim == 0 && i > 0) {
                os << "\n ";
            }

            const auto currOffset = offset + i * attr.getStride()[dim];

            if (static_cast<std::size_t>(dim + 1) == attr.ndim()) {
                os << attr.as<T>()[currOffset];
            } else {
                TensorRecursivePrint(os, attr,  static_cast<std::int64_t>(currOffset), dim + 1);
            }
        }

        os << "]";
    });
}
