//
// Created by muham on 2.01.2027.
//

#include "CortexMind/framework/Tools/recursive.hpp"
#include <CortexMind/framework/Types/visit.hpp>

using namespace cortex::_fw;

void cortex::_fw::TensorRecursivePrint(std::ostream &os, const TensorAttribute &attr, const std::int64_t offset, const std::int64_t dim) noexcept {
    visit_dtype(attr.dtype(), [&]<tlx::tmtype_like T>{
        os << "[";

        for (std::size_t i = 0; i < attr.getShape()[dim]; ++i) {
            if (i > 0) {
                os << ",";
            }

            if (dim == 0 && i > 0) {
                os << "\n ";
            }

            const auto currOffset = offset + i * attr.getStride()[dim];

            if (dim + 1 == attr.ndim()) {
                os << attr.as<T>()[currOffset];
            } else {
                TensorRecursivePrint(os, attr, dim + 1, static_cast<std::int64_t>(currOffset));
            }
        }

        os << "]";
    });
}
