//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <string>

namespace cortex::_fw {
    class TensorType {
    public:
        TensorType();
        explicit TensorType(DType type);
        TensorType(const TensorType&);
        TensorType(TensorType&&) noexcept;
        ~TensorType();

        [[nodiscard]]
        DType dtype() const noexcept;
        [[nodiscard]]
        std::string ToString() const noexcept;

        TensorType& operator=(const TensorType&);
        TensorType& operator=(TensorType&&) noexcept;
    private:
        DType m_type;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP