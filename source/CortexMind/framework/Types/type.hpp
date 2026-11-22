//
// Created by muham on 13.11.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP
#define CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP

#include <CortexMind/framework/Types/dtype.hpp>
#include <string>

namespace cortex::_fw {
    /**
    * @brief Represents the data type associated with a tensor.
    */
    class TensorType {
    public:
        TensorType();
        explicit TensorType(DType type);
        TensorType(const TensorType&);
        TensorType(TensorType&&) noexcept;
        ~TensorType();

        /**
         * @brief Returns the underlying data type.
         *
         * @return The current DType value.
         */
        [[nodiscard]]
        DType type() const noexcept;
        /**
         * @brief Returns the data type as a string.
         *
         * @return String representation of the data type.
         */
        [[nodiscard]]
        std::string ToString() const noexcept;

        TensorType& operator=(const TensorType&);
        TensorType& operator=(TensorType&&) noexcept;
    private:
        DType m_value;
    };
} //namespace cortex::_fw

#endif //CORTEXMIND_FRAMEWORK_TYPES_TYPE_HPP