//
// Created by muham on 6.12.2026.
//

#ifndef CORTEXMIND_FRAMEWORK_TENSOR_TENSOR_HPP
#define CORTEXMIND_FRAMEWORK_TENSOR_TENSOR_HPP

#include <CortexMind/framework/Gradient/flow.hpp>
#include <CortexMind/framework/Gradient/link.hpp>
#include <CortexMind/framework/Gradient/pack.hpp>
#include <CortexMind/framework/Shape/shape.hpp>
#include <CortexMind/framework/Storage/storage.hpp>
#include <CortexMind/framework/Tensor/attribute.hpp>
#include <CortexMind/framework/Types/type.hpp>
#include <initializer_list>
#include <memory>
#include <span>
#include <ostream>

namespace cortex {
    class Tensor {
    public:
        Tensor();
        explicit Tensor(tlx::vec<std::int64_t, MAX_DIMS> _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        Tensor(const std::byte* _data, tlx::vec<std::int64_t, MAX_DIMS> _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        explicit Tensor(std::span<std::int64_t> _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        explicit Tensor(const _fw::meta::GradientPack& packed);
        Tensor(const Tensor& other);
        Tensor(Tensor&& other) noexcept;
        ~Tensor();

        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        std::size_t rank() const noexcept;

        [[nodiscard]]
        std::span<std::int64_t> shape() const noexcept;

        [[nodiscard]]
        _fw::DType dtype() const noexcept;
        [[nodiscard]]
        _fw::DeviceType device() const noexcept;

        [[nodiscard]]
        bool empty() const noexcept;
        [[nodiscard]]
        bool isRequired() const noexcept;
        [[nodiscard]]
        bool isContiguous() const noexcept;

        void backward() noexcept;
        void backward(const Tensor& _grad) noexcept;
        void fill(float value) noexcept;
        void rand(float seed);
        void require() noexcept;
        void unrequire() noexcept;

        [[nodiscard]]
        Tensor sum() const noexcept;
        [[nodiscard]]
        Tensor sum(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor mean() const noexcept;
        [[nodiscard]]
        Tensor mean(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor var() const noexcept;
        [[nodiscard]]
        Tensor var(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor stdv() const noexcept;
        [[nodiscard]]
        Tensor stdv(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor norm1() const noexcept;
        [[nodiscard]]
        Tensor norm2(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor max() const noexcept;
        [[nodiscard]]
        Tensor max(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor min() const noexcept;
        [[nodiscard]]
        Tensor min(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor argmax() const noexcept;
        [[nodiscard]]
        Tensor argmax(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;
        [[nodiscard]]
        Tensor argmin() const noexcept;
        [[nodiscard]]
        Tensor argmin(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const noexcept;

        [[nodiscard]]
        Tensor matmul(const Tensor& other) const noexcept;
        [[nodiscard]]
        Tensor transpose() const noexcept;
        [[nodiscard]]
        Tensor reshape(tlx::vec<std::int64_t, MAX_DIMS> _shape) const noexcept;

        [[nodiscard]]
        Tensor log() const noexcept;
        [[nodiscard]]
        Tensor exp() const noexcept;
        [[nodiscard]]
        Tensor erf() const noexcept;
        [[nodiscard]]
        Tensor sin() const noexcept;
        [[nodiscard]]
        Tensor cos() const noexcept;
        [[nodiscard]]
        Tensor square() const noexcept;
        [[nodiscard]]
        Tensor sqrt() const noexcept;
        [[nodiscard]]
        Tensor rsqrt() const noexcept;
        [[nodiscard]]
        Tensor pow(float value) const noexcept;
        [[nodiscard]]
        Tensor pow(const Tensor& other) const noexcept;
        [[nodiscard]]
        Tensor neg() const noexcept;
        [[nodiscard]]
        Tensor rcp() const noexcept;
        [[nodiscard]]
        Tensor sign() const noexcept;
        [[nodiscard]]
        Tensor abs() const noexcept;

        [[nodiscard]]
        Tensor& to(_fw::DeviceType dev) const noexcept;
        [[nodiscard]]
        Tensor& grad() noexcept;
        [[nodiscard]]
        const Tensor& grad() const noexcept;

        [[nodiscard]]
        _fw::TensorAttribute attr() const noexcept;
        [[nodiscard]]
        _fw::meta::GradientPack pack() const;

        Tensor operator+(const Tensor& other) const;
        Tensor operator-(const Tensor& other) const;
        Tensor operator*(const Tensor& other) const;
        Tensor operator/(const Tensor& other) const;

        Tensor& operator+=(const Tensor& other);
        Tensor& operator-=(const Tensor& other);
        Tensor& operator*=(const Tensor& other);
        Tensor& operator/=(const Tensor& other);

        Tensor operator+(float value) const;
        Tensor operator-(float value) const;
        Tensor operator*(float value) const;
        Tensor operator/(float value) const;

        Tensor& operator+=(float value);
        Tensor& operator-=(float value);
        Tensor& operator*=(float value);
        Tensor& operator/=(float value);

        Tensor operator==(const Tensor& other) const;
        Tensor operator!=(const Tensor& other) const;
        Tensor operator<(const Tensor& other) const;
        Tensor operator>(const Tensor& other) const;
        Tensor operator<=(const Tensor& other) const;
        Tensor operator>=(const Tensor& other) const;

        Tensor& operator=(const Tensor& other);
        Tensor& operator=(Tensor&& other) noexcept;

        friend class cortex::_fw::meta::GradientLink;
    private:
        std::shared_ptr<_fw::TensorStorage> storage_;
        std::shared_ptr<_fw::meta::GradientFlow> flow_;
        std::shared_ptr<Tensor> gradient_;

        _fw::TensorShape m_shape;
        _fw::TensorType m_type;
        bool m_require;
    };

    std::ostream& operator<<(std::ostream& os, const Tensor& t);

    Tensor operator+(float value, const Tensor& t);
    Tensor operator-(float value, const Tensor& t);
    Tensor operator*(float value, const Tensor& t);
    Tensor operator/(float value, const Tensor& t);
} //namespace cortex

#endif //CORTEXMIND_FRAMEWORK_TENSOR_TENSOR_HPP