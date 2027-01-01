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
#include <CortexMind/framework/Tensor/item.hpp>
#include <CortexMind/framework/Types/type.hpp>
#include <initializer_list>
#include <memory>
#include <span>
#include <ostream>

namespace cortex {
    class Tensor {
    public:
        Tensor();
        explicit Tensor(const tlx::vec<std::int64_t, MAX_DIMS>& _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        Tensor(const std::byte* _data, const tlx::vec<std::int64_t, MAX_DIMS>& _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        explicit Tensor(std::span<const std::int64_t> _shape, _fw::DType type = _fw::DType::kFP32, _fw::DeviceType dev = _fw::DeviceType::kHOST, bool requires_grad = false);
        explicit Tensor(const _fw::meta::GradientPack& packed);
        Tensor(const Tensor& other);
        Tensor(Tensor&& other) noexcept;
        ~Tensor();

        template<typename ... Args>
        [[nodiscard]]
        float at(Args... args) noexcept {
            static_assert(sizeof...(Args) <= 5, "Tensor can have maximum 5 dim");
        }

        template<typename ... Args>
        [[nodiscard]]
        float at(Args... args) const noexcept {
            static_assert(sizeof...(Args) <= 5, "Tensor can have maximum 5 dim");
        }

        [[nodiscard]]
        std::size_t size() const noexcept;
        [[nodiscard]]
        std::size_t rank() const noexcept;

        [[nodiscard]]
        std::span<const std::int64_t> shape() const noexcept;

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

        void backward() const noexcept;
        void backward(const Tensor& _grad) const noexcept;
        void contiguous() noexcept;
        void fill(float value) const noexcept;
        void rand(std::uint64_t seed = 1) const noexcept;
        void require() noexcept;
        void unrequire() noexcept;

        [[nodiscard]]
        Tensor sum() const;
        [[nodiscard]]
        Tensor sum(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor mean() const;
        [[nodiscard]]
        Tensor mean(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor var() const;
        [[nodiscard]]
        Tensor var(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor stdv() const;
        [[nodiscard]]
        Tensor stdv(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor norm1() const;
        [[nodiscard]]
        Tensor norm2(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor max() const;
        [[nodiscard]]
        Tensor max(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor min() const;
        [[nodiscard]]
        Tensor min(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor argmax() const;
        [[nodiscard]]
        Tensor argmax(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;
        [[nodiscard]]
        Tensor argmin() const;
        [[nodiscard]]
        Tensor argmin(std::initializer_list<std::int64_t> dims, bool keep_dim = false) const;

        [[nodiscard]]
        Tensor matmul(const Tensor& other) const;
        [[nodiscard]]
        Tensor transpose() const;
        [[nodiscard]]
        Tensor reshape(const tlx::vec<std::int64_t, MAX_DIMS> &_shape) const;
        [[nodiscard]]
        Tensor slice(std::size_t dim, std::int64_t start, std::int64_t end) const;

        [[nodiscard]]
        Tensor log() const;
        [[nodiscard]]
        Tensor exp() const;
        [[nodiscard]]
        Tensor erf() const;
        [[nodiscard]]
        Tensor sin() const;
        [[nodiscard]]
        Tensor cos() const;
        [[nodiscard]]
        Tensor square() const;
        [[nodiscard]]
        Tensor sqrt() const;
        [[nodiscard]]
        Tensor rsqrt() const;
        [[nodiscard]]
        Tensor pow(float value) const;
        [[nodiscard]]
        Tensor pow(const Tensor& other) const;
        [[nodiscard]]
        Tensor neg() const;
        [[nodiscard]]
        Tensor rcp() const;
        [[nodiscard]]
        Tensor sign() const;
        [[nodiscard]]
        Tensor abs() const;

        [[nodiscard]]
        Tensor asdevice(_fw::DeviceType item);
        [[nodiscard]]
        Tensor astype(_fw::DType item);

        [[nodiscard]]
        Tensor& grad() noexcept;
        [[nodiscard]]
        const Tensor& grad() const noexcept;

        [[nodiscard]]
        _fw::TensorAttribute attr() const noexcept;
        [[nodiscard]]
        _fw::meta::GradientPack pack() const noexcept;

        Tensor operator+(const Tensor& other) const;
        Tensor operator-(const Tensor& other) const;
        Tensor operator*(const Tensor& other) const;
        Tensor operator/(const Tensor& other) const;

        Tensor& operator+=(const Tensor& other) noexcept;
        Tensor& operator-=(const Tensor& other) noexcept;
        Tensor& operator*=(const Tensor& other) noexcept;
        Tensor& operator/=(const Tensor& other) noexcept;

        Tensor operator+(float value) const;
        Tensor operator-(float value) const;
        Tensor operator*(float value) const;
        Tensor operator/(float value) const;

        Tensor& operator+=(float value) noexcept;
        Tensor& operator-=(float value) noexcept;
        Tensor& operator*=(float value) noexcept;
        Tensor& operator/=(float value) noexcept;

        Tensor operator==(const Tensor& other) const;
        Tensor operator!=(const Tensor& other) const;
        Tensor operator<(const Tensor& other) const;
        Tensor operator>(const Tensor& other) const;
        Tensor operator<=(const Tensor& other) const;
        Tensor operator>=(const Tensor& other) const;

        Tensor& operator=(const Tensor& other);
        Tensor& operator=(Tensor&& other) noexcept;

        friend class cortex::_fw::meta::GradientLink;
        friend class cortex::_fw::TensorItem;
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