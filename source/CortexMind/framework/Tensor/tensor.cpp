//
// Created by muham on 12.12.2026.
//

#include "CortexMind/framework/Tensor/tensor.hpp"
#include <CortexMind/framework/Engine/AVX2/cast.hpp>
#include <CortexMind/framework/Gradient/operations.hpp>
#if CXM_IS_CUDA_AVAILABLE
    #include <CortexMind/framework/Engine/CUDA/cast.cuh>
    #include <CortexMind/framework/Memory/transform.cuh>
#endif //#if CXM_IS_CUDA_AVAILABLE
#include <CortexMind/framework/Tools/Errors/fn.hpp>
#include <CortexMind/framework/Types/size.hpp>
#include <CortexMind/framework/Types/visit.hpp>
#include <tlx/utility.hpp>

using namespace cortex::_fw;
using namespace cortex;

Tensor::Tensor() {
    this->m_require = false;
}

Tensor::Tensor(const tlx::vec<std::int64_t, 5>& _shape, const DType type, DeviceType dev, const bool requires_grad) : m_shape(_shape), m_type(type) {
    this->m_require = requires_grad;

    this->storage_ = std::make_shared<TensorStorage>(size() * sizeOf(dtype()), dev);

    if (isRequired()) {
        this->gradient_ = std::make_shared<Tensor>(shape(), dtype(), device());
    }
}

Tensor::Tensor(const std::byte *_data, const tlx::vec<std::int64_t, 5>& _shape, const DType type, const DeviceType dev, const bool requires_grad) : m_shape(_shape), m_type(type) {
    this->m_require = requires_grad;

    this->storage_ = std::make_shared<TensorStorage>(_data, size() * sizeOf(dtype()), dev);

    if (isRequired()) {
        this->gradient_ = std::make_shared<Tensor>(shape(), dtype(), device());
    }
}

Tensor::Tensor(const std::span<const std::int64_t> _shape, const DType type, const DeviceType dev, const bool requires_grad) : m_shape(_shape), m_type(type) {
    this->m_require = requires_grad;

    this->storage_ = std::make_shared<TensorStorage>(size() * sizeOf(dtype()), dev);

    if (isRequired()) {
        this->gradient_ = std::make_shared<Tensor>(shape(), dtype(), device());
    }
}

Tensor::Tensor(const meta::GradientPack &packed) : storage_(packed.storage), m_shape(packed.shape), m_type(packed.type) {
    this->m_require = packed.is_require;
    this->flow_ = packed.flow;

    if (isRequired()) {
        this->gradient_ = packed.grad;
    }
}

Tensor::Tensor(const Tensor &other) : storage_(other.storage_), m_shape(other.m_shape), m_type(other.m_type) {
    this->m_require = other.m_require;
    this->flow_ = other.flow_;
    if (isRequired()) {
        this->gradient_ = other.gradient_;
    }
}

Tensor::Tensor(Tensor &&other) noexcept {
    this->storage_ = tlx::exchange(other.storage_, nullptr);
    this->m_shape = tlx::exchange(other.m_shape, TensorShape());
    this->m_type = tlx::exchange(other.m_type, TensorType());
    this->m_require = tlx::exchange(other.m_require, false);
    this->flow_ = tlx::exchange(other.flow_, nullptr);

    if (isRequired()) {
        this->gradient_ = tlx::exchange(other.gradient_, nullptr);
    }
}

Tensor::~Tensor() = default;

std::size_t Tensor::size() const noexcept {
    if (this->m_shape.getShape().empty()) {
        return 0;
    }

    std::size_t output = 1;
    for (const auto& item : this->m_shape.getShape()) {
        output *= item;
    }
    return output;
}

std::size_t Tensor::rank() const noexcept {
    return this->m_shape.getShape().size();
}

std::span<const std::int64_t> Tensor::shape() const noexcept {
    return {this->m_shape.getShape().data(), this->m_shape.getShape().size()};
}

DType Tensor::dtype() const noexcept {
    return this->m_type.type();
}

DeviceType Tensor::device() const noexcept {
    return this->storage_->device();
}

bool Tensor::empty() const noexcept {
    return size() == 0;
}

bool Tensor::isRequired() const noexcept {
    return this->m_require;
}

bool Tensor::isContiguous() const noexcept {
    return this->m_shape.isContiguous();
}

void Tensor::backward() const noexcept {
    CXM_EXIT_IF(size() != 1, "Tensor's element count must be 1 for backward, call sum() function");
    CXM_EXIT_IF(this->flow_ == nullptr, "Grad function is null, require tensor with require()");
    CXM_EXIT_IF(this->gradient_ == nullptr, "Grad is null, require tensor with require()");

    this->gradient_->fill(1.f);

    this->flow_->backward(*this->gradient_);
}

void Tensor::backward(const Tensor &_grad) const noexcept {
    if (!isRequired()) {
        return;
    }

    if (this->flow_ != nullptr) {
        this->flow_->backward(_grad);
    }
}

void Tensor::require() noexcept {
    this->m_require = true;
}

void Tensor::unrequire() noexcept {
    this->m_require = false;
}

Tensor Tensor::transpose() const {
    CXM_EXIT_IF(rank() < 2, "Tensor's dimension must be min 2");

    Tensor output(*this);

    const std::size_t kA = this->m_shape.getShape().size() - 2;
    const std::size_t kB = this->m_shape.getShape().size() - 1;

    output.m_shape = this->m_shape.transpose(kA, kB);

    if (output.isRequired()) {
        output.flow_ = std::make_shared<meta::Transpose>(pack());
    }

    return output;
}

Tensor Tensor::reshape(const tlx::vec<std::int64_t, 5> &_shape) const {
    CXM_EXIT_IF(rank() != _shape.size(), "Tensor's dimension with new shape and tensor's main dimension mismatch");

    Tensor output(*this);

    output.m_shape = this->m_shape.reshape(_shape);

    if (output.isRequired()) {
        output.flow_ = std::make_shared<meta::Reshape>(pack(), _shape);
    }

    return output;
}

Tensor Tensor::slice(const std::size_t dim, const std::int64_t start, const std::int64_t end) const {
    CXM_EXIT_IF(dim >= rank(), "Dimension must be smaller than rank");
    CXM_EXIT_IF(start < 0 || end < 0, "Start and end must be higher than zero");
    CXM_EXIT_IF(start > end, "Start must be higher than end");

    Tensor output(*this);

    output.m_shape = this->m_shape.slice(dim, start, end);

    return output;
}

Tensor& Tensor::asdevice(const DeviceType item) {
    if (device() == item) {
        return *this;
    }

    CXM_EXIT_IF(item == DeviceType::kUNK, "Device can't be unknown");

    #if CXM_IS_CUDA_AVAILABLE
        auto outStorage = std::make_shared<TensorStorage>(size() * sizeOf(dtype()), item);

        if (item == DeviceType::kHOST) {
            transform::upload(outStorage->data(), this->storage_->data(), this->storage_->size());
        } else {
            transform::download(outStorage->data(), this->storage_->data(), this->storage_->size());
        }

        this->storage_ = tlx::move(outStorage);
    #else //#if CXM_IS_CUDA_AVAILABLE
        CXM_EXIT_IF(true, "No support CUDA");
    #endif //#if CXM_IS_CUDA_AVAILABLE #else

    return *this;
}

Tensor &Tensor::astype(const DType item) {
    CXM_EXIT_IF(!isContiguous(), "Tensor's contiguous dimension must be contiguous");
    if (dtype() == item) {
        return *this;
    }
    CXM_EXIT_IF(item == DType::kUNK, "DType can't be unknown");

    auto outStorage = std::make_shared<TensorStorage>(size() * sizeOf(item), device());

    switch (device()) {
        case DeviceType::kHOST: {
            visit_dtype(dtype(), [&]<tlx::ttype_like T1>{
                visit_dtype(item, [&]<tlx::ttype_like T2>{
                    avx2::cast cast;
                    cast(reinterpret_cast<T2*>(outStorage->data()), attr().as<T1>(), size());
                });
            });
            break;
        }
        case DeviceType::kCUDA: {
            #if CXM_IS_CUDA_AVAILABLE
                visit_dtype(dtype(), [&]<tlx::ttype_like T1>{
                    visit_dtype(item, [&]<tlx::ttype_like T2>{
                        _fw::nv::cast cast;
                        cast(reinterpret_cast<T2*>(outStorage->data()), attr().as<T1>(), size());
                    });
                });
            #endif //#if CXM_IS_CUDA_AVAILABLE
            break;
        }
        case DeviceType::kUNK:
        default:
            CXM_EXIT_IF(true, "Device can't be unknown");
    }

    this->storage_ = tlx::move(outStorage);
    this->m_type = TensorType(item);

    if (isRequired()) {
        this->gradient_ = std::make_shared<Tensor>(this->gradient_->astype(item));
    }

    return *this;
}

Tensor& Tensor::grad() noexcept {
    return *this->gradient_;
}

const Tensor& Tensor::grad() const noexcept {
    return *this->gradient_;
}

TensorAttribute Tensor::attr() const noexcept {
    return {this->storage_->data(), this->m_shape, dtype(), device()};
}

meta::GradientPack Tensor::pack() const noexcept {
    return {this->storage_, this->flow_, this->gradient_, this->m_shape, dtype(), isRequired()};
}