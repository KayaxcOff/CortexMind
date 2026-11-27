//
// Created by muham on 26.11.2026.
//

#include "CortexMind/framework/Engine/CUDA/status.cuh"

using namespace cortex::_fw::nv;

status::status(const cublasStatus_t status) : m_value(status) {}

status::~status() = default;

cublasStatus_t status::code() const noexcept {
    return this->m_value;
}

bool status::isSuccess() const noexcept {
    return this->m_value == CUBLAS_STATUS_SUCCESS;
}

std::string status::ToString() const {
    if (isSuccess()) {
        return "success";
    }
    return "error";
}