#pragma once
#include <CL/cl.h>
#include <vector>
#include <iostream>
#include "opae_manager.h"

// This class wraps a cl_mem buffer (GPU memory)
// UPDATED: Now handles Reference Counting (Rule of Three)
class Tensor {
public:
    cl_mem data;
    size_t rows;
    size_t cols;

    // 1. Constructor: create new GPU memory
    Tensor(size_t r, size_t c) : rows(r), cols(c), data(nullptr) {
        cl_int err;
        cl_context context = OpaeManager::getInstance().context;
        if (context == nullptr) {
            std::cerr << "CRITICAL ERROR: OpenCL Context is null in Tensor constructor!" << std::endl;
            exit(1);
        }
        
        data = clCreateBuffer(context, CL_MEM_READ_WRITE, rows * cols * sizeof(float), NULL, &err);
        
        if (err != CL_SUCCESS) {
            std::cerr << "Failed to create buffer! Err: " << err << std::endl;
            exit(1);
        }
    }

    // 2. Destructor: Release memory
    ~Tensor() {
        if (data) {
            clReleaseMemObject(data);
        }
    }

    // 3. Copy Constructor (THE FIX)
    // When a Tensor is copied (e.g., by std::vector resizing), 
    // we must tell OpenCL to increment the reference count.
    Tensor(const Tensor& other) : rows(other.rows), cols(other.cols), data(other.data) {
        if (data) {
            clRetainMemObject(data); // Increment ref count
        }
    }

    // 4. Copy Assignment Operator
    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            // Release our current memory
            if (data) clReleaseMemObject(data);
            
            // Copy new data
            rows = other.rows;
            cols = other.cols;
            data = other.data;
            
            // Retain new memory
            if (data) clRetainMemObject(data);
        }
        return *this;
    }

    // Upload data from CPU to GPU
    void upload(const std::vector<float>& hostData) {
        if (hostData.size() != rows * cols) {
             std::cerr << "Upload size mismatch!" << std::endl;
             return;
        }
        cl_command_queue queue = OpaeManager::getInstance().queue;
        cl_int err = clEnqueueWriteBuffer(queue, data, CL_TRUE, 0, rows * cols * sizeof(float), hostData.data(), 0, NULL, NULL);
        if (err != CL_SUCCESS) std::cerr << "Tensor upload failed: " << err << std::endl;
    }

    // Download data from GPU to CPU
    std::vector<float> download() {
        std::vector<float> hostData(rows * cols);
        cl_command_queue queue = OpaeManager::getInstance().queue;
        cl_int err = clEnqueueReadBuffer(queue, data, CL_TRUE, 0, rows * cols * sizeof(float), hostData.data(), 0, NULL, NULL);
        if (err != CL_SUCCESS) std::cerr << "Tensor download failed: " << err << std::endl;
        return hostData;
    }
};
