#pragma once
#include <CL/cl.h>
#include <iostream>
#include <vector> // NEW: for build log

class OpaeManager {
public:
    cl_context context;
    cl_command_queue queue;
    cl_device_id device;

    static OpaeManager& getInstance() {
        static OpaeManager instance;
        return instance;
    }

    void init() {
        cl_platform_id platform;
        cl_int err;

        err = clGetPlatformIDs(1, &platform, NULL);
        err |= clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
        if (err != CL_SUCCESS) {
            std::cerr << "Error: Failed to find a GPU device." << std::endl;
            exit(1);
        }

        context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
        queue = clCreateCommandQueueWithProperties(context, device, 0, &err);
        std::cout << "OpaeManager initialized for " << getDeviceName() << std::endl;
    }

    std::string getDeviceName() {
        char name[128];
        clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
        return std::string(name);
    }

    // UPDATED: buildKernel now prints build errors
    cl_kernel buildKernel(const char* kernelSource, const char* kernelName) {
        cl_int err;
        cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
        
        // Build the kernel
        err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
        
        // --- NEW: Check for build errors ---
        if (err != CL_SUCCESS) {
            std::cerr << "Error: Failed to build program '" << kernelName << "'" << std::endl;
            
            size_t log_size;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
            std::vector<char> log(log_size);
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), NULL);
            
            std::cerr << "--- Build Log ---" << std::endl << log.data() << "--- End Log ---" << std::endl;
            exit(1);
        }
        // --- End New ---

        cl_kernel kernel = clCreateKernel(program, kernelName, &err);
        clReleaseProgram(program);
        return kernel;
    }

    OpaeManager(const OpaeManager&) = delete;
    void operator=(const OpaeManager&) = delete;

private:
    OpaeManager() {}
    ~OpaeManager() {
        clReleaseCommandQueue(queue);
        clReleaseContext(context);
    }
};
