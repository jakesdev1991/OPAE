#include <iostream>
#include <vector>
#include <CL/cl.h>

// The OpenCL C code for the GPU (the "kernel")
// This is just a simple C-like function
const char *kernelSource = R"(
    __kernel void vector_add(__global const float *A,
                             __global const float *B,
                             __global float *C,
                             const unsigned int n) {
        
        // Get the global ID of this "thread"
        int i = get_global_id(0);

        // Make sure we're not out of bounds
        if (i < n) {
            C[i] = A[i] + B[i];
        }
    }
)";

int main() {
    // 1. Setup Host Data
    const unsigned int N = 1000;
    std::vector<float> A(N, 1.0f); // A = [1.0, 1.0, ...]
    std::vector<float> B(N, 2.0f); // B = [2.0, 2.0, ...]
    std::vector<float> C(N, 0.0f); // C = [0.0, 0.0, ...]

    // 2. Setup OpenCL Platform and Device
    cl_platform_id platform;
    cl_device_id device;
    cl_int err;

    err = clGetPlatformIDs(1, &platform, NULL);
    err |= clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if (err != CL_SUCCESS) {
        std::cerr << "Error: Failed to find a GPU device." << std::endl;
        return 1;
    }

    // 3. Create Context and Command Queue
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, 0, &err);

    // 4. Create and Build the Program
    cl_program program = clCreateProgramWithSource(context, 1, &kernelSource, NULL, &err);
    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        std::cerr << "Error: Failed to build program." << std::endl;
        // You can add code here to get build logs if it fails
        return 1;
    }

    // 5. Create the Kernel
    cl_kernel kernel = clCreateKernel(program, "vector_add", &err);

    // 6. Create Device Buffers
    cl_mem bufferA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * N, A.data(), &err);
    cl_mem bufferB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * N, B.data(), &err);
    cl_mem bufferC = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(float) * N, NULL, &err);

    // 7. Set Kernel Arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufferA);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufferB);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufferC);
    err |= clSetKernelArg(kernel, 3, sizeof(unsigned int), &N);

    // 8. Execute the Kernel
    size_t globalSize = N; // Number of "threads" to run
    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &globalSize, NULL, 0, NULL, NULL);

    // 9. Read Results Back to Host
    err = clEnqueueReadBuffer(queue, bufferC, CL_TRUE, 0, sizeof(float) * N, C.data(), 0, NULL, NULL);

    // 10. Verify Results
    bool success = true;
    for (int i = 0; i < N; i++) {
        if (C[i] != 3.0f) { // 1.0 + 2.0 = 3.0
            success = false;
            break;
        }
    }

    if (success) {
        std::cout << "✅ SUCCESS: GPU calculation is correct!" << std::endl;
        std::cout << "   (C[0] = " << C[0] << ", C[" << N - 1 << "] = " << C[N - 1] << ")" << std::endl;
    } else {
        std::cout << "❌ FAILURE: GPU calculation is incorrect." << std::endl;
    }

    // 11. Cleanup
    clReleaseMemObject(bufferA);
    clReleaseMemObject(bufferB);
    clReleaseMemObject(bufferC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}

