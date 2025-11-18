#include <iostream>
#include <vector>
#include <CL/cl.h>

// Define the matrix size (e.g., 256x256)
// Keep this a power of 2 for simplicity (e.g., 64, 128, 256)
// A large size will keep the GPU busy.
const int WIDTH = 256;
const int N = WIDTH * WIDTH; // Total number of elements

// The OpenCL C code for the GPU (the "kernel")
// This kernel performs: C = A * B
const char *kernelSource = R"(
    __kernel void matrix_multiply(__global const float *A,
                                  __global const float *B,
                                  __global float *C,
                                  const int width) {
        
        // Get the global 2D ID of this "thread"
        int col = get_global_id(0); // Our C matrix column
        int row = get_global_id(1); // Our C matrix row

        // Make sure we're not out of bounds
        if (row < width && col < width) {
            
            float sum = 0.0f;

            // This is the core matrix multiplication loop
            // for (k = 0 to width)
            //   sum += A[row][k] * B[k][col]
            for (int k = 0; k < width; k++) {
                sum += A[row * width + k] * B[k * width + col];
            }

            // Store the final result in C[row][col]
            C[row * width + col] = sum;
        }
    }
)";

int main() {
    // 1. Setup Host Data
    std::vector<float> A(N);
    std::vector<float> B(N);
    std::vector<float> C(N, 0.0f); // Result matrix, init to 0

    // Fill A and B with test data
    // A = a simple ramp, B = identity matrix
    // The result C should just be A
    for (int i = 0; i < N; i++) {
        A[i] = (float)i;
        B[i] = (float)0.0f;
    }
    for (int i = 0; i < WIDTH; i++) {
        B[i * WIDTH + i] = 1.0f; // B is an identity matrix
    }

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
        return 1;
    }

    // 5. Create the Kernel
    cl_kernel kernel = clCreateKernel(program, "matrix_multiply", &err);

    // 6. Create Device Buffers
    cl_mem bufferA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * N, A.data(), &err);
    cl_mem bufferB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * N, B.data(), &err);
    cl_mem bufferC = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(float) * N, NULL, &err);

    // 7. Set Kernel Arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufferA);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufferB);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufferC);
    err |= clSetKernelArg(kernel, 3, sizeof(int), &WIDTH);

    // 8. Execute the Kernel
    // This is the new part: we define a 2D global size
    size_t globalSize[2] = { (size_t)WIDTH, (size_t)WIDTH };
    
    std::cout << "Launching " << WIDTH << "x" << WIDTH << " kernel..." << std::endl;
    err = clEnqueueNDRangeKernel(queue, kernel, 2, NULL, globalSize, NULL, 0, NULL, NULL);

    // 9. Read Results Back to Host
    err = clEnqueueReadBuffer(queue, bufferC, CL_TRUE, 0, sizeof(float) * N, C.data(), 0, NULL, NULL);

    // 10. Verify Results
    std::cout << "Verifying results..." << std::endl;
    bool success = true;
    for (int i = 0; i < N; i++) {
        // Since B was an identity matrix, C should equal A
        if (C[i] != A[i]) {
            std::cout << "   Validation FAILED at index " << i << "! (Got " << C[i] << ", expected " << A[i] << ")" << std::endl;
            success = false;
            break;
        }
    }

    if (success) {
        std::cout << "✅ SUCCESS: GPU matrix multiplication is correct!" << std::endl;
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

