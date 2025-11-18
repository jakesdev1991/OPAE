#ifndef OMEGA_GPU_H
#define OMEGA_GPU_H

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include "opae_manager.h"
#include "tensor.h"
#include <CL/cl.h>
#include <Eigen/Dense>

// The OpenCL Kernel Source (FIXED NOISE MATH)
const char* KERNEL_GW_SOURCE = R"(
__kernel void gw_chirp_kernel(__global float* output, 
                              const float mass_1, 
                              const float mass_2, 
                              const float time_step, 
                              const float noise_level,
                              const int N) {
    int i = get_global_id(0);
    if (i >= N) return;

    float t = (i + 1) * time_step;
    
    const float G = 6.674e-11f;
    const float c = 2.998e8f;
    
    float m1_m2 = mass_1 * mass_2;
    float m1_plus_m2 = mass_1 + mass_2;
    float chirp_mass = pow(m1_m2, 0.6f) / pow(m1_plus_m2, 0.2f);
    
    float amplitude = (G * chirp_mass / (c*c)) * pow(t, -0.25f);
    float phase = -2.0f * pow(0.625f, 0.375f) * pow(t, 0.625f);
    
    // --- NOISE GENERATION (Fixed for OpenCL) ---
    float seed = (float)i;
    // Standard GLSL-style hash using sin/floor instead of fract
    float sn = sin(seed * 12.9898f) * 43758.5453f;
    float noise = sn - floor(sn); 
    
    // Map 0..1 to -1..1
    noise = (noise * 2.0f) - 1.0f;
    
    // Scale noise relative to the signal amplitude (approx 1e-25)
    float scaled_noise = noise * noise_level * 1.0e-25f;

    output[i] = (amplitude * cos(phase)) + scaled_noise;
}
)";

class OmegaGPU {
private:
    cl_kernel kernel;
    cl_program program;
    int data_size;
    float time_step;
    float current_noise_level;

public:
    OmegaGPU(int size = 100000, float dt = 0.0001f, float noise_lvl = 0.0f) 
        : data_size(size), time_step(dt), current_noise_level(noise_lvl) {
        
        OpaeManager& manager = OpaeManager::getInstance();
        
        int err;
        program = clCreateProgramWithSource(manager.context, 1, &KERNEL_GW_SOURCE, NULL, &err);
        err |= clBuildProgram(program, 0, NULL, NULL, NULL, NULL);
        
        // Simplified error check that doesn't need device_id
        if (err != CL_SUCCESS) {
            std::cerr << "[GPU] Error building kernel. Error Code: " << err << std::endl;
        }

        kernel = clCreateKernel(program, "gw_chirp_kernel", &err);
        if (err != CL_SUCCESS) std::cerr << "[GPU] Kernel Creation Error: " << err << std::endl;
    }

    void set_noise(float level) {
        current_noise_level = level;
    }

    Eigen::VectorXd gw_chirp(const Eigen::VectorXd& ignored_time, double m1, double m2) {
        OpaeManager& manager = OpaeManager::getInstance();

        Tensor output_tensor(1, data_size); 

        float f_m1 = (float)m1;
        float f_m2 = (float)m2;
        float f_dt = time_step;
        float f_noise = current_noise_level;
        
        clSetKernelArg(kernel, 0, sizeof(cl_mem), &output_tensor.data);
        clSetKernelArg(kernel, 1, sizeof(float), &f_m1);
        clSetKernelArg(kernel, 2, sizeof(float), &f_m2);
        clSetKernelArg(kernel, 3, sizeof(float), &f_dt);
        clSetKernelArg(kernel, 4, sizeof(float), &f_noise);
        clSetKernelArg(kernel, 5, sizeof(int), &data_size);

        size_t global_work_size = data_size;
        clEnqueueNDRangeKernel(manager.queue, kernel, 1, NULL, &global_work_size, NULL, 0, NULL, NULL);
        
        std::vector<float> raw_data = output_tensor.download();

        Eigen::VectorXd result(data_size);
        for(int i=0; i<data_size; ++i) result[i] = (double)raw_data[i];
        
        return result;
    }
};

#endif
