#ifndef OMEGA_PURE_GPU_H
#define OMEGA_PURE_GPU_H

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include "opae_manager.h"
#include "tensor.h"
#include <CL/cl.h>
#include <Eigen/Dense>

// =================================================================================
//   THE OMEGA KERNEL
//   Replaces General Relativity with Information Geometry (Dimension 4 Theory)
// =================================================================================
const char* KERNEL_PURE_OMEGA_SOURCE = R"(
__kernel void gw_generate_kernel(__global float* output, 
                                 const float mass_1, 
                                 const float mass_2, 
                                 const float time_step, 
                                 const float noise_level,
                                 const int N) {
    int i = get_global_id(0);
    if (i >= N) return;

    // 1. Time Evolution (Dimension 3: Rate)
    float t = (i + 1) * time_step;
    
    // 2. Calculate Chain Overlap Density (Phi)
    // Theory: Perfect Symmetry = High Overlap (Singularity)
    //         Asymmetry = Low Overlap (Mass)
    float total_mass = mass_1 + mass_2 + 1e-9f;
    float difference = fabs(mass_1 - mass_2);
    float symmetry_factor = 1.0f - (difference / total_mass);
    
    // Phi Base: Scales with Mass, maximized by Symmetry
    float phi_base = total_mass * symmetry_factor;
    
    // Cosmic Shredding: Phi decays as the signal propagates (Metric Stretching)
    float phi_t = phi_base / (1.0f + 0.05f * t);

    // 3. Dynamic Planck Length (l_P)
    // Scale shrinks as Information Density (Phi) increases
    const float L0 = 1.0e-28f;    
    const float PHI_0 = 5000.0f;  // Singularity Limit
    const float PHI_C = 1000.0f;  
    
    float l_p = L0 * exp((PHI_0 - phi_t) / PHI_C);

    // 4. Effective Speed of Causality (c_eff)
    // High density slows the rate of change (Time Dilation)
    const float C_VACUUM = 3.0e8f;
    float metric_factor = exp(-2.0f * phi_t / PHI_0);
    float c_eff = C_VACUUM * sqrt(metric_factor);

    // 5. Generate The Signal
    // Amplitude = Interaction of Scale (l_p) and Density (phi)
    float amplitude = (l_p * phi_t) * pow(t + 0.1f, -0.25f);
    
    // Phase = Governed by the local speed of causality
    float phase = -2.0f * (c_eff * t * 1e-7f); 

    float signal = amplitude * cos(phase);

    // 6. Inject Vacuum Fluctuations
    float seed = (float)i;
    float sn = sin(seed * 12.9898f) * 43758.5453f;
    float noise_raw = sn - floor(sn);
    float noise = (noise_raw * 2.0f) - 1.0f;
    
    float scaled_noise = noise * noise_level * 1.0e-25f;

    output[i] = signal + scaled_noise;
}
)";

class OmegaPureGPU {
private:
    cl_kernel kernel;
    cl_program program;
    int data_size;
    float time_step;
    float current_noise_level;

public:
    OmegaPureGPU(int size = 100000, float dt = 0.0001f, float noise_lvl = 0.0f) 
        : data_size(size), time_step(dt), current_noise_level(noise_lvl) {
        
        OpaeManager& manager = OpaeManager::getInstance();
        
        int err;
        program = clCreateProgramWithSource(manager.context, 1, &KERNEL_PURE_OMEGA_SOURCE, NULL, &err);
        err |= clBuildProgram(program, 0, NULL, NULL, NULL, NULL);
        
        if (err != CL_SUCCESS) {
            std::cerr << "[GPU] Error building Pure Omega kernel. Code: " << err << std::endl;
        }

        kernel = clCreateKernel(program, "gw_generate_kernel", &err);
        if (err != CL_SUCCESS) std::cerr << "[GPU] Kernel Creation Error: " << err << std::endl;
    }

    // New Function Name: gw_generate (Replaces gw_chirp)
    Eigen::VectorXd gw_chirp(const Eigen::VectorXd& time, double m1, double m2) {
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
