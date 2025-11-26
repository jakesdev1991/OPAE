#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <random>
#include <Eigen/Dense>

#include "opae_manager.h"
#include "tensor.h"
#include "pinn.h"       
#include "omega_gpu.h"   
#include "analysis.h"    

int trainer_main() {
    std::cout << "=== OPAE: PINN TRAINING (COSMIC SCALE 1-5000) ===" << std::endl;
    
    OpaeManager::getInstance().init();

    // 1. Initialize Engine
    // Noise Level 2.0 (Standard Interference)
    OmegaGPU engine(50000, 0.0002f, 2.0f); 
    
    // 2. Initialize Brain
    std::vector<int> architecture = {2, 16, 16, 1};
    PINN brain(architecture);
    
    std::cout << ">> Neural Network Initialized. Input Scaling: / 5000.0" << std::endl;

    // 3. Training Loop
    int EPOCHS = 5000; // More epochs needed for a larger range
    float learning_rate = 0.01f; 
    std::mt19937 rng(std::random_device{}());
    
    // UPDATED RANGE: From Stars (1.0) to Singularities (5000.0)
    std::uniform_real_distribution<float> dist(1.0f, 5000.0f);

    std::cout << ">> Starting Deep Training..." << std::endl;
    std::cout << "------------------------------------------------" << std::endl;

    for (int i = 0; i < EPOCHS; ++i) {
        double m1 = dist(rng);
        double m2 = dist(rng);

        // Run Physics
        Eigen::VectorXd wave = engine.gw_chirp(Eigen::VectorXd(), m1, m2);
        double true_cod = InformationPhysics::compute_exact_cod(wave, 8);

        // NORMALIZE INPUTS (CRITICAL CHANGE)
        // We divide by 5000.0 so the neural net sees values between 0.0 and 1.0
        Tensor input(1, 2);
        input.upload({(float)m1 / 5000.0f, (float)m2 / 5000.0f});

        // NORMALIZE TARGET
        float target_scaled = (float)true_cod / 4.0f;

        // Train
        brain.train_one_step(input, {target_scaled}, learning_rate);

        if (i % 250 == 0) {
            Tensor& prediction = brain.forward(input);
            float pred_actual = prediction.download()[0] * 4.0f;
            float loss = (pred_actual - true_cod) * (pred_actual - true_cod);

            std::cout << "Epoch " << i 
                      << " | M1: " << (int)m1 << " M2: " << (int)m2
                      << " | True: " << std::fixed << std::setprecision(4) << true_cod 
                      << " | Pred: " << pred_actual 
                      << " | Loss: " << std::scientific << loss << std::endl;
        }
    }

    std::cout << "------------------------------------------------" << std::endl;
    std::cout << ">> TRAINING COMPLETE." << std::endl;
    
    brain.save_model("omega_brain.bin");
    
    return 0;
}
