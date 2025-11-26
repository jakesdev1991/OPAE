#include <iostream>
#include <fstream> 
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <sstream>
#include <Eigen/Dense>

#include "opae_manager.h"
#include "tensor.h"
#include "omega_pure_gpu.h" // Using the Dimension 4 Engine
#include "analysis.h" 
#include "optimizer.h"

struct AppConfig {
    int mode = 0;
    double m1 = 0;
    double m2 = 0;
    double noise = 0;
    int gens = 0;
    bool loaded_from_file = false;
};

AppConfig load_config(const std::string& filename) {
    AppConfig config;
    std::ifstream file(filename);
    if (!file.is_open()) return config; 

    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string key, val_str;
        if (std::getline(ss, key, '=') && std::getline(ss, val_str)) {
            if (key == "MODE") config.mode = std::stoi(val_str);
            else if (key == "MASS1") config.m1 = std::stod(val_str);
            else if (key == "MASS2") config.m2 = std::stod(val_str);
            else if (key == "NOISE") config.noise = std::stod(val_str);
            else if (key == "GENS") config.gens = std::stoi(val_str);
        }
    }
    config.loaded_from_file = true;
    return config;
}

void save_waveform(const Eigen::VectorXd& wave, std::string filename) {
    std::ofstream file(filename);
    file << "Time_Step,Strain\n";
    for (int i = 0; i < wave.size(); ++i) {
        if (i % 10 == 0) file << i << "," << wave[i] << "\n";
    }
    std::cout << ">> Waveform saved to " << filename << std::endl;
}

int main() {
    OpaeManager::getInstance().init();
    std::cout << "\n==========================================" << std::endl;
    std::cout << "   OPAE: PURE OMEGA ENGINE (DIMENSION 4)" << std::endl;
    std::cout << "==========================================" << std::endl;

    AppConfig config = load_config("opae_config.txt");

    if (config.loaded_from_file) {
        std::cout << ">> AUTO-PILOT ENGAGED (Mode " << config.mode << ")" << std::endl;
    } else {
        std::cout << "\nSelect Operation Mode:" << std::endl;
        std::cout << "1. SINGLE SIMULATION" << std::endl;
        std::cout << "2. EVOLUTIONARY OPTIMIZATION" << std::endl;
        std::cout << ">> Input Choice: ";
        std::cin >> config.mode;

        if (config.mode == 1) {
            std::cout << "Enter Mass 1: "; std::cin >> config.m1;
            std::cout << "Enter Mass 2: "; std::cin >> config.m2;
            std::cout << "Enter Noise Level: "; std::cin >> config.noise;
        } else if (config.mode == 2) {
            std::cout << "Enter Noise Level: "; std::cin >> config.noise;
            std::cout << "Enter Generations: "; std::cin >> config.gens;
        }
    }

    // --- MODE 1: SINGLE RUN ---
    if (config.mode == 1) {
        std::cout << ">> Initializing Dimension 4 Physics Kernel..." << std::endl;
        OmegaPureGPU engine(100000, 0.0001f, (float)config.noise);

        std::cout << ">> Generating Spacetime (M1=" << config.m1 << ", M2=" << config.m2 << ")..." << std::endl;
        
        Eigen::VectorXd wave = engine.gw_chirp(Eigen::VectorXd::LinSpaced(100000, 0.1, 1000.0), config.m1, config.m2);

        double cod = InformationPhysics::compute_exact_cod(wave, 8);
        double entropy = InformationPhysics::compute_joint_entropy(wave);

        std::cout << "---------------------------------" << std::endl;
        std::cout << "RESULTS FOR MASS " << config.m1 << " / " << config.m2 << std::endl;
        std::cout << "Exact CoD: " << cod << std::endl;
        std::cout << "Entropy:   " << entropy << std::endl;
        std::cout << "---------------------------------" << std::endl;

        save_waveform(wave, "omega_pure_run.csv");
    }
    // --- MODE 2: EVOLUTION (RESTORED) ---
    else if (config.mode == 2) {
        std::cout << ">> Initializing Evolution (Gens: " << config.gens << ")..." << std::endl;
        
        // Initialize Pure Omega Engine
        OmegaPureGPU engine(100000, 0.0001f, (float)config.noise);
        
        UniversalOptimizer optimizer;
        std::cout << ">> Starting Optimization Loop..." << std::endl;
        
        // Run Genetic Algorithm
        OptimizationResult best = optimizer.find_optimal_configuration(engine, config.gens);

        std::cout << "\n=== EVOLUTION COMPLETE ===" << std::endl;
        std::cout << "Best Mass 1: " << best.mass_1 << std::endl;
        std::cout << "Best Mass 2: " << best.mass_2 << std::endl;
        std::cout << "Max CoD:     " << best.coherence << std::endl;
        
        // Save the winner
        Eigen::VectorXd winning_wave = engine.gw_chirp(Eigen::VectorXd::LinSpaced(100000, 0.1, 1000.0), best.mass_1, best.mass_2);
        save_waveform(winning_wave, "omega_evolution_winner.csv");
    }

    return 0;
}
