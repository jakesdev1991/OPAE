#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <mutex>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <Eigen/Dense> 

// Include our libraries
#include "analysis.h" 
#include "optimizer.h"

using Vector = Eigen::VectorXd;

// ==========================================
// 1. THE LEDGER (Thread-Safe Logging)
// ==========================================
class Ledger {
private:
    std::string filepath;
    std::mutex log_mutex;

    std::string get_timestamp() {
        auto now = std::time(nullptr);
        auto tm = *std::localtime(&now);
        std::ostringstream oss;
        oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
        return oss.str();
    }

public:
    Ledger(std::string path) : filepath(path) {
        std::ofstream file(filepath, std::ios::app);
    }

    void log(std::string component, std::string status, std::string details) {
        std::lock_guard<std::mutex> lock(log_mutex);
        std::ofstream file(filepath, std::ios::app);
        if (file.is_open()) {
            file << "{\"timestamp\": \"" << get_timestamp() << "\", "
                 << "\"component\": \"" << component << "\", "
                 << "\"status\": \"" << status << "\", "
                 << "\"details\": \"" << details << "\"}\n";
        }
    }
};

// ==========================================
// 2. THE ENGINE (The Physics)
// ==========================================
class OmegaEngine {
public:
    const double G = 6.674e-11;
    const double c = 2.998e8;

    // The Core Gravitational Wave Function
    Vector gw_chirp(const Vector& time_steps, double mass_1, double mass_2) {
        double m1_m2 = mass_1 * mass_2;
        double m1_plus_m2 = mass_1 + mass_2;
        double chirp_mass = std::pow(m1_m2, 0.6) / std::pow(m1_plus_m2, 0.2);

        // Amplitude & Phase Calculation (SIMD optimized via Eigen)
        Vector amplitude = (G * chirp_mass / (c*c)) * time_steps.array().pow(-0.25);
        Vector phase = -2.0 * std::pow(5.0/8.0, 3.0/8.0) * time_steps.array().pow(0.625);
        
        return amplitude.array() * phase.array().cos();
    }
};

// ==========================================
// 3. SCRUTINY (The Law)
// ==========================================
class Scrutiny {
public:
    static bool audit_engine(OmegaEngine& engine, Ledger& ledger) {
        std::cout << "[Scrutiny] Auditing Engine Laws..." << std::endl;
        Vector time = Vector::LinSpaced(100000, 0.1, 1000.0);
        Vector result = engine.gw_chirp(time, 10.0, 10.0);

        if (result.size() != time.size()) { 
            ledger.log("Scrutiny", "FAIL", "Causality violation"); 
            return false; 
        }
        if (result.hasNaN()) { 
            ledger.log("Scrutiny", "FAIL", "Reality violation (NaN)"); 
            return false; 
        }
        ledger.log("Scrutiny", "PASS", "All laws upheld");
        return true;
    }
};

// ==========================================
// MAIN EXECUTION (The Protocol)
// ==========================================
int trinity_main() {
    // 1. Initialize Ledger
    Ledger opae_ledger("ledger.jsonl");
    opae_ledger.log("System", "STARTUP", "OPAE Protocol V3.1 (Target: Exact CoD)");

    // 2. Initialize Engine & Optimizer
    OmegaEngine engine;
    UniversalOptimizer optimizer;

    // 3. Audit First (The Law)
    if (!Scrutiny::audit_engine(engine, opae_ledger)) {
        std::cerr << ">> Scrutiny Failed. System Halted." << std::endl;
        return 1;
    }

    // 4. Run Optimization Loop (The Logic)
    std::cout << ">> Engaging Universal Optimizer..." << std::endl;
    std::cout << ">> Target Metric: Exact Coherence of Detail (CoD)" << std::endl;
    
    // Run 2000 iterations to ensure high convergence
    OptimizationResult best = optimizer.find_optimal_configuration(engine, 2000);

    // 5. Report & Log
    std::cout << "------------------------------------------------" << std::endl;
    std::cout << ">> OPTIMIZATION COMPLETE" << std::endl;
    std::cout << ">> Max CoD: " << best.coherence << std::endl;
    std::cout << ">> S_joint: " << best.entropy << std::endl;
    std::cout << ">> Optimal Masses: M1=" << best.mass_1 << ", M2=" << best.mass_2 << std::endl;

    std::ostringstream log_msg;
    log_msg << "Optimization Complete. Best CoD: " << best.coherence 
            << " | S_joint: " << best.entropy
            << " | M1: " << best.mass_1 << " M2: " << best.mass_2;
    opae_ledger.log("Optimizer", "SUCCESS", log_msg.str());

    return 0;
}
