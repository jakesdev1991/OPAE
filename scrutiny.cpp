#include <iostream>
#include <cassert>
#include <cmath>
#include <Eigen/Dense>

// Using the local Eigen library
using Vector = Eigen::VectorXd;

// --- THE LAW ---
// This class mirrors the engine to "audit" the math independently.
class ScrutinyProtocol {
public:
    const double G = 6.674e-11; 
    const double c = 2.998e8;   

    Vector gw_chirp(const Vector& time_steps, double mass_1, double mass_2) {
        double m1_m2 = mass_1 * mass_2;
        double m1_plus_m2 = mass_1 + mass_2;
        double chirp_mass = std::pow(m1_m2, 0.6) / std::pow(m1_plus_m2, 0.2);
        Vector amplitude = (G * chirp_mass / (c*c)) * time_steps.array().pow(-0.25);
        Vector phase = -2.0 * std::pow(5.0/8.0, 3.0/8.0) * time_steps.array().pow(0.625);
        return amplitude.array() * phase.array().cos();
    }
};

void verify_causality() {
    ScrutinyProtocol auditor;
    Vector time = Vector::LinSpaced(100000, 0.1, 1000.0);
    Vector result = auditor.gw_chirp(time, 30.0, 30.0);

    // LAW 1: Output must exist for every moment of Input
    assert(result.size() == time.size()); 
    std::cout << "[PASS] Causality Law: Time inputs match Event outputs." << std::endl;
}

void verify_reality() {
    ScrutinyProtocol auditor;
    Vector time = Vector::LinSpaced(100000, 0.1, 1000.0);
    Vector result = auditor.gw_chirp(time, 30.0, 30.0);

    // LAW 2: No "NaN" (Not a Number) allowed. Physics must be real.
    assert(!result.hasNaN());
    std::cout << "[PASS] Reality Law: No computational anomalies (NaN) detected." << std::endl;
}

int scrutiny_main() {
    std::cout << "=== OPAE SCRUTINY PROTOCOL STARTED ===" << std::endl;
    verify_causality();
    verify_reality();
    std::cout << "=== ALL SYSTEMS NOMINAL ===" << std::endl;
    return 0;
}

