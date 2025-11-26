#include <iostream>
#include <cmath>
#include <Eigen/Dense> // The only dependency you need

// Use Eigen's dynamic vector (works like numpy.array)
using Vector = Eigen::VectorXd;

class OmegaPhysics {
public:
    // Constants for the Chirp Mass calculation
    const double G = 6.674e-11; // Gravitational Constant
    const double c = 2.998e8;   // Speed of light

    // Generate the Gravitational Wave Chirp
    // Returns a generic Vector (replaces numpy array)
    Vector gw_chirp(const Vector& time_steps, double mass_1, double mass_2) {
        
        // 1. Calculate Chirp Mass (M_c)
        // Formula: M_c = (m1 * m2)^0.6 / (m1 + m2)^0.2
        double m1_m2 = mass_1 * mass_2;
        double m1_plus_m2 = mass_1 + mass_2;
        double chirp_mass = std::pow(m1_m2, 0.6) / std::pow(m1_plus_m2, 0.2);

        // 2. Calculate Amplitude A(t)
        // Approximation: A(t) scales with chirp_mass and time^(-1/4)
        // This line does element-wise operations on the WHOLE array at once (SIMD)
        Vector amplitude = (G * chirp_mass / (c*c)) * time_steps.array().pow(-0.25);

        // 3. Calculate Phase Phi(t)
        // Approximation: Phase evolves as time^(5/8)
        Vector phase = -2.0 * std::pow(5.0/8.0, 3.0/8.0) * time_steps.array().pow(0.625);

        // 4. Compute Waveform
        // h(t) = A(t) * cos(Phi(t))
        Vector waveform = amplitude.array() * phase.array().cos();

        return waveform;
    }
};

int grav_main() {
    OmegaPhysics physics;

    // Create a time vector from 0.1 to 10.0 with 100 steps
    // (Equivalent to numpy.linspace(0.1, 10, 100))
    Vector time = Vector::LinSpaced(100000, 0.1, 1000.0);

    // Run the physics engine
    Vector result = physics.gw_chirp(time, 30.0, 35.0);

    std::cout << "Calculated " << result.size() << " data points for GW Chirp." << std::endl;
    std::cout << "First value: " << result[0] << std::endl;

    return 0;
}
