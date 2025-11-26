#include <iostream>
#include <vector>
#include <iomanip>
#include "opae_manager.h"
#include "tensor.h"
#include "pinn.h"

int deploy_main() {
    OpaeManager::getInstance().init();
    std::cout << "=== OPAE ORACLE: DEPLOYMENT MODE ===" << std::endl;

    // 1. Initialize Blank Brain
    std::vector<int> architecture = {2, 16, 16, 1};
    PINN brain(architecture);

    // 2. Load the Trained Wisdom
    brain.load_model("omega_brain.bin");

    // 3. Interactive Loop
    double m1, m2;
    std::cout << std::fixed << std::setprecision(4);

    while (true) {
        std::cout << "\nEnter Mass 1 (or 0 to quit): ";
        std::cin >> m1;
        if (m1 == 0) break;
        std::cout << "Enter Mass 2: ";
        std::cin >> m2;

        // 4. Consult the Oracle
        Tensor input(1, 2);
        input.upload({(float)m1 / 100.0f, (float)m2 / 100.0f}); // Normalize

        Tensor& output = brain.forward(input);
        float prediction = output.download()[0] * 4.0f; // Denormalize

        std::cout << "---------------------------------" << std::endl;
        std::cout << ">> PREDICTED CoD: " << prediction << std::endl;
        
        if (prediction > 2.8) std::cout << "   (Status: HIGH COHERENCE DETECTED)" << std::endl;
        else if (prediction < 1.0) std::cout << "   (Status: NOISE DOMINATED)" << std::endl;
        else std::cout << "   (Status: Moderate Structure)" << std::endl;
        std::cout << "---------------------------------" << std::endl;
    }

    return 0;
}
