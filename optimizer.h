
#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>
#include "analysis.h"

// Struct to hold our "Best Found" configuration
struct OptimizationResult {
    double mass_1;
    double mass_2;
    double coherence;
    double entropy;
};

// Structure of a Candidate Solution (DNA)
struct Candidate {
    double m1;
    double m2;
    double cod_score;
    double entropy;
};

class UniversalOptimizer {
private:
    std::mt19937 rng;
    // Mega-Evolution Settings
    const int POPULATION_SIZE = 2000; 
    const double MUTATION_RATE = 0.25; 
    const double MUTATION_STRENGTH = 50.0; // Increased strength to cover 1-5000 range

    double random_double(double min, double max) {
        std::uniform_real_distribution<double> dist(min, max);
        return dist(rng);
    }

public:
    UniversalOptimizer() {
        std::random_device rd;
        rng.seed(rd());
    }

    // The Evolutionary Loop
    template<typename EngineType>
    OptimizationResult find_optimal_configuration(EngineType& engine, int generations) {
        std::cout << "[Evolution] Spawning Generation 0 (Pop: " << POPULATION_SIZE << ")..." << std::endl;

        // 1. Initialize Population (Cosmic Scale 1.0 - 5000.0)
        std::vector<Candidate> population(POPULATION_SIZE);
        for (auto& p : population) {
            p.m1 = random_double(1.0, 5000.0);
            p.m2 = random_double(1.0, 5000.0);
            
            // CALLING NEW PURE OMEGA KERNEL
            // No time vector needed anymore, just masses
            auto wave = engine.gw_chirp(Eigen::VectorXd::LinSpaced(100000, 0.1, 1000.0), p.m1, p.m2);
            
            p.cod_score = InformationPhysics::compute_exact_cod(wave, 8);
            p.entropy   = InformationPhysics::compute_joint_entropy(wave);
        }

        Candidate global_best = population[0];

        // 2. Evolution Loop
        for (int gen = 0; gen < generations; ++gen) {
            // A. Selection (Survival of the Fittest CoD)
            std::sort(population.begin(), population.end(), 
                [](const Candidate& a, const Candidate& b) {
                    return a.cod_score > b.cod_score; // Descending order (Max CoD)
                });

            // Track Best
            if (population[0].cod_score > global_best.cod_score) {
                global_best = population[0];
                std::cout << "   [Gen " << gen << "] New Evolution Peak: " << global_best.cod_score 
                          << " (M1: " << global_best.m1 << ", M2: " << global_best.m2 << ")" << std::endl;
            }

            // B. Elitism
            int elite_count = POPULATION_SIZE / 10;
            std::vector<Candidate> next_gen;
            for (int i = 0; i < elite_count; ++i) next_gen.push_back(population[i]);

            // C. Breeding
            while (next_gen.size() < POPULATION_SIZE) {
                // Tournament Selection
                int p1_idx = std::rand() % (POPULATION_SIZE / 2);
                int p2_idx = std::rand() % (POPULATION_SIZE / 2);
                
                Candidate parent1 = population[p1_idx];
                Candidate parent2 = population[p2_idx];
                Candidate child;

                // Crossover
                child.m1 = (parent1.m1 + parent2.m1) / 2.0;
                child.m2 = (parent1.m2 + parent2.m2) / 2.0;

                // Mutation
                if (random_double(0, 1) < MUTATION_RATE) {
                    child.m1 += random_double(-MUTATION_STRENGTH, MUTATION_STRENGTH);
                    child.m2 += random_double(-MUTATION_STRENGTH, MUTATION_STRENGTH);
                    
                    // Clamp limits (Cosmic Scale)
                    if (child.m1 < 1.0) child.m1 = 1.0;
                    if (child.m2 < 1.0) child.m2 = 1.0;
                    if (child.m1 > 5000.0) child.m1 = 5000.0;
                    if (child.m2 > 5000.0) child.m2 = 5000.0;
                }

                // Evaluate Child (Pure Omega Engine)
                auto wave = engine.gw_chirp(Eigen::VectorXd::LinSpaced(100000, 0.1, 1000.0), child.m1, child.m2);
                
                child.cod_score = InformationPhysics::compute_exact_cod(wave, 8);
                child.entropy   = InformationPhysics::compute_joint_entropy(wave);

                next_gen.push_back(child);
            }
            population = next_gen;
        }

        OptimizationResult result;
        result.mass_1 = global_best.m1;
        result.mass_2 = global_best.m2;
        result.coherence = global_best.cod_score;
        result.entropy = global_best.entropy;
        return result;
    }
};

#endif
