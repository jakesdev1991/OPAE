#ifndef ANALYSIS_H
#define ANALYSIS_H

#include <cmath>
#include <vector>
#include <numeric>
#include <Eigen/Dense>

using Vector = Eigen::VectorXd;

class InformationPhysics {
private:
    // --- NEW: LOW-PASS FILTER ---
    // Smooths out the high-frequency static so CoD only measures the Physics.
    static Vector apply_noise_filter(const Vector& raw, int window_size = 20) {
        Vector filtered = raw; // Copy dimensions
        int N = raw.size();
        
        // Simple Moving Average
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            int count = 0;
            
            for (int w = -window_size/2; w <= window_size/2; ++w) {
                int idx = i + w;
                if (idx >= 0 && idx < N) {
                    sum += raw[idx];
                    count++;
                }
            }
            filtered[i] = sum / count;
        }
        return filtered;
    }

    static double calculate_segment_entropy(const Vector& data, int bins = 50) {
        if (data.size() == 0) return 0.0;

        double min_val = data.minCoeff();
        double max_val = data.maxCoeff();
        double range = max_val - min_val;

        if (range <= 1e-40) return 0.0; 

        std::vector<int> histogram(bins, 0);
        for (int i = 0; i < data.size(); ++i) {
            int bin_idx = (int)((data[i] - min_val) / range * bins);
            if (bin_idx >= bins) bin_idx = bins - 1; 
            if (bin_idx < 0) bin_idx = 0;
            histogram[bin_idx]++;
        }

        double entropy = 0.0;
        double total_count = (double)data.size();
        for (int count : histogram) {
            if (count > 0) {
                double p = count / total_count;
                entropy -= p * std::log(p);
            }
        }
        return entropy;
    }

public:
    // 1. S_joint (Entropy of the whole system)
    static double compute_joint_entropy(const Vector& data) {
        return calculate_segment_entropy(data);
    }

    // 2. Exact CoD (Coherence of Detail)
    // NOW WITH AUTO-FILTERING
    static double compute_exact_cod(const Vector& raw_data, int regions = 8) {
        if (raw_data.size() < regions) return 0.0;

        // STEP 1: CLEAN THE DATA
        // We filter out the noise first. If the signal is weak, this flats it to zero.
        Vector data = apply_noise_filter(raw_data);

        // STEP 2: MEASURE STRUCTURE
        double s_joint = calculate_segment_entropy(data);
        double sum_individual = 0.0;
        int segment_size = data.size() / regions;

        for (int i = 0; i < regions; ++i) {
            Vector segment = data.segment(i * segment_size, segment_size);
            sum_individual += calculate_segment_entropy(segment);
        }

        double cod = (sum_individual - s_joint) / (double)regions;
        return cod;
    }
};

#endif
