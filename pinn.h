#ifndef PINN_H
#define PINN_H

#include <vector>
#include <cmath>
#include <iostream>
#include <fstream>
#include <random>
#include "tensor.h"
#include "opae_manager.h"

static float rand_float() {
    return (float)rand() / (float)RAND_MAX;
}

struct Layer {
    Tensor weights;
    Tensor bias;
    Tensor A; 
    Tensor Z; 
    
    int input_size;
    int output_size;

    Layer(int in, int out) : 
        input_size(in), output_size(out),
        weights(out, in), bias(out, 1), 
        A(out, 1), Z(out, 1) 
    {
        // Xavier Initialization
        std::vector<float> w_data(out * in);
        float scale = sqrt(2.0f / (in + out));
        for (int i = 0; i < out * in; ++i) {
            w_data[i] = (rand_float() * 2.0f - 1.0f) * scale;
        }
        weights.upload(w_data);

        std::vector<float> b_data(out, 0.0f);
        bias.upload(b_data);
    }
};

class PINN {
public:
    std::vector<Layer> layers;

    PINN(const std::vector<int>& architecture) {
        for (size_t i = 0; i < architecture.size() - 1; ++i) {
            layers.emplace_back(architecture[i], architecture[i+1]);
        }
    }

    // --- 1. FORWARD PASS ---
    Tensor& forward(Tensor& input) {
        Tensor* prev_A = &input; 

        for (auto& layer : layers) {
            std::vector<float> W = layer.weights.download();
            std::vector<float> B = layer.bias.download();
            std::vector<float> X = prev_A->download();
            std::vector<float> Z_vals(layer.output_size);
            std::vector<float> A_vals(layer.output_size);

            for(int r=0; r<layer.output_size; ++r) {
                float sum = B[r];
                for(int c=0; c<layer.input_size; ++c) {
                    sum += W[r * layer.input_size + c] * X[c];
                }
                Z_vals[r] = sum;
                A_vals[r] = std::tanh(sum);
            }
            
            layer.Z.upload(Z_vals);
            layer.A.upload(A_vals);
            prev_A = &layer.A;
        }
        return layers.back().A;
    }

    // --- 2. TRAIN ONE STEP ---
    void train_one_step(Tensor& input, const std::vector<float>& target, float learning_rate) {
        forward(input);

        Layer& out_layer = layers.back();
        std::vector<float> A_out = out_layer.A.download();
        std::vector<float> deltas(out_layer.output_size);

        for(int i=0; i<out_layer.output_size; ++i) {
            float error = A_out[i] - target[i];
            float derivative = 1.0f - (A_out[i] * A_out[i]);
            deltas[i] = 2.0f * error * derivative;
        }

        for (int i = layers.size() - 1; i >= 0; --i) {
            Layer& curr = layers[i];
            
            std::vector<float> prev_A_data;
            if (i == 0) {
                prev_A_data = input.download(); 
            } else {
                prev_A_data = layers[i-1].A.download();
            }

            std::vector<float> W = curr.weights.download();
            std::vector<float> B = curr.bias.download();
            std::vector<float> next_deltas(curr.input_size, 0.0f);

            for(int r=0; r<curr.output_size; ++r) {
                float delta = deltas[r];
                B[r] -= learning_rate * delta;
                for(int c=0; c<curr.input_size; ++c) {
                    float gradient = delta * prev_A_data[c];
                    next_deltas[c] += W[r * curr.input_size + c] * delta;
                    W[r * curr.input_size + c] -= learning_rate * gradient;
                }
            }

            curr.weights.upload(W);
            curr.bias.upload(B);

            if (i > 0) {
                std::vector<float> prev_A_vals = layers[i-1].A.download();
                for(int k=0; k<curr.input_size; ++k) {
                    float derivative = 1.0f - (prev_A_vals[k] * prev_A_vals[k]);
                    next_deltas[k] *= derivative;
                }
                deltas = next_deltas;
            }
        }
    }

    // --- 3. PERSISTENCE MODULE ---
    void save_model(const std::string& filename) {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error saving model!" << std::endl;
            return;
        }
        for (auto& layer : layers) {
            std::vector<float> w = layer.weights.download();
            std::vector<float> b = layer.bias.download();
            file.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
            file.write(reinterpret_cast<const char*>(b.data()), b.size() * sizeof(float));
        }
        std::cout << ">> Model saved to " << filename << std::endl;
        file.close();
    }

    void load_model(const std::string& filename) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error loading model!" << std::endl;
            return;
        }
        for (auto& layer : layers) {
            size_t w_size = layer.output_size * layer.input_size;
            size_t b_size = layer.output_size;
            std::vector<float> w(w_size);
            std::vector<float> b(b_size);
            file.read(reinterpret_cast<char*>(w.data()), w_size * sizeof(float));
            file.read(reinterpret_cast<char*>(b.data()), b_size * sizeof(float));
            layer.weights.upload(w);
            layer.bias.upload(b);
        }
        std::cout << ">> Model loaded from " << filename << std::endl;
        file.close();
    }
}; 

#endif
