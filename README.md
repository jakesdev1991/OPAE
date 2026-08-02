# OPAE - Omega Processing & Analytics Engine

High-performance C++ computational engine for physics simulations, neural network inference, and gravitational modeling. Features GPU acceleration via OpenCL, SIMD-optimized math kernels, and a modular plugin architecture.

## Overview

OPAE provides:

- **Core Engine**: Lock-free task scheduler with work-stealing
- **GPU Acceleration**: OpenCL kernels for matrix ops, convolutions
- **Physics Modules**: Gravitational simulation, wave propagation
- **Neural Network**: PINN (Physics-Informed Neural Networks) support
- **Optimization**: Gradient-based and evolutionary optimizers

## Architecture

```
OPAE/
├── analysis.h/.cpp         # Signal analysis utilities
├── deploy.cpp              # Deployment utilities
├── main.cpp                # Entry point
├── matrix_multiply.cpp     # SIMD matrix operations
├── omega_gpu.h             # OpenCL GPU abstraction
├── omega_gravitational.cpp # Gravitational physics
├── omega_pure_gpu.h        # Pure GPU kernels
├── opae_manager.h          # Engine lifecycle management
├── opae_trinity.cpp        # Trinity compute pattern
├── optimizer.h             # Optimization algorithms
├── pinn.h                  # Physics-Informed Neural Nets
├── scrutiny.cpp            # Scrutiny protocol integration
├── tensor.h                # Tensor operations
├── trainer.cpp             # Model training pipeline
├── vector_add.cpp          # Vector operations
└── wave*.png               # Visualization outputs
```

## Quick Start

```bash
# Prerequisites: C++20 compiler, CMake 3.20+, OpenCL headers

# Build
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
ninja

# Run
./opae_engine
```

## Configuration

See `opae_config.txt` for runtime configuration options.

## Development

```bash
# Format
clang-format -i *.cpp *.h

# Static analysis
clang-tidy *.cpp -checks=*

# Build with sanitizers
cmake .. -DCMAKE_BUILD_TYPE=Debug -DSANITIZE=address,undefined
```

## GPU Support

Requires OpenCL 2.0+ compatible device:
- AMD ROCm
- NVIDIA CUDA (via OpenCL)
- Intel oneAPI

## License

See [LICENSE](LICENSE) for details.