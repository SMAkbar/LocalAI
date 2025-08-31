# Local AI Setup and Running Guide

This guide provides step-by-step instructions for setting up and running the Local AI project on your local machine.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Cloning the Repository](#cloning-the-repository)
3. [Project Setup](#project-setup)
4. [Running the Application](#running-the-application)
5. [Troubleshooting](#troubleshooting)
6. [Development Workflow](#development-workflow)

## Prerequisites

Before you begin, ensure you have the following installed on your system:

### System Requirements
- **Operating System**: macOS 12.0 (Monterey) or later, Linux, or Windows 10/11
- **Memory**: Minimum 8GB RAM, recommended 16GB+ for optimal performance
- **Storage**: SSD with at least 10GB free space
- **Processor**: Modern multi-core processor (Apple Silicon M1/M2/M3 recommended for macOS)

### Required Software
- **Git**: Version 2.30.0 or later
- **Go**: Version 1.21 or later (for building from source)
- **Docker**: Version 20.10 or later (recommended for easy deployment)
- **Make**: For building and running the project

### macOS Specific Requirements
- **Apple Silicon (M1/M2/M3)**: Excellent performance with Metal Performance Shaders (MPS)
- **Intel Mac**: CPU-only inference, slower but functional
- **GPU Support**: Apple Metal for Apple Silicon, no CUDA support on macOS

## Cloning the Repository

### Step 1: Clone the Repository

```bash
# Clone the repository using HTTPS
git clone https://github.com/mudler/LocalAI.git

# Or clone using SSH (if you have SSH keys configured)
git clone git@github.com-personal:SMAkbar/LocalAI.git

# Navigate to the project directory
cd LocalAI
```

### Step 2: Verify the Clone

```bash
# Check the repository status
git status

# List all files and directories
ls -la

# Check the remote origin
git remote -v
```

### Step 3: Checkout the Correct Branch

```bash
# List all available branches
git branch -a

# Switch to the main branch (or your preferred branch)
git checkout main

# Pull the latest changes
git pull origin main
```

## Project Setup

### Step 1: Environment Setup

```bash
# Verify Go installation
go version

# Verify Make installation
make --version

# Set Go environment variables (if needed)
export GOPATH=$HOME/go
export PATH=$PATH:$GOPATH/bin
```

### Step 2: Install Dependencies

```bash
# Install Go dependencies
go mod download

# Install Go tools (optional, for development)
make install-go-tools
```

### Step 3: Environment Configuration

```bash
# Copy the example environment file (if it exists)
cp .env.example .env 2>/dev/null || echo "# Create .env file if needed" > .env

# Edit the environment file with your configuration
nano .env
# or
code .env
```

**Example `.env` configuration:**
```env
# API Configuration
DEBUG=true

# Model Configuration
MODELS_PATH=./models

# Optional: Specify models to run
# MODELS=phi-2,llama2-7b-chat
```

### Step 4: Download AI Models

```bash
# Create models directory
mkdir -p models

# Download a sample model (example with Phi-2)
curl -L https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_0.gguf -o models/phi-2.Q4_0.gguf

# Or download Llama 2 (larger model)
curl -L https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/resolve/main/llama-2-7b-chat.ggmlv3.q4_0.bin -o models/llama2-7b-chat.ggmlv3.q4_0.bin

# Verify the download
ls -la models/
```

## Running the Application

### Method 1: Build and Run from Source (Go)

```bash
# Build the application
make build

# Run the application
./local-ai

# Or run with specific configuration
./local-ai --debug --models-path ./models
```

### Method 2: Using Docker (Recommended)

```bash
# Build the Docker image
docker build -t local-ai .

# Run the container
docker run -d \
  --name local-ai \
  -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/.env:/app/.env \
  local-ai

# Check container status
docker ps

# View logs
docker logs local-ai
```

### Method 3: Using Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Method 4: Development Mode

```bash
# Install development dependencies
make install-go-tools

# Run with hot reload (using air or similar)
go install github.com/cosmtrek/air@latest
air

# Or run with debug flags
./local-ai --debug --models-path ./models --threads 4
```

## Verifying the Setup

### Step 1: Check Application Status

```bash
# Test the API endpoint
curl http://localhost:8080/health

# Expected response:
# {"status": "healthy", "timestamp": "2024-01-01T00:00:00Z"}
```

### Step 2: Test AI Model Inference

```bash
# Test with a simple prompt
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-api-key" \
  -d '{
    "model": "llama2-7b-chat",
    "messages": [{"role": "user", "content": "Hello, how are you?"}],
    "max_tokens": 100
  }'
```

### Step 3: Check Logs

```bash
# View application logs
tail -f logs/app.log

# Or if using Docker
docker logs -f local-ai
```

## Troubleshooting

### Common Issues and Solutions

#### Issue 1: Port Already in Use
```bash
# Check what's using the port
lsof -i :8080

# Kill the process
kill -9 <PID>

# Or use a different port
python main.py --port 8081
```

#### Issue 2: Model Not Found
```bash
# Verify model files exist
ls -la models/

# Check model path in configuration
grep MODEL_PATH .env

# Re-download the model if needed
curl -L <model-url> -o models/<model-name>
```

#### Issue 3: Memory Issues
```bash
# Check available memory
free -h  # Linux
vm_stat   # macOS

# Use smaller model variants
# Download q4_0 or q4_1 quantized models instead of full precision
```

#### Issue 4: Python Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Clear pip cache
pip cache purge

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Performance Optimization

#### For macOS (Apple Silicon)
```bash
# Enable Metal Performance Shaders
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Use optimized model formats
# Prefer GGML/GGUF formats over PyTorch models
```

#### For Linux/Windows
```bash
# Enable CPU optimizations
export OMP_NUM_THREADS=$(nproc)

# Use appropriate model formats
# Prefer ONNX or TensorRT optimized models
```

## Development Workflow

### Step 1: Setting Up Development Environment

```bash
# Install development tools
make install-go-tools

# Install Go linting tools
go install golang.org/x/lint/golint@latest
go install github.com/golangci/golangci-lint/cmd/golangci-lint@latest

# Set up pre-commit hooks (if available)
pre-commit install
```

### Step 2: Code Quality Checks

```bash
# Run linting
golangci-lint run

# Run tests
make test

# Run specific test packages
go test ./pkg/... -v
go test ./core/... -v

# Run benchmarks
go test -bench=. ./pkg/...
```

### Step 3: Making Changes

```bash
# Create a new feature branch
git checkout -b feature/new-feature

# Make your changes
# ... edit files ...

# Stage and commit changes
git add .
git commit -m "feat: add new feature"

# Push to remote
git push origin feature/new-feature
```

### Step 4: Testing Changes

```bash
# Build and run the application with your changes
make build
./local-ai --debug

# Test the new functionality
curl http://localhost:8080/your-new-endpoint

# Run the test suite
make test
```

## Additional Resources

### Documentation
- [AI Model Deployment Guide](./ai-model-deployment-guide.md)
- [API Reference](./api-reference.md)
- [Model Configuration](./model-configuration.md)

### External Resources
- [LocalAI GitHub Repository](https://github.com/mudler/LocalAI)
- [Hugging Face Models](https://huggingface.co/models)
- [GGML Model Repository](https://huggingface.co/TheBloke)

### Support
- [GitHub Issues](https://github.com/mudler/LocalAI/issues)
- [Discord Community](https://discord.gg/localai)
- [Documentation Wiki](https://github.com/mudler/LocalAI/wiki)

## Conclusion

You should now have a fully functional Local AI setup running on your machine. The application provides a local alternative to cloud-based AI services, giving you full control over your AI models and data.

For production deployments, consider:
- Setting up proper logging and monitoring
- Implementing security measures
- Using reverse proxies (nginx, Apache)
- Setting up SSL/TLS certificates
- Implementing rate limiting and authentication

Happy coding with Local AI! 🚀
