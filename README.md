# PaliGemma Vision Language Model from Scratch

A complete implementation of the PaliGemma Vision Language Model (VLM) built from scratch using PyTorch. This project demonstrates how to build and run inference on a multimodal model that can understand both images and text.

## Overview

PaliGemma is a vision-language model that combines:
- **SigLIP Vision Encoder**: Processes images into visual tokens
- **Gemma Language Model**: Generates text based on visual and textual inputs
- **Multimodal Fusion**: Seamlessly combines visual and textual representations

## Project Structure

```
├── modelling_gemma.py          # Gemma language model implementation
├── modelling_siglip.py         # SigLIP vision encoder implementation  
├── processing_paligemma.py     # Image and text preprocessing
├── inference.py                # Main inference script
├── utils.py                    # Model loading utilities
├── launch_inference.sh         # Inference launch script
├── inference_image.png         # Sample image for testing
└── Different_Attentions.png    # Attention mechanism visualization
```

## Key Features

### 🔧 **From-Scratch Implementation**
- Custom Gemma transformer architecture with RoPE embeddings
- SigLIP vision encoder with patch embeddings
- KV-cache optimization for efficient generation
- Multi-head attention with GQA (Grouped Query Attention)

### 🎯 **Advanced Attention Mechanisms**
- **Multi-Head Attention**: Standard attention for text processing
- **Grouped Query Attention (GQA)**: Efficient attention for long sequences
- **Cross-Attention**: Vision-language fusion
- **Rotary Position Embeddings (RoPE)**: Better positional understanding

### ⚡ **Optimized Inference**
- KV-cache for faster generation
- Top-p sampling for diverse outputs
- Temperature control for creativity
- CPU/GPU support

## Installation

```bash
pip install torch torchvision transformers pillow fire safetensors
```

## Usage

### Quick Start

1. **Download a PaliGemma model** (e.g., from Hugging Face):
```bash
# Example: Download google/paligemma-3b-pt-224 model
# Refer to huggingface for this. Place the downloaded folder in the same directory.
```

2. **Run inference**:
```bash
# Using the launch script
chmod +x launch_inference.sh
./launch_inference.sh

# Or run directly with Python
python inference.py \
    --model_path "/path/to/model" \
    --prompt "Describe this image:" \
    --image_file_path "inference_image.png" \
    --max_tokens_to_generate 100 \
    --temperature 0.8 \
    --top_p 0.9 \
    --do_sample True
```

### Parameters

- `model_path`: Path to the PaliGemma model directory
- `prompt`: Text prompt for the model
- `image_file_path`: Path to input image
- `max_tokens_to_generate`: Maximum tokens to generate (default: 100)
- `temperature`: Sampling temperature (default: 0.8)
- `top_p`: Top-p sampling parameter (default: 0.9)
- `do_sample`: Enable sampling (default: False)
- `only_cpu`: Force CPU usage (default: False)

## Architecture Details

### Vision Encoder (SigLIP)
- **Patch Embeddings**: Converts images to patch tokens
- **Transformer Layers**: Processes visual information
- **Image Tokens**: Fixed number of visual tokens per image

### Language Model (Gemma)
- **RoPE Embeddings**: Rotary position embeddings
- **Multi-Head Attention**: Self-attention with GQA
- **Feed-Forward Networks**: MLP layers with SwiGLU activation
- **Layer Normalization**: Pre-norm architecture

### Multimodal Fusion
- **Cross-Attention**: Language model attends to visual tokens
- **Image Token Integration**: Visual tokens are prepended to text
- **Unified Generation**: Single model generates text from both modalities

## Implementation Highlights

### KV-Cache Optimization
```python
class KVCache:
    def __init__(self):
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
```

### Top-p Sampling
```python
def _sample_top_p(probs: torch.Tensor, p: float):
    # Implements nucleus sampling for diverse generation
```

### Image Processing Pipeline
- Resize to model's expected dimensions
- Normalize using ImageNet statistics
- Convert to tensor format
- Add special image tokens

## Model Loading

The project includes utilities to load models from Hugging Face format:
- Supports `.safetensors` model files
- Automatic weight tying
- Device placement (CPU/GPU)
- Configuration loading

## Examples

### Image Captioning
```python
prompt = "Describe this image:"
image_path = "your_image.jpg"
```

### Visual Question Answering
```python
prompt = "What is the main object in this image?"
image_path = "your_image.jpg"
```

### Detailed Analysis
```python
prompt = "Analyze this image in detail, describing the objects, colors, and composition:"
image_path = "your_image.jpg"
```

## Performance Notes

- **Memory Usage**: ~6GB VRAM for 3B parameter model
- **Generation Speed**: ~10-20 tokens/second on GPU
- **Image Resolution**: 224x224 pixels (configurable)
- **Context Length**: Supports long text sequences

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- 8GB+ RAM (16GB+ recommended)

## License

This implementation is for educational purposes. Please check the original PaliGemma model license for commercial usage.

## Contributing

Feel free to submit issues and enhancement requests!

## Acknowledgments

- Google Research for the original PaliGemma model
- Hugging Face for the transformers library
- The open-source community for PyTorch and related tools
- Umar Jamil's [Coding a MultiModal Vision Language Model from scratch tutorial](https://www.youtube.com/watch?v=vAmKB7iPkWw&t=20583s)
