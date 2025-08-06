# GPT-OSS-20B Setup for Perlmutter at NERSC

This repository contains scripts to set up and run OpenAI's GPT-OSS-20B model on the Perlmutter supercomputer at NERSC.

## Model Overview

GPT-OSS-20B is OpenAI's open-weight model with:
- 21B parameters with 3.6B active parameters (MoE architecture) 
- Native MXFP4 quantization for efficiency
- Configurable reasoning levels (low, medium, high)
- Apache 2.0 license

## Quick Start Guide

### 1. Request Exclusive GPU Node

On Perlmutter, you need exclusive GPU access for large models. Request a node:

```bash
salloc -C gpu -q interactive -t 30 -A <your_project_account> --gpus=4 --exclusive
```

Replace `<your_project_account>` with your NERSC project (e.g., `atlas`). After allocation, SSH to the node:

```bash
ssh nid003057  # Replace with your assigned node
```

### 2. Setup Python Virtual Environment

Create a virtual environment in your workspace (not home directory to avoid quota issues):

```bash
cd /global/cfs/cdirs/<project>/<username>/  # Or your preferred workspace
mkdir gpt-oss-20b && cd gpt-oss-20b
python -m venv venv
source venv/bin/activate
```

### 3. Install Required Packages

```bash
pip install transformers torch accelerate
```

### 4. Critical: Configure Cache Location

⚠️ **IMPORTANT**: By default, Hugging Face downloads models to your home directory (`~/.cache`), which has strict quotas on Perlmutter. The model files are ~14GB and will exceed your home quota.

**You MUST redirect the cache to scratch or project storage.**

Both chat scripts automatically handle this by setting these environment variables before importing transformers:

```python
# Set cache to scratch directory (already done in chat scripts)
scratch_dir = f"/pscratch/sd/<username>"
hf_cache_dir = f"{scratch_dir}/huggingface_cache"
os.environ['HF_HOME'] = hf_cache_dir
os.environ['HUGGINGFACE_HUB_CACHE'] = hf_cache_dir
os.environ['XDG_CACHE_HOME'] = scratch_dir
```

**If you modify the scripts, make sure to:**
1. Update the `scratch_dir` path to use your username
2. Keep the environment variable setup before any `transformers` imports

### 5. Run the Model

Two chat interfaces are provided:

#### Simple Text Format (Recommended)
```bash
python chat_gpt_oss_simple.py
```

#### Structured Chat Format  
```bash
python chat_gpt_oss.py
```

## Files in this Repository

- **`chat_gpt_oss.py`** - Interactive chat using structured message format
- **`chat_gpt_oss_simple.py`** - Interactive chat using simple text format (more reliable)
- **`requirements.txt`** - Python dependencies
- **`README.md`** - This setup guide

## Storage Requirements

- **Model files**: ~14GB (stored in scratch/pscratch)
- **Virtual environment**: ~2-3GB (store in project directories, not home)
- **Home directory usage**: Minimal (just scripts)

## Perlmutter-Specific Notes

### GPU Allocation Commands

**Interactive session (30 minutes):**
```bash
salloc -C gpu -q interactive -t 30 -A <account> --gpus=4 --exclusive
```

**Longer session (60 minutes):**
```bash
salloc -C gpu -q interactive -t 60 -A <account> --gpus=4 --exclusive
```

**With specific GPU memory:**
```bash
salloc -C gpu&hbm40g -q interactive -t 30 -A <account> --gpus=4 --exclusive
```

### Storage Paths on Perlmutter

- **Home directory**: `/global/homes/h/<username>` (15GB quota - avoid for large files)
- **Project directory**: `/global/cfs/cdirs/<project>/<username>` (large quota - use for environments)
- **Scratch directory**: `/pscratch/sd/<username>` (temporary, purged periodically - use for model cache)

### Troubleshooting

**1. "Disk quota exceeded" error:**
- Ensure you're using scratch directory for model cache
- Check the environment variables are set correctly
- Clean up old cache: `rm -rf ~/.cache/huggingface`

**2. "CUDA out of memory" error:**
- Make sure you have exclusive node access
- Check other processes aren't using GPU: `nvidia-smi`
- The scripts automatically handle memory management

**3. "Could not load model" error:**
- Verify you have `accelerate` package installed: `pip install accelerate`
- Ensure you're on a GPU node, not login node

## Chat Interface Usage

Once running, you can:
- Type questions and get responses
- Use `clear` to start new conversation  
- Use `quit` or `exit` to stop
- Use `debug` (simple version only) to see conversation history

Example interaction:
```
You: What is quantum computing?
Assistant: [Model response explaining quantum computing]
```

## Model Performance

On Perlmutter A100 GPUs:
- Model loading: ~2-3 minutes first time
- Response generation: ~2-5 seconds per response
- Memory usage: ~25-35GB GPU memory
- Works best with exclusive node access



### Environment Setup
```bash
# Create conda environment (recommended)
conda create -n gpt-oss python=3.10
conda activate gpt-oss

# Install dependencies
pip install -U transformers torch accelerate safetensors huggingface_hub kernels
```

## Reasoning Levels

The model supports three reasoning levels:

- **Low**: Fast responses for general dialogue
- **Medium**: Balanced speed and detail (default)
- **High**: Deep and detailed analysis

Set in system prompt: `"Reasoning: high"`

## Usage Examples

### Basic Chat
```python
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="openai/gpt-oss-20b",
    torch_dtype="auto",
    device_map="auto"
)

messages = [
    {"role": "system", "content": "You are a helpful assistant. Reasoning: medium"},
    {"role": "user", "content": "Explain neural networks"}
]

response = pipe(messages, max_new_tokens=256)
print(response[0]["generated_text"][-1]["content"])
```

### OpenAI-Compatible API (vLLM)
```python
import requests

response = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "openai/gpt-oss-20b",
    "messages": [
        {"role": "user", "content": "Hello!"}
    ],
    "max_tokens": 256
})

print(response.json()["choices"][0]["message"]["content"])
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `max_new_tokens`
   - Use `torch_dtype="auto"` or explicit quantization
   - Try single GPU mode

2. **Model Download Issues**
   - Ensure `huggingface_hub` is installed
   - Check network connectivity
   - Use `huggingface-cli login` if needed

3. **Import Errors**
   - Install all dependencies: `pip install -r requirements.txt`
   - Check Python environment activation

4. **Slow Inference**
   - Ensure GPU usage: check `torch.cuda.is_available()`
   - Use appropriate batch sizes
   - Consider vLLM for production use

### Performance Optimization

1. **For Interactive Use**: Use Transformers with `device_map="auto"`
2. **For Production**: Use vLLM server
3. **For Research**: Consider fine-tuning on your specific tasks

## Additional Resources

- [OpenAI GPT-OSS Documentation](https://gpt-oss.com/)
- [Hugging Face Model Page](https://huggingface.co/openai/gpt-oss-20b)
- [Harmony Response Format](https://github.com/openai/harmony)
- [NERSC Perlmutter Documentation](https://docs.nersc.gov/systems/perlmutter/)

## Support

For NERSC-specific issues, consult the NERSC documentation or submit a ticket.
For model-specific issues, refer to the OpenAI GPT-OSS documentation.

## License

GPT-OSS-20B is released under Apache 2.0 license. These setup scripts are provided as-is for educational and research purposes.
