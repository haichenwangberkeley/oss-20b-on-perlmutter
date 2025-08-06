#!/usr/bin/env python3
"""
Interactive chat script for GPT-OSS-120B
Based on OpenAI's example code - 120B parameter version
"""

import os

# Set Hugging Face cache to scratch directory BEFORE importing transformers
scratch_dir = f"/pscratch/sd/h/haichen"
hf_cache_dir = f"{scratch_dir}/huggingface_cache"
os.makedirs(hf_cache_dir, exist_ok=True)
os.environ['HF_HOME'] = hf_cache_dir
# Removed deprecated TRANSFORMERS_CACHE - HF_HOME handles this now
os.environ['HUGGINGFACE_HUB_CACHE'] = hf_cache_dir
os.environ['XDG_CACHE_HOME'] = scratch_dir  # This overrides the default ~/.cache

from transformers import pipeline
import torch
import time

def main():
    print("Loading GPT-OSS-120B model (Large 120B parameter version)...")
    print("⚠️  WARNING: This model requires significant GPU memory!")
    print("This may take several minutes on first run...")
    print(f"Using cache directory: {hf_cache_dir}")
    
    # Check available space
    import shutil
    total, used, free = shutil.disk_usage(scratch_dir)
    print(f"Scratch space: {free // (1024**3):.1f}GB free of {total // (1024**3):.1f}GB total")
    
    # Check GPU memory
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            print(f"GPU {i}: {props.name} - {memory_gb:.1f}GB total memory")
    
    model_id = "openai/gpt-oss-120b"
    
    # Load the model with very aggressive memory management for 120B parameters
    print("\n🔧 Loading with maximum memory optimization for 120B model...")
    
    # Clear any cached memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    try:
        pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype=torch.bfloat16,  # Essential for memory efficiency
            device_map="auto",  # Distribute across all available GPUs
            model_kwargs={
                "cache_dir": hf_cache_dir,
                "low_cpu_mem_usage": True,
                "load_in_8bit": True,  # Enable 8-bit quantization to reduce memory
                "offload_folder": f"{scratch_dir}/offload_120b",  # Disk offload
                "offload_buffers": True,  # Enable buffer offloading
                "max_memory": {i: "35GiB" for i in range(torch.cuda.device_count())},  # Limit per GPU
            }
        )
    except Exception as e:
        print(f"❌ Failed to load with 8-bit quantization: {e}")
        print("🔄 Trying with CPU offloading...")
        
        # Fallback: try with more aggressive CPU offloading
        pipe = pipeline(
            "text-generation",
            model=model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            model_kwargs={
                "cache_dir": hf_cache_dir,
                "low_cpu_mem_usage": True,
                "offload_folder": f"{scratch_dir}/offload_120b",
                "offload_buffers": True,
                "max_memory": {
                    i: "30GiB" for i in range(torch.cuda.device_count())
                },  # Even more conservative memory limits
            }
        )
    
    print("✓ GPT-OSS-120B loaded successfully!")
    
    # Show device information
    if hasattr(pipe.model, 'hf_device_map'):
        print(f"Device mapping: {pipe.model.hf_device_map}")
    
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            cached = torch.cuda.memory_reserved(i) / (1024**3)
            print(f"GPU {i}: {allocated:.1f}GB allocated, {cached:.1f}GB cached")
    print()
    
    # Interactive chat loop
    print("GPT-OSS-120B Interactive Chat (Simple Format)")
    print("=" * 50)
    print("Type your questions/instructions below.")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'clear' to start a new conversation.")
    print("Type 'debug' to see conversation history.")
    print("Type 'memory' to check GPU memory usage.")
    print()
    
    conversation_history = ""  # Use simple text format
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'clear':
                conversation_history = ""
                print("Conversation cleared.")
                continue
                
            if user_input.lower() == 'debug':
                print("\n--- Conversation History ---")
                print(conversation_history if conversation_history else "(empty)")
                print("--- End History ---\n")
                continue
                
            if user_input.lower() == 'memory':
                print("\n--- GPU Memory Status ---")
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        allocated = torch.cuda.memory_allocated(i) / (1024**3)
                        cached = torch.cuda.memory_reserved(i) / (1024**3)
                        total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                        print(f"GPU {i}: {allocated:.1f}GB/{total:.1f}GB allocated ({allocated/total*100:.1f}%)")
                else:
                    print("CUDA not available")
                print("--- End Memory Status ---\n")
                continue
                
            if not user_input:
                continue
            
            # Build conversation as simple text
            if conversation_history:
                prompt = f"{conversation_history}\nYou: {user_input}\nAssistant:"
            else:
                prompt = f"You: {user_input}\nAssistant:"
            
            print("Assistant: ", end="", flush=True)
            
            # Generate response with 120B-optimized settings
            start_time = time.time()
            
            outputs = pipe(
                prompt,
                max_new_tokens=512,  # Increased for 120B model's capabilities
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=pipe.tokenizer.eos_token_id,
                return_full_text=False  # Only return the generated part
            )
            
            # Extract the assistant's response
            assistant_response = outputs[0]["generated_text"].strip()
            
            # Stop at newlines or "You:" to avoid the model continuing the conversation
            if "\nYou:" in assistant_response:
                assistant_response = assistant_response.split("\nYou:")[0].strip()
            if "\n\n" in assistant_response:
                assistant_response = assistant_response.split("\n\n")[0].strip()
            
            print(assistant_response)
            
            # Update conversation history
            if conversation_history:
                conversation_history = f"{conversation_history}\nYou: {user_input}\nAssistant: {assistant_response}"
            else:
                conversation_history = f"You: {user_input}\nAssistant: {assistant_response}"
            
            # Show generation time and memory usage
            elapsed_time = time.time() - start_time
            print(f"\n[Generated in {elapsed_time:.2f} seconds]")
            
            # Show GPU memory after generation
            if torch.cuda.is_available():
                max_memory_used = max(torch.cuda.memory_allocated(i) / (1024**3) for i in range(torch.cuda.device_count()))
                print(f"[Peak GPU memory: {max_memory_used:.1f}GB]")
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except torch.cuda.OutOfMemoryError as e:
            print(f"\n❌ GPU Out of Memory Error!")
            print("Try reducing conversation history or use 'clear' command.")
            print("The 120B model requires significant GPU memory.")
            print("Consider using the 20B model instead for your hardware.\n")
        except Exception as e:
            print(f"\nError: {e}")
            print("Continuing...\n")

if __name__ == "__main__":
    main()
