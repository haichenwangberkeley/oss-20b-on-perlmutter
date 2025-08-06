#!/usr/bin/env python3
"""
Interactive chat script for GPT-OSS-20B - Simple Text Format
Based on OpenAI's example code, modified for better compatibility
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
    print("Loading GPT-OSS-20B model (Simple Text Format)...")
    print("This may take a few minutes on first run...")
    print(f"Using cache directory: {hf_cache_dir}")
    
    # Check available space
    import shutil
    total, used, free = shutil.disk_usage(scratch_dir)
    print(f"Scratch space: {free // (1024**3):.1f}GB free of {total // (1024**3):.1f}GB total")
    
    model_id = "openai/gpt-oss-20b"
    
    # Load the model with full GPU access (since we have exclusive node)
    pipe = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        model_kwargs={
            "cache_dir": hf_cache_dir,
            "low_cpu_mem_usage": True,
        }
    )
    
    print("✓ Model loaded successfully!")
    print(f"Using device: {pipe.model.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print()
    
    # Interactive chat loop
    print("GPT-OSS-20B Interactive Chat (Simple Format)")
    print("=" * 45)
    print("Type your questions/instructions below.")
    print("Type 'quit' or 'exit' to stop.")
    print("Type 'clear' to start a new conversation.")
    print("Type 'debug' to see conversation history.")
    print()
    
    conversation_history = ""  # Use simple text format instead of chat format
    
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
                
            if not user_input:
                continue
            
            # Build conversation as simple text
            if conversation_history:
                prompt = f"{conversation_history}\nYou: {user_input}\nAssistant:"
            else:
                prompt = f"You: {user_input}\nAssistant:"
            
            print("Assistant: ", end="", flush=True)
            
            # Generate response
            start_time = time.time()
            
            outputs = pipe(
                prompt,
                max_new_tokens=25600,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=pipe.tokenizer.eos_token_id,
                return_full_text=False  # Only return the generated part
            )
            
            # Extract the assistant's response (much simpler now)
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
            
            # Show generation time
            elapsed_time = time.time() - start_time
            print(f"\n[Generated in {elapsed_time:.2f} seconds]")
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Continuing...\n")

if __name__ == "__main__":
    main()
