# Finetuning-LLMs

Notebooks from my LLM fine-tuning experiments, December 2023 to January 2024. Open 3B and 7B
models, fine-tuned with QLoRA on free or cheap GPUs (Google Colab and Kaggle, mostly a single
Tesla T4).

Every notebook follows the same recipe: load the base model in 4-bit (bitsandbytes), add LoRA
adapters (PEFT), train with TRL's `SFTTrainer` on a small subset of the data, then push the
result to Hugging Face.

| Notebook | Base model | Dataset | What it learns | Result on Hugging Face |
|----------|------------|---------|----------------|------------------------|
| `gc-kag-gld-mistral-7b-ft-medmcqa-251223-ipynb-v5` | Mistral 7B Instruct v0.1 | MedMCQA (medical exam multiple choice) | Answer medical exam questions, about 45% accuracy | [Mistral_7B_i_v0.1_qlora_MedMCQA-v1](https://huggingface.co/dolo650/Mistral_7B_i_v0.1_qlora_MedMCQA-v1) |
| `ok-kag-ft-openllama3b-v2-product-desc-11124-v4` | OpenLLaMA 3B v2 | Red Dot product descriptions | Write a product description for a suggested product | [open_llama_3b_v2-qlora-instruct](https://huggingface.co/dolo650/open_llama_3b_v2-qlora-instruct) |
| `AIMKS_GC_done_of_Finetuning_Mistral_7B_mosaicml_15124` | Mistral 7B v0.1 | mosaicml/instruct-v3 | Generate the instruction or question for a given text | [Mistral-7B-mosaicml-instruct-v3-500](https://huggingface.co/dolo650/Mistral-7B-mosaicml-instruct-v3-500) |
| `done_GC_Unsloth_Alpaca_+_Mistral_7b_full_example_15_1_24` | Mistral 7B (Unsloth, 4-bit) | yahma/alpaca-cleaned | General instruction following; Unsloth loads faster and uses less memory | [Mistral-7B-lora-yahma-alpaca-unsloth-bnb](https://huggingface.co/dolo650/Mistral-7B-lora-yahma-alpaca-unsloth-bnb) |
| `kag-gld-Falcon7B-mental-health-heliosbrah-25124` | Falcon 7B (ybelkada/falcon-7b-sharded-bf16) | heliosbrahma/mental_health_chatbot_dataset | Supportive conversational replies | [falcon-7b-sharded-bf16-finetuned-mental-health-conversational](https://huggingface.co/dolo650/falcon-7b-sharded-bf16-finetuned-mental-health-conversational) |

## Notes

- **File names:** `gc` = run on Google Colab, `kag` = run on Kaggle. The numbers are dates,
  e.g. `251223` = 25 Dec 2023.
- **Short runs:** 60 to 500 training steps each. Enough to see the model change on one free T4;
  not production training.
- **LoRA settings** vary per notebook (rank 16 or 64, alpha 16 or 32) and are in the training cells.
- **Not for medical or mental-health advice.** The MedMCQA and mental-health models are learning
  experiments only.

## Run one

Open a notebook in Colab or Kaggle, pick a T4 GPU, and run the cells top to bottom. Pushing to
Hugging Face needs your own token; skip those cells to train locally only.
