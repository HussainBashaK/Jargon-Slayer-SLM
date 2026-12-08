Jargon Slayer SLM

AI Researcher Intern Assignment — Option 1

1. Project Overview

Jargon Slayer SLM is a small language model fine-tuning project designed to convert noisy Hinglish textile-business WhatsApp messages into structured JSON.

Textile businesses commonly receive messages containing product names, quantities, colours, prices and delivery requirements. These messages may contain spelling variations, abbreviations and mixed Hindi-English language.

The objective is to extract the required information accurately using a fine-tuned small language model.

2. Expected JSON Output

The model extracts six fields:

- "item"
- "quantity"
- "unit"
- "color"
- "intent"
- "delivery"

Allowed values

Intent:

- "order"
- "price_check"
- "availability_check"
- "delivery_status"

Unit: "m" or "null"

Delivery:

- "today"
- "tomorrow"
- "day_after_tomorrow"
- "next_week"
- "null"

Missing information is represented using JSON "null".

Example

Input:

"Bhai 500m poly cotton blue chahiye kal tak rate kya hai"

Expected JSON:

{
  "item": "poly cotton",
  "quantity": 500,
  "unit": "m",
  "color": "blue",
  "intent": "price_check",
  "delivery": "tomorrow"
}

3. Base Model

- Model: Qwen/Qwen2.5-1.5B-Instruct
- Model licence: Apache 2.0
- Model source: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Fine-tuning method: QLoRA
- Quantization: 4-bit NF4
- Adaptation: LoRA

4. LoRA Training Configuration

The training configuration used in the notebook:

Parameter| Value
LoRA rank| 16
LoRA alpha| 32
Dropout| 0.05
Bias| none
Learning rate| 0.0002
Batch size| 2
Epochs| 3
Maximum sequence length| 384
Quantization| 4-bit NF4
Compute data type| float16
Double quantization| Enabled

Target modules:

"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"

5. Dataset

The assignment dataset structure:

- 50 manual-label candidates: 30 training and 20 held-out test messages.
- 150 synthetic training messages.
- Total training examples: 180.
- Held-out test examples: 20.

Dataset files

- "manual_labels_50_candidates.csv"
- "synthetic_train_150_candidates.csv"
- "training_data_180_candidates.csv"
- "heldout_test_20_candidates.csv"

Label review status: The notebook initially generates candidate labels using rule-based extraction. The 50 manual-label candidates and 150 synthetic labels must be personally checked and corrected before claiming that they are verified labels.

Template-family split status: The current notebook does not contain a "family_id" column or a demonstrated template-family grouping method. Template-family separation has not yet been verified. This needs to be addressed before claiming full compliance with the assignment's split requirement.

6. Repository Structure

Jargon-Slayer-SLM/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── jargon_slayer_slm_complete_assignment.ipynb
│
├── src/
│   ├── train.py
│   ├── inference.py
│   └── score.py
│
├── data/
│   ├── manual_labels_50_candidates.csv
│   ├── synthetic_train_150_candidates.csv
│   ├── training_data_180_candidates.csv
│   └── heldout_test_20_candidates.csv
│
├── adapter/
│   └── qwen_jargon_slayer_lora/
│
└── results/
    └── base_vs_finetuned_results.csv

The adapter folder must contain the actual trained adapter files before submission.

7. Installation and Setup

Requirements

- Python
- PyTorch
- Transformers
- PEFT
- Accelerate
- BitsAndBytes
- Pandas
- NumPy
- CUDA-compatible GPU

Install dependencies:

pip install -r requirements.txt

A GPU is recommended for 4-bit QLoRA training.

Run the training script

python src/train.py

The script fine-tunes the Qwen model and saves the LoRA adapter.

Run inference

After saving the trained adapter:

python src/inference.py --message "Sir 1000 meter white denim next week price batao"

The script generates a structured JSON response.

Run evaluation

python src/score.py

The evaluation script compares base and fine-tuned model predictions on the held-out test dataset.

8. Training Results

The saved notebook output records the following training losses:

Epoch| Training Loss
1| 0.0291
2| 0.0053
3| 0.0017

Recorded runtime GPU: NVIDIA Tesla T4.

These are the recorded notebook outputs and should be checked against the final run logs.

9. Evaluation Results

The reported Cell 33 results:

Model| Correct| Total| Exact Match
Base model| 18| 20| 90%
Fine-tuned model| 18| 20| 90%

Evaluation formula

Exact Match (%) = (Fully correct JSON records / Total test records) × 100

A prediction is counted as correct only when all six required fields have the correct values and types. Invalid JSON or any missing or incorrect field receives zero.

Both models must use the same 20 held-out messages, prompt and decoding settings.

Observation: Both models achieved the same reported exact-match score. This experiment did not demonstrate an accuracy improvement from fine-tuning.

10. Failure Case

Input:

"Ek baar 200 metres linen parso tak iska rate kya hai"

Expected JSON:

{
  "item": "linen",
  "quantity": 200,
  "unit": "m",
  "color": null,
  "intent": "price_check",
  "delivery": "day_after_tomorrow"
}

Observed incorrect output:

{
  "item": "linen",
  "quantity": 200,
  "unit": "m",
  "color": null,
  "intent": "price_check",
  "delivery": "today"
}

Analysis:

The model correctly extracted the item, quantity, unit, colour and intent. However, it incorrectly interpreted the Hinglish phrase "parso tak" as "today" instead of "day_after_tomorrow".

This indicates difficulty understanding relative delivery expressions in Hinglish messages.

This example should be retained as an evaluation failure only if it matches an actual prediction in the saved test results.

11. Research & Experimentation Log

Model selection

Selected Qwen2.5-1.5B-Instruct as the base model because it is a relatively small instruction-tuned model suitable for structured text generation.

Fine-tuning approach

Used QLoRA with 4-bit NF4 quantization and LoRA adapters to adapt the model for textile-business message extraction.

Training observations

Training loss decreased across the three recorded epochs. However, the reported held-out exact-match score remained 90% for both base and fine-tuned models.

Issues observed

- Quantity, unit and colour extraction errors in some predictions.
- Incorrect interpretation of relative delivery expressions such as "parso tak".
- Candidate labels require manual verification.
- Template-family separation requires an explicit audit.

Improvements to consider

- Verify and improve training labels.
- Add more Hinglish variations.
- Include more examples of quantity and measurement expressions.
- Add examples covering today, tomorrow and day-after-tomorrow expressions.
- Verify template-family separation.
- Evaluate again using the same held-out test messages.

AI assistance and human decisions

AI assistance was used for coding support, debugging, documentation and explanation of model outputs. Dataset verification, final label corrections and evaluation-result validation must be completed and documented by the project author.

12. Limitations

- The held-out evaluation contains only 20 messages.
- Synthetic data may not represent every real-world WhatsApp message.
- Some Hinglish expressions remain difficult to interpret.
- The current notebook does not demonstrate template-family separation.
- The actual adapter files must be included and tested for successful loading.

13. Conclusion

Jargon Slayer SLM demonstrates how a small instruction-tuned language model can be adapted to extract structured information from noisy Hinglish textile-business messages.

The reported base and fine-tuned models both achieved 90% exact-match accuracy on the 20 held-out messages. Fine-tuning did not show a measurable improvement in this experiment.

Further improvements in data quality, language variation and delivery-expression understanding are required.

---

Project: Jargon Slayer SLM
Assignment: AI Researcher Intern — Option 1
Base Model: Qwen/Qwen2.5-1.5B-Instruct
