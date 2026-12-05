| Model | Level | Samples | Dev F1 | Test P | Test R | Test F1 | Macro F1 | In-Vocab F1 | OOV F1 | Params | Train Time | Latency (ms/sent) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bilstm_crf | word | 3000 | 93.20% | 93.05% | 92.20% | 92.63% | 89.32% | 94.13% | 80.83% | - | - | 3.106 |
| phobert | word | 3000 | 96.30% | 95.87% | 95.99% | 95.93% | 94.56% | 96.39% | 92.54% | 134.42M | 21m 25s | 8.199 |
| test_run | word | 3000 | 76.05% | 74.48% | 77.13% | 75.78% | 51.19% | 77.71% | 58.09% | - | - | 1.511 |
| llm_predictions_gemini35_flash_200_fewshot | word | 20 | - | 96.35% | 96.35% | 96.35% | 91.89% | 96.97% | 93.02% | - | - | - |
| llm_predictions_gemini35_flash_lite_200 | word | 200 | - | 85.16% | 88.13% | 86.62% | 84.25% | 86.42% | 87.70% | - | - | 1357.047 |
| llm_predictions_gemini35_flash_lite_200_fewshot_batch10 | word | 200 | - | 86.83% | 85.67% | 86.24% | 82.53% | 86.20% | 86.45% | - | - | 1335.568 |
| llm_predictions_gemini35_flash_lite_200_zeroshot | word | 200 | - | 86.16% | 84.14% | 85.14% | 83.56% | 85.18% | 84.91% | - | - | 1634.824 |
| llm_predictions_gemini35_flash_lite_200_zeroshot_batch10 | word | 200 | - | 88.20% | 85.67% | 86.92% | 82.86% | 86.72% | 87.90% | - | - | 1670.104 |
| llm_predictions_gemini35_flash_lite_fewshot_full | word | 3000 | - | 89.04% | 90.07% | 89.55% | 86.05% | 89.81% | 87.56% | - | - | 415.650 |
| llm_predictions_gemini35_flash_lite_zeroshot_full | word | 3000 | - | 88.92% | 88.90% | 88.91% | 86.05% | 89.17% | 86.90% | - | - | 803.505 |

## Per-Entity F1 Comparison

| Model | Level | Samples | PATIENT_ID | NAME | AGE | GENDER | JOB | LOCATION | ORGANIZATION | SYMPTOM_AND_DISEASE | TRANSPORTATION | DATE | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bilstm_crf | word | 3000 | 97.42% | 87.22% | 96.37% | 95.27% | 65.06% | 92.49% | 84.97% | 84.18% | 92.23% | 98.04% | 89.32% |
| phobert | word | 3000 | 98.58% | 95.94% | 98.55% | 97.62% | 79.66% | 95.79% | 91.07% | 90.70% | 98.71% | 98.94% | 94.56% |
| test_run | word | 3000 | 78.90% | 0.00% | 67.38% | 78.04% | 0.00% | 79.71% | 44.77% | 70.01% | 0.00% | 93.11% | 51.19% |
| llm_predictions_gemini35_flash_200_fewshot | word | 20 | 100.00% | 100.00% | 97.14% | 100.00% | 50.00% | 96.77% | 100.00% | 75.00% | 100.00% | 100.00% | 91.89% |
| llm_predictions_gemini35_flash_lite_200 | word | 200 | 96.88% | 88.89% | 85.96% | 87.76% | 57.14% | 87.62% | 70.15% | 78.87% | 100.00% | 89.25% | 84.25% |
| llm_predictions_gemini35_flash_lite_200_fewshot_batch10 | word | 200 | 95.69% | 84.51% | 79.03% | 92.47% | 48.00% | 87.62% | 70.59% | 77.45% | 100.00% | 89.90% | 82.53% |
| llm_predictions_gemini35_flash_lite_200_zeroshot | word | 200 | 96.03% | 89.19% | 89.09% | 87.50% | 53.33% | 82.44% | 67.67% | 76.70% | 100.00% | 93.69% | 83.56% |
| llm_predictions_gemini35_flash_lite_200_zeroshot_batch10 | word | 200 | 94.90% | 84.51% | 85.96% | 69.88% | 57.14% | 87.61% | 74.38% | 77.83% | 100.00% | 96.35% | 82.86% |
| llm_predictions_gemini35_flash_lite_fewshot_full | word | 3000 | 97.80% | 87.34% | 83.74% | 89.12% | 58.93% | 89.18% | 77.31% | 86.66% | 96.86% | 93.54% | 86.05% |
| llm_predictions_gemini35_flash_lite_zeroshot_full | word | 3000 | 97.88% | 86.57% | 88.79% | 88.00% | 59.94% | 86.98% | 74.69% | 87.51% | 96.32% | 93.84% | 86.05% |
