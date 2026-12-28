# Practice LLMs by Hands

פרויקט תרגול מעשי מאפס ("בלי גלגלי עזר") להבנה עמוקה של LLMs, מעברים קדימה ואחורה, גזירת גרדיאנטים, ארכיטקטורות מודרניות, אופטימיזציות חומרה, ביזור, וכלי עבודה בתעשייה (Hugging Face, SafeTensors, Profiler, RAG, Tool-Calling) — כהכנה מלאה לעבודה ולראיונות AI Engineering.

## איך עובדים עם הפרויקט?

1. **כל תרגיל נמצא ב-`exercises/<module>/<exercise>.py`** וכולל בראשו:
   - **מטרת התרגיל והוראות ביצוע** (`TODO`s ממוספרים).
   - **חומרי למידה ורענון מקדימים** (מאמרים ומושגי מפתח ללמוד לפני שמתחילים).
   - **חוזה מימדים (Shape Contract)** מדויק.
   - **הישג נדרש + שאלות "בדוק את עצמך לראיון"**.
2. **עבודה עצמאית נקייה:** בקובץ `.vscode/settings.json` השלמת הקוד האוטומטית מכובה כדי שלא תקבל רמזים בזמן הכתיבה.
3. **בדיקת נכונות:** לאחר שפתרת קובץ, הרץ את קובץ ה-`pytest` התואם לו בתיקיית `tests/`:

```powershell
pytest tests/m00_foundations/test_ex01_shapes_strides_einsum.py
```

או להרצת מודול שלם:

```powershell
pytest tests/m01_autograd_and_backprop/
```

> **הערה:** לפני שפתרת תרגיל, הטסטים שלו ייכשלו עם `NotImplementedError` — זה המצב התקין והמכוון. הטסטים יציגו בדיוק מה הטעות (צורה, ערך קדימה, או גרדיאנט ספציפי).

---

## עץ מבנה הפרויקט (8 מודולים, 30 תרגילים + 30 סוויטות טסטים)

```text
practice_llms_by_hands/
├── README.md
├── pyproject.toml
├── .gitignore
├── .vscode/
│   └── settings.json
├── exercises/
│   ├── m00_foundations/
│   │   ├── ex01_shapes_strides_einsum.py
│   │   └── ex02_memory_flops_roofline.py
│   ├── m01_autograd_and_backprop/
│   │   ├── ex01_micro_autograd.py
│   │   ├── ex02_matrix_calculus_layers.py
│   │   ├── ex03_activations_and_norms.py
│   │   └── ex04_softmax_and_losses.py
│   ├── m02_attention_and_transformer/
│   │   ├── ex01_sdpa_and_masking.py
│   │   ├── ex02_mha_mqa_gqa_mla.py
│   │   ├── ex03_positional_encodings_and_rope.py
│   │   └── ex04_mini_gpt_and_contrastive_embeddings.py
│   ├── m03_moe_and_modern_arch/
│   │   ├── ex01_moe_routing_and_balancing.py
│   │   ├── ex02_moe_sparse_dispatch_and_shared.py
│   │   └── ex03_linear_attention_and_ssm.py
│   ├── m04_training_and_post_training/
│   │   ├── ex01_bpe_tokenizer.py
│   │   ├── ex02_optimizers_and_training_tricks.py
│   │   └── ex03_post_training_sft_dpo_grpo.py
│   ├── m05_inference_and_optimizations/
│   │   ├── ex01_online_softmax_and_flash_attention.py
│   │   ├── ex02_kv_cache_and_paged_attention.py
│   │   ├── ex03_decoding_and_speculative.py
│   │   ├── ex04_quantization_and_peft.py
│   │   ├── ex05_gpu_architecture_and_coalescing.py
│   │   └── ex06_kernel_fusion_triton_and_cuda_graphs.py
│   ├── m06_distributed_and_systems/
│   │   ├── ex01_collectives_and_alpha_beta.py
│   │   ├── ex02_ddp_and_zero_fsdp.py
│   │   ├── ex03_tensor_sequence_context_parallel.py
│   │   └── ex04_pipeline_expert_and_3d_planner.py
│   └── m07_ai_ecosystem_and_tooling/
│       ├── ex01_huggingface_transformers_and_chat.py
│       ├── ex02_safetensors_profiling_and_compile.py
│       ├── ex03_rag_hybrid_retrieval_and_eval.py
│       └── ex04_structured_outputs_and_tool_calling.py
└── tests/
    ├── conftest.py
    ├── m00_foundations/                      (2 test files)
    ├── m01_autograd_and_backprop/            (4 test files)
    ├── m02_attention_and_transformer/        (4 test files)
    ├── m03_moe_and_modern_arch/              (3 test files)
    ├── m04_training_and_post_training/       (3 test files)
    ├── m05_inference_and_optimizations/      (6 test files)
    ├── m06_distributed_and_systems/          (4 test files)
    └── m07_ai_ecosystem_and_tooling/         (4 test files)
```

---

## הרצה על CPU מול אופציות GPU בענן

כל 30 התרגילים בפרויקט מתוכננים לרוץ **100% מקומית על CPU** (בלי תלות בהורדת משקולות מהרשת) בעזרת NumPy, PyTorch, `transformers`, `safetensors` ו-`pydantic`.

אם תרצה בהמשך להריץ ניסויי Throughput אמיתיים, Triton kernels או בדיקות זיכרון CUDA על GPU:
- **Google Colab / Kaggle** — GPU T4 חינמי להרצות קצרות ומדידות השוואתיות.
- **Modal / RunPod** — השכרת A100/H100 לפי שנייה/דקה לבדיקות חומרה ממוקדות.
