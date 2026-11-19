"""Foundation-model experiments: MedGemma vs Gemma 3 on text-serialized ED stays (proposal section 3.3).

    serialize.py   one plain-text clinical summary per stay, using only data available by t_pred
    models.py      model registry, local loading, Yes/No scoring with a shared-prefix KV cache, embeddings
    run.py         CLI: sample -> infer (resumable shards) -> evaluate -> compare

All inference is LOCAL. No MIMIC text is ever sent to an API (PhysioNet DUA). The only network traffic is
the one-time weight download from the Hugging Face hub.
"""
