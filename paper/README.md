# Generated tables

The analysis scripts write derived tables to this directory. Run the following commands from the repository root in a working copy.

```bash
python3 scripts/build_dynamic_1m_table.py
python3 scripts/analyze_hotpot_semantic.py
```

The input logs are under `results/semantic_1m_dynamic_v3/` and `results/hotpot_semantic_v1/`. For the spatial replay, see [the separate reproduction instructions](../paired-replay/README.md). Its outputs go to `paired-replay/assets/`.
