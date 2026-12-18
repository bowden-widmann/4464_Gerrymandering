# former_model: the deprecated algorithm (Report, Appendix A)

The concurrent Polsby–Popper growth model we tried before the final peel model. Its failure shaped the final model.
Set up the inputs first (see the root README: `pip install -r requirements.txt`, then `python setup_data.py`).

```
python former_model/run_former_model.py [--seed 2026] [--tolerance 15000] [--repair-seconds 600]
```

1. Pick 26 random populated starting blocks.
2. Grow all districts at once. Each turn, the least-populated district takes the neighboring block that maximizes
   its own Polsby–Popper score. A district stops at the target population (ideal + T) or when it cannot grow.
3. If blocks are left unassigned, the districts that can still grow take them until every block is assigned,
   ending up oversized.
4. Population is pushed out of oversized districts into neighboring districts, along chains of adjacent districts,
   until every district is within T of the ideal (`flow_repair.py`).

This usually fails: districts box each other in, millions of people (often on Long Island) are left for a few
neighbors, and the repair cannot close the gap. With the defaults, growth stalls with about 5.18 million people
unassigned and the repair ends with "failed: population repair".

Output goes to `former_model/outputs/appendix_a_seed<seed>_T<tolerance>/` (not in git): `seeds.csv`,
`stalled_plan.csv` (unassigned blocks have district 0), `finished_plan.csv`, `result.json`, and `map/` if it
ever produces a valid map.

| Module | Role |
|---|---|
| `run_former_model.py` | Runs steps 1–4 and saves the results. |
| `compactness_generator.py` | Concurrent PP growth (`_grow_compactness`) and block boundary measurements. |
| `flow_repair.py` | Step 4, the population repair. |
| `concurrent_generator.py`, `seed_selection.py` | Imported by the growth code. |
| `district_generator.py` | Graph loading, water-block removal, plan validation. |
| `plan_statistics.py` | Per-district geometry, PP and census statistics. |
| `pipeline_io.py` | Data loading and map saving. |
