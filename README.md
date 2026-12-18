# 4464_Gerrymandering
4464 Final Gerrymandering Project

Boo

## Running

The final model is in `final_model/` (see its README); the deprecated model from Appendix A is in
`former_model/`. In short, from this folder:

```
pip install -r requirements.txt
python setup_data.py
python final_model/peel_v8_final.py
```

## Data not included

The 2024 election results used for the House map come from the Redistricting Data Hub, whose data may not be
republished, so they are not in this repo. To make the House map, download "New York 2024 General Election
Results Disaggregated to the 2020 Block" from
https://redistrictingdatahub.org/dataset/new-york-2024-general-election-results-disaggregated-to-the-2020-block/
and save the CSV as `data/ny/ny_2024_results_by_2020_blocks.csv`. The model itself does not need it.
