import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import organize_data as od
abm = pd.read_csv(od.BASE / "model_ready" / "model_input_abm_city_brand_panel.csv", encoding="utf-8-sig")
sc = od.build_generation_scenarios(abm)
print("rows:", len(sc))
agg = sc.groupby(["scenario_id","brand"])[["simulated_revenue_growth_pct","simulated_expected_op_margin_pct","simulated_store_success_probability"]].mean().reset_index()
for brand in ["KFC","Pizza Hut"]:
    print(f"\n{brand}:")
    print(agg[agg.brand==brand].sort_values("simulated_revenue_growth_pct",ascending=False).to_string(index=False))
