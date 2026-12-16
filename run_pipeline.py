import sys
from src.build_dataset import build_dataset
from src.plot_charts import generate_charts
from src.validate import validate_dataset

df = build_dataset()
errors = validate_dataset()

if errors:
    for err in errors:
        print(f"ERROR: {err}")
    sys.exit(1)

print(f"Dataset built successfully: {len(df)} rows, {len(df.columns)} columns")
print(df["architecture"].value_counts().to_string())

if "--charts" in sys.argv:
    created = generate_charts()
    print(f"Charts generated: {', '.join(created)}")
