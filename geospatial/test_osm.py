
import geopandas as gpd

# Load the downloaded Bengaluru road dataset
roads = gpd.read_file(
    "datasets/raw/bengaluru_roads.geojson"
)

print("DATA QUALITY ANALYSIS")
print("=====================")

# 1. Dataset dimensions
print("\nDataset Shape:", roads.shape)

# 2. Missing values
print("\nMISSING VALUES:")
print(roads.isnull().sum())

# 3. Missing value percentage
print("\nMISSING VALUE PERCENTAGE:")
print((roads.isnull().mean() * 100).round(2))

# 4. Road type distribution
print("\nROAD TYPE DISTRIBUTION:")
print(roads["highway"].value_counts())

# 5. Duplicate records
print(
    "\nDuplicate Road Segments:",
    roads.duplicated(subset=["u", "v", "key"]).sum()
)

# 6. Basic road length statistics
print("\nROAD LENGTH STATISTICS:")
print(roads["length"].describe())
