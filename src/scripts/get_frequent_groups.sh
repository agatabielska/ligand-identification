#!/usr/bin/bash

# Get Common Ligands Script
# Identifies mapped ligand classes with enough files in cryoem_blobs
# Outputs the raw ligand codes for those classes to ligand_groups.txt


# Get script directory
SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/"

# Configuration
CRYOEM_DIR="${SCRIPT_DIR}../../data/cryoem_blobs"
OUTPUT_FILE="${SCRIPT_DIR}../../data/ligand_groups.txt"
MAPPING_FILE="${SCRIPT_DIR}../../data/ligand_mapping.csv"
THRESHOLD=50

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "=========================================="
echo "Get Common Ligands Script"
echo "=========================================="
echo "Threshold: >= $THRESHOLD files per mapped class"
echo "Script directory: $SCRIPT_DIR"

# Change to script directory
cd "$SCRIPT_DIR"

# Validate inputs
if [[ ! -d "$CRYOEM_DIR" ]]; then
    echo -e "${RED}❌ Error: CryoEM directory not found: $CRYOEM_DIR${NC}"
    exit 1
fi
if [[ ! -f "$MAPPING_FILE" ]]; then
    echo -e "${RED}❌ Error: Ligand mapping file not found: $MAPPING_FILE${NC}"
    exit 1
fi


# Group .npz files into folders by ligand name
echo -e "\n${BLUE}[1/3] Grouping .npz files by ligand name...${NC}"

read GROUPED_COUNT SKIPPED_COUNT < <(python3 - "$CRYOEM_DIR" << 'EOF'
import os, sys
from pathlib import Path

cryoem_dir = Path(sys.argv[1])
grouped = 0
skipped = 0

# Scan root-level .npz files and group by ligand
moves = {}
for f in cryoem_dir.iterdir():
    if f.is_file() and f.suffix == '.npz':
        parts = f.stem.split('_')
        if len(parts) < 2:
            skipped += 1
            continue
        ligand = parts[-1]          # last segment → e.g. ADP
        moves.setdefault(ligand, []).append(f)

# Create each ligand dir once, then bulk-rename its files
for ligand, files in moves.items():
    target = cryoem_dir / ligand
    target.mkdir(exist_ok=True)
    for f in files:
        f.rename(target / f.name)
        grouped += 1

# Remove empty directories
for d in cryoem_dir.iterdir():
    if d.is_dir() and not any(d.iterdir()):
        d.rmdir()

print(grouped, skipped)
EOF
)

echo "  ✅ Moved $GROUPED_COUNT files into ligand subdirectories"
[[ $SKIPPED_COUNT -gt 0 ]] && echo "  ⚠️  Skipped $SKIPPED_COUNT files with unparseable names"


echo -e "\n${BLUE}[2/3] Counting files in CryoEM ligand folders...${NC}"

# Create temporary file for counting
TEMP_COUNT_FILE=$(mktemp)
TEMP_CLASS_FILE=$(mktemp)
TEMP_SUMMARY_FILE=$(mktemp)
trap 'rm -f "$TEMP_COUNT_FILE" "$TEMP_CLASS_FILE" "$TEMP_SUMMARY_FILE"' EXIT

# Count files in CryoEM directory
if [[ -d "$CRYOEM_DIR" ]]; then
    CRYOEM_FOLDER_COUNT=0

    # Find all subdirectories (ligand folders)
    while IFS= read -r -d '' ligand_folder; do
        ligand_name=$(basename "$ligand_folder")

        # Count .npz files in this folder
        file_count=$(find "$ligand_folder" -maxdepth 1 -type f -name "*.npz" | wc -l)

        if [[ $file_count -gt 0 ]]; then
            # Check if ligand already exists in temp file
            if grep -q "^${ligand_name} " "$TEMP_COUNT_FILE"; then
                # Add to existing count
                existing_count=$(grep "^${ligand_name} " "$TEMP_COUNT_FILE" | awk '{print $2}')
                new_count=$((existing_count + file_count))
                sed -i "s/^${ligand_name} ${existing_count}$/${ligand_name} ${new_count}/" "$TEMP_COUNT_FILE"
            else
                # New ligand, add to file
                echo "$ligand_name $file_count" >> "$TEMP_COUNT_FILE"
            fi
            ((CRYOEM_FOLDER_COUNT++))
        fi
    done < <(find "$CRYOEM_DIR" -mindepth 1 -maxdepth 1 -type d -print0)

    echo "Processed $CRYOEM_FOLDER_COUNT ligand folders from CryoEM"
else
    echo "Skipping CryoEM (directory not found)"
fi


echo -e "\n${BLUE}[3/3] Filtering common mapped classes (>= $THRESHOLD files)...${NC}"

if ! python3 - "$TEMP_COUNT_FILE" "$MAPPING_FILE" "$OUTPUT_FILE" "$TEMP_CLASS_FILE" "$THRESHOLD" > "$TEMP_SUMMARY_FILE" << 'EOF'
import csv
import sys
from collections import defaultdict
from pathlib import Path

counts_file = Path(sys.argv[1])
mapping_file = Path(sys.argv[2])
output_file = Path(sys.argv[3])
class_file = Path(sys.argv[4])
threshold = int(sys.argv[5])

with mapping_file.open(newline="") as file:
    mapping = {
        row["ligand"]: row["cluster_name"]
        for row in csv.DictReader(file)
        if row.get("ligand") and row.get("cluster_name")
    }

class_counts = defaultdict(int)
class_ligands = defaultdict(list)
with counts_file.open() as file:
    for line in file:
        ligand, count = line.split()
        cluster = mapping.get(ligand, ligand)
        class_counts[cluster] += int(count)
        class_ligands[cluster].append(ligand)

sorted_classes = sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
common_classes = [
    (cluster, count)
    for cluster, count in sorted_classes
    if count >= threshold
]

with output_file.open("w") as file:
    for cluster, _ in common_classes:
        for ligand in sorted(class_ligands[cluster]):
            file.write(f"{ligand}\n")

with class_file.open("w") as file:
    for cluster, count in common_classes:
        ligands = ",".join(sorted(class_ligands[cluster]))
        file.write(f"{cluster}\t{count}\t{ligands}\n")

with Path("/tmp/common_ligands_report.txt").open("w") as file:
    file.write(f"Mapped classes with >= {threshold} files:\n")
    file.write("====================================\n")
    for cluster, count in common_classes:
        file.write(f"  {cluster}: {count} files\n")

print(len(common_classes), len(class_counts))
EOF
then
    echo -e "${RED}❌ Failed to count mapped ligand classes${NC}"
    exit 1
fi
read COMMON_COUNT TOTAL_LIGANDS < "$TEMP_SUMMARY_FILE"

echo -e "\n=========================================="
echo -e "${GREEN}✓ Analysis complete!${NC}"
echo ""
echo "Statistics:"
echo "  Total mapped classes: $TOTAL_LIGANDS"
echo "  Common mapped classes (>= $THRESHOLD files): $COMMON_COUNT"
echo "  Rare mapped classes (< $THRESHOLD files): $((TOTAL_LIGANDS - COMMON_COUNT))"
echo ""
echo "Output files:"
echo "  Common ligands list: $(realpath "$OUTPUT_FILE")"
echo "  Detailed report: /tmp/common_ligands_report.txt"
echo ""

if [[ $COMMON_COUNT -gt 0 ]]; then
    echo -e "${BLUE}Common mapped classes (sorted by count):${NC}"
    while IFS=$'\t' read -r cluster count ligands; do
        echo "  $cluster ($count files; ligand codes: $ligands)"
    done < "$TEMP_CLASS_FILE"
else
    echo -e "${YELLOW}No mapped classes have >= $THRESHOLD files!${NC}"
fi

echo "=========================================="