from src.utils.sampling_strategies import (
    UniformSelectionTransform,
    ProbabilisticSelectionTransform,
    SpatialNormalization3,
)
from concurrent.futures import ThreadPoolExecutor, wait, as_completed
from sklearn.model_selection import StratifiedGroupKFold
from typing import List, Tuple
from pathlib import Path
import csv
import numpy as np
import argparse


def load_ligand_mapping(file_path: Path = Path("data/ligand_mapping.csv")) -> dict[str, str]:
    """Load ligand mappings from a two-column CSV into a dictionary."""
    if not file_path.exists():
        raise ValueError(f"Ligand mapping file not found: {file_path}")
    with file_path.open(newline="") as csv_file:
        rows = csv.reader(csv_file)
        next(rows, None)  # Skip the header row.
        return {row[0]: row[1] for row in rows if len(row) >= 2}


def extract_pdb_id(file_path: Path) -> str:
    """Extract PDB ID (molecule) from filename - first part of file name."""
    return file_path.stem.split("_")[0].upper()


def load_folders(folder_paths: list[Path]) -> Tuple[List[Path], List[str], List[str]]:
    """
    Load all NPZ files from the given folders which are ligand classes, and extracts molecule IDs from filenames.
    Returns three parallel lists: file paths, ligand class labels, and protein IDs (PDB IDs) for stratified group splitting.
    """

    for folder_path in folder_paths:
        if not folder_path.exists():
            raise ValueError(f"Folder not found: {folder_path}")
        
    ligand_mapping = load_ligand_mapping()

    file_paths:  List[Path] = []
    labels: List[str]  = []
    protein_ids: List[str]  = []

    for folder_path in folder_paths:
        for ligand_dir in sorted(folder_path.iterdir()):
            if not ligand_dir.is_dir():
                continue
            ligand_name = ligand_dir.name
            for f in sorted(ligand_dir.glob("*.npz")):
                file_paths.append(f)
                label = ligand_mapping.get(ligand_name, ligand_name)
                labels.append(label)
                protein_ids.append(extract_pdb_id(f))

    return file_paths, labels, protein_ids


def stratified_group_split(
    files: List[Path],
    labels: List[str],
    groups: List[str],
    n_splits: int,
    random_state: int,
) -> Tuple[List[Path], List[str], List[Path], List[str], List[Path], List[str]]:
       
    files_arr  = np.array(files,  dtype=object)
    ligand_names = np.array(labels, dtype=object)
    pdb_ids = np.array(groups, dtype=object)

    # Splits based on groups (PDB IDs) and stratified by ligand names
    iterator = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(iterator.split(files_arr, ligand_names, pdb_ids))

    # Look for the best split that has the most classes in the intersection of train/val/test sets to maximize class representation across splits
    best_indices = None
    most_classes = 0
    for test_fold_idx in range(n_splits):
        for val_fold_idx in range(test_fold_idx + 1, n_splits):
            # Split into n_splits folds, takes fold 0 as test, fold 1 as val, and the rest as train
            test_idx  = folds[test_fold_idx][1]
            val_idx   = folds[val_fold_idx][1]

            # Train: remaining files not in test or val
            exclude   = set(test_idx) | set(val_idx)
            train_idx = [i for i in range(len(files_arr)) if i not in exclude]

            train_files  = files_arr[train_idx]
            train_labels = ligand_names[train_idx]
            val_files    = files_arr[val_idx]
            val_labels   = ligand_names[val_idx]
            test_files   = files_arr[test_idx]
            test_labels  = ligand_names[test_idx]
            
            # check the size of class intersection
            train_classes = set(train_labels)
            val_classes   = set(val_labels)
            test_classes  = set(test_labels)
            
            intersection = train_classes & val_classes & test_classes
            
            if len(intersection) > most_classes:
                most_classes = len(intersection)
                best_indices = (test_fold_idx, val_fold_idx)
    
    print(f"Best split found with {most_classes} classes in intersection (Test fold: {best_indices[0]}, Val fold: {best_indices[1]})")
    
    test_idx  = folds[best_indices[0]][1]
    val_idx   = folds[best_indices[1]][1]
    exclude   = set(test_idx) | set(val_idx)
    train_idx = [i for i in range(len(files_arr)) if i not in exclude]
    
    train_files  = files_arr[train_idx]
    train_labels = ligand_names[train_idx]
    val_files    = files_arr[val_idx]
    val_labels   = ligand_names[val_idx]
    test_files   = files_arr[test_idx]
    test_labels  = ligand_names[test_idx]
    
    # Check if intersection is lower than the union
    train_classes = set(train_labels)
    val_classes   = set(val_labels)
    test_classes  = set(test_labels)
    intersection = train_classes & val_classes & test_classes
    union = train_classes | val_classes | test_classes
    if len(intersection) < len(union):
        retained_ligands = {
            file_path.parent.name
            for file_path, label in zip(files, labels)
            if file_path.parent.name != "rare" and label in intersection
        }
        ligand_groups_path = Path("data/ligand_groups.txt")
        if not ligand_groups_path.exists():
            raise ValueError(f"ligand_groups.txt not found at {ligand_groups_path}")
        else:
            counter = 0
            with ligand_groups_path.open("r") as f:
                lines = f.readlines()
            with ligand_groups_path.open("w") as f:
                for line in lines:
                    ligand_name = line.strip()
                    if ligand_name in retained_ligands:
                        f.write(line)
                        counter += 1
            print(
                f"Removed {len(union) - len(intersection)} classes from ligand_groups.txt, "
                f"kept {counter} ligand codes for {len(intersection)} split classes."
            )
        # Run filter_cryoem_classes.sh to remove files from classes that are not in the intersection
        print("Running filter_cryoem_classes.sh to remove files from classes that are not in the intersection...")
        filter_script = Path("src/scripts/filter_cryoem_classes.sh")
        if not filter_script.exists():
            raise ValueError(f"filter_cryoem_classes.sh not found at {filter_script}")
        else:
            import subprocess
            subprocess.run(["bash", str(filter_script), args.raw_data_dir], check=True)
            print("Finished running filter_cryoem_classes.sh. Please re-run this script to load the updated files and splits.")
        
    removed_classes = union - intersection
    # iterate through the ligand_names and if the ligand name is in removed_classes, change it to rare
    # Why don't we just create splits again? it creates different splits resulting in less and less classes in each run
    for i in range(len(train_labels)):
        if train_labels[i] in removed_classes:
            train_labels[i] = "rare"
            file_path = train_files[i]
            # Change the file path to point to the rare directory
            train_files[i] = file_path.parent.parent / "rare" / file_path.name
    for i in range(len(val_labels)):
        if val_labels[i] in removed_classes:
            val_labels[i] = "rare"
            file_path = val_files[i]
            # Change the file path to point to the rare directory
            val_files[i] = file_path.parent.parent / "rare" / file_path.name
    for i in range(len(test_labels)):
        if test_labels[i] in removed_classes:
            test_labels[i] = "rare"
            file_path = test_files[i]
            # Change the file path to point to the rare directory
            test_files[i] = file_path.parent.parent / "rare" / file_path.name
    
    return (
        list(train_files), list(train_labels),
        list(val_files),   list(val_labels),
        list(test_files),  list(test_labels),
    )


def preprocess(
    file_paths: List[Path],
    file_labels: List[str],
    output_path: Path,
    transform_stack: str = "probabilistic",
    max_points: int = 2000,
    full: bool = False,
) -> None:
    if full:
        transforms = []
    elif transform_stack == "uniform":
        transforms = [UniformSelectionTransform(max_blob_size=max_points, method="max")]
    elif transform_stack == "probabilistic":
        transforms = [ProbabilisticSelectionTransform(max_blob_size=max_points)]
    elif transform_stack == "normalization":
        transforms = [
            SpatialNormalization3(),
            ProbabilisticSelectionTransform(max_blob_size=max_points),
        ]
    else:
        raise ValueError(f"Unknown transform stack: {transform_stack}")

    for file_path, ligand_name in zip(file_paths, file_labels):
        data = np.load(file_path)
        keys = list(data.keys())
        if len(keys) != 1:
            raise ValueError(
                f"Expected one key in NPZ file, found {len(keys)} keys in {file_path}"
            )

        blob = data[keys[0]]
        for transform in transforms:
            blob = transform.preprocess(blob)
        idx    = np.argwhere(blob > 0)
        values = blob[blob > 0]
        processed_data = {"indices": idx, "values": values, "shape": blob.shape}

        (output_path / ligand_name).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path / ligand_name / file_path.name, **processed_data)

    print(f"Processed {len(file_paths)} files and saved to {output_path}")


def chunk(items, labels, size):
    for i in range(0, len(items), size):
        yield items[i : i + size], labels[i : i + size]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess data and save it to a file."
    )
    parser.add_argument(
        "--raw-data-dir",
        type=str,
        required=True,
        help="Path to the raw data directory."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=10000,
        help="Number of files to process in each chunk.",
    )
    parser.add_argument(
        "--transform-stack",
        type=str,
        default="probabilistic",
        help="Transform stack to apply during preprocessing.",
    )
    parser.add_argument(
        "--max-points", 
        type=int, 
        default=2000,
        help="Maximum number of points kept per blob.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Keep all non-zero points without subsampling.",
    )
    parser.add_argument(
        "--output-folder",
        type=str,
        required=True,
        help="Path to the output folder where preprocessed data will be saved.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of splits for StratifiedGroupKFold.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    if args.full:
        output_folder = Path(args.output_folder + "_full")
    else:
        output_folder = Path(args.output_folder + f"_transform_{args.transform_stack}_{args.max_points}pts")
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Run get_frequent_groups.sh and filter_cryoem_classes.sh
    print("Running get_frequent_groups.sh to identify frequent ligand classes...")
    get_groups_script = Path("src/scripts/get_frequent_groups.sh")
    if not get_groups_script.exists():
        raise ValueError(f"get_frequent_groups.sh not found at {get_groups_script}")
    else:
        import subprocess
        subprocess.run(["bash", str(get_groups_script)], check=True)
        print("Finished running get_frequent_groups.sh.")
    print("Running filter_cryoem_classes.sh to filter classes based on frequency...")
    filter_script = Path("src/scripts/filter_cryoem_classes.sh")
    if not filter_script.exists():
        raise ValueError(f"filter_cryoem_classes.sh not found at {filter_script}")
    else:
        import subprocess
        subprocess.run(["bash", str(filter_script), args.raw_data_dir], check=True)
        print("Finished running filter_cryoem_classes.sh.")
        
    filtered_data_dir = Path(f"data/filtered_{args.raw_data_dir}")
    if not filtered_data_dir.exists():
        raise ValueError(f"Filtered data directory not found: {filtered_data_dir}. Please run filter_cryoem_classes.sh to create it.")

    # Load all files into flat lists
    all_files, all_labels, all_proteins = load_folders([filtered_data_dir])
    print(f"Total files   : {len(all_files)}")
    print(f"Total classes : {len(set(all_labels))}")
    print(f"Unique PDB IDs: {len(set(all_proteins))}")

    # Splits into train/val/test with stratification by ligand class and grouping by PDB ID
    train_files, train_labels, val_files, val_labels, test_files, test_labels = \
        stratified_group_split(
            all_files, all_labels, all_proteins,
            n_splits=args.n_splits,
            random_state=args.random_state,
        )

    print(f"\nSplit sizes:")
    print(f"  Train : {len(train_files)} files  ({len(set(train_labels))} classes)")
    print(f"  Val   : {len(val_files)} files  ({len(set(val_labels))} classes)")
    print(f"  Test  : {len(test_files)} files  ({len(set(test_labels))} classes)")

    futures = []
    with ThreadPoolExecutor() as pool:
        for sublist, sublabels in chunk(train_files, train_labels, args.chunk_size):
            futures.append(pool.submit(
                preprocess, sublist, sublabels,
                output_folder / "train",
                transform_stack=args.transform_stack,
                max_points=args.max_points,
                full=args.full,
            ))
        for sublist, sublabels in chunk(val_files, val_labels, args.chunk_size):
            futures.append(pool.submit(
                preprocess, sublist, sublabels,
                output_folder / "val",
                transform_stack=args.transform_stack,
                max_points=args.max_points,
                full=args.full,
            ))
        for sublist, sublabels in chunk(test_files, test_labels, args.chunk_size):
            futures.append(pool.submit(
                preprocess, sublist, sublabels,
                output_folder / "test",
                transform_stack=args.transform_stack,
                max_points=args.max_points,
                full=args.full,
            ))            
    for f in as_completed(futures):
        f.result()
    
    # Remove filtered_data_dir and ligand_groups.txt
    if filtered_data_dir.exists():
        import shutil
        shutil.rmtree(filtered_data_dir)
    ligand_groups_path = Path("data/ligand_groups.txt")
    if ligand_groups_path.exists():
        ligand_groups_path.unlink()