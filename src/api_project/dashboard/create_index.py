import json

from api_project.data_preprocessing.dataset import PROJECT_ROOT, load_metadata


def create_index():
    metadata = load_metadata()

    # Fold 5 is the test set
    test_samples = metadata[metadata["fold"] == 5]

    # Group by class
    audio_index = {
        category: {
            f"{category.replace('_', ' ').title()} {i}": filename
            for i, filename in enumerate(sorted(group["filename"]), start=1)
        }
        for category, group in test_samples.groupby("category")
    }

    output_path = PROJECT_ROOT / "data" / "audio_index.json"

    output_path.write_text(
        json.dumps(audio_index, indent=2),
        encoding="utf-8",
    )

    print(f"Audio index created at: {output_path}")

if __name__ == "__main__":
    create_index()