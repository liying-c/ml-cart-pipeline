"""Run with python -m examples.trace_data_flow, or step through in VS Code."""

from ml_cart.data import normalize_passengers, validate_passengers
from ml_cart.features import encode_features
from ml_cart.sampling import SamplePolicy, select_samples
from tests.samples import passengers


def main() -> None:
    # 1. Two names refer to the same object. No copy has happened here.
    raw = passengers()
    alias = raw
    print(f"alias is raw: {alias is raw}")

    # 2. Normalization creates a new result; all five source rows survive.
    normalized = normalize_passengers(raw)
    print(f"normalized is raw: {normalized is raw}")

    # 3. Inspection reports missing ages/fares without deleting these rows.
    quality = validate_passengers(normalized)
    quality.require_valid()
    print(f"source valid: {quality.is_valid}; missing: {quality.missing_values}")

    # 4. A separate experiment policy partitions the same normalized input.
    selection = select_samples(normalized, SamplePolicy())
    alternative = select_samples(normalized, SamplePolicy("require_fare_only", ("Fare",)))
    print(f"complete cases: {len(selection.accepted)} accepted / {len(selection.excluded)} excluded")
    print(f"fare-only policy: {len(alternative.accepted)} accepted")
    print(f"reasons for source position 3: {selection.exclusions[-1].reasons}")

    # 5. Feature representation is a separate result with a declared vocabulary.
    inputs = encode_features(selection.accepted)
    print(f"model columns: {inputs.features.columns.tolist()}")

    # 6. A frozen dataclass does not freeze its DataFrames. This deliberate
    # mutation demonstrates that owned outputs cannot contaminate another run.
    selection.accepted.loc[0, "Age"] = 99
    assert normalized.loc[0, "Age"] == 34
    assert alternative.accepted.loc[0, "Age"] == 34
    assert inputs.features.loc[0, "Age"] == 34
    print("changing one result left the source, other policy and encoded inputs unchanged")

    # 7. Removing a name does not destroy an object still referenced elsewhere.
    del raw
    print(f"alias still references {len(alias)} original rows")


if __name__ == "__main__":
    main()
