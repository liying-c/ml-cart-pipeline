"""Entirely invented records for exercising contracts and ownership."""

import pandas as pd


def passengers() -> pd.DataFrame:
    return pd.DataFrame({
        "Pclass": [1, 3, 2, 3, 1],
        "Sex": [" Female ", "male", "female", "male", "male"],
        "Age": [34.0, None, 19.0, None, 52.0],
        "SibSp": [0, 1, 0, 2, 0],
        "Parch": [1, 0, 0, 1, 0],
        "Fare": [61.0, 9.0, None, None, 77.0],
        "Embarked": ["s", "Q", "C", "S", "S"],
        "Survived": ["YES", "no", "yes", "no", "no"],
    })


def training_passengers() -> pd.DataFrame:
    """A deterministic artificial population large enough for two holdouts."""
    return pd.DataFrame([
        {
            "Pclass": i % 3 + 1,
            "Sex": "female" if i % 2 else "male",
            "Age": float(18 + i % 37),
            "SibSp": i % 3,
            "Parch": i % 2,
            "Fare": float(10 + i % 51),
            "Embarked": ("S", "C", "Q")[i % 3],
            "Survived": "yes" if i % 4 < 2 else "no",
        }
        for i in range(80)
    ])
