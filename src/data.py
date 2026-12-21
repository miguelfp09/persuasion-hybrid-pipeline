from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TECHNIQUES = [
    "Appeal_to_Authority", "Appeal_to_Fear-Prejudice", "Appeal_to_Hypocrisy",
    "Appeal_to_Popularity", "Appeal_to_Time", "Appeal_to_Values",
    "Causal_Oversimplification", "Consequential_Oversimplification",
    "Conversation_Killer", "Doubt", "Exaggeration-Minimisation",
    "False_Dilemma-No_Choice", "Flag_Waving", "Guilt_by_Association",
    "Loaded_Language", "Name_Calling-Labeling", "Obfuscation-Vagueness-Confusion",
    "Questioning_the_Reputation", "Red_Herring", "Repetition", "Slogans",
    "Straw_Man", "Whataboutism",
]

CATEGORIES = {
    "Attack on Reputation": ["Appeal_to_Hypocrisy", "Doubt", "Guilt_by_Association",
                             "Name_Calling-Labeling", "Questioning_the_Reputation"],
    "Justification": ["Appeal_to_Authority", "Appeal_to_Fear-Prejudice", "Appeal_to_Popularity",
                      "Appeal_to_Values", "Flag_Waving"],
    "Simplification": ["Causal_Oversimplification", "Consequential_Oversimplification", "False_Dilemma-No_Choice"],
    "Distraction": ["Red_Herring", "Straw_Man", "Whataboutism"],
    "Call": ["Appeal_to_Time", "Conversation_Killer", "Slogans"],
    "Manipulative Wording": ["Exaggeration-Minimisation", "Loaded_Language",
                             "Obfuscation-Vagueness-Confusion", "Repetition"],
}
assert sorted(t for ts in CATEGORIES.values() for t in ts) == sorted(TECHNIQUES)

LANGUAGES = ["en", "fr", "de", "it", "pl", "ru", "ka", "el", "es"]

DATA_FILES = {
    "semeval_train": ROOT / "data/semeval/train.csv",
    "semeval_dev": ROOT / "data/semeval/dev.csv",
    "semeval_test": ROOT / "data/semeval/test.csv",
    "debate": ROOT / "data/chile_debate/debate.csv",
    "x": ROOT / "data/chile_x/x.csv",
}


def load_dataset(name):
    df = pd.read_csv(DATA_FILES[name], dtype={"id": str}, keep_default_na=False)
    df["key"] = df["id"] + ("_" + df["line"].astype(str) if "line" in df else "")
    assert df["key"].is_unique
    df[TECHNIQUES] = df[TECHNIQUES].astype(int)
    return df


def technique_name(t):
    return t.replace("_", " ").replace("-", " / ")


def justification_input(row):
    return "\n".join(f"{technique_name(t)}: {' '.join(row[f'just_{t}'].split())}" for t in TECHNIQUES)


def load_justifications(llm, dataset, keys):
    """The 23 justifications of each text, joined in a fixed technique order, in the order of keys."""
    # keep_default_na=False keeps justifications such as "None" or "N/A" as text
    df = pd.read_csv(ROOT / "results/llm" / f"{llm}_23j_{dataset}.csv",
                     dtype={"id": str, "key": str}, keep_default_na=False)
    df = df.set_index("key").loc[list(keys)]
    assert (df["status"] == "ok").all()
    return df.apply(justification_input, axis=1).tolist()


def with_justifications(name, llm):
    df = load_dataset(name)
    df["justifications"] = load_justifications(llm, name, df["key"])
    return df
