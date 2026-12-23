# ------------------------------------------------------------------------------
# 1. CONFIGURATION (Adjust these as needed)
# ------------------------------------------------------------------------------
DATA_PATH = "/content/NLI_xy.csv"
TEXT_COL = "text"
TARGET_COL = "mothertongue"
OUTPUT_ROOT = "./nli_ml_results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_CV_FOLDS = 3

# Class selection controls
INCLUDE_FIRST_DOM_CLASS = False  # False = drop the #1 largest class (e.g. العربية)
TOP_N_CLASSES = 6                # Keep top 6 classes (after dropping #1 if False)
MIN_SAMPLES_PER_CLASS = 10       # Minimum samples required per class
EXCLUDE_CLASSES = []             # Extra manual exclusions if needed
MAX_SAMPLES_PER_CLASS = None     # Set e.g. 25 for fast debug, or None for full data

# Feature dimensions
WORD_SVD_DIM = 150
CHAR_SVD_DIM = 75

# Meta-estimators / unsuitable models to exclude
EXCLUDED_CLASSIFIERS = {
    "VotingClassifier", "StackingClassifier", "CalibratedClassifierCV",
    "ClassifierChain", "MultiOutputClassifier", "OneVsOneClassifier",
    "OneVsRestClassifier", "OutputCodeClassifier", "SelfTrainingClassifier",
    "TunedThresholdClassifierCV", "FixedThresholdClassifier",
    "DummyClassifier", "GaussianProcessClassifier",
    "CategoricalNB", "RadiusNeighborsClassifier",
}

NON_NEGATIVE_MODELS = {"MultinomialNB", "ComplementNB"}
