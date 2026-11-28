"""Optional scikit-learn imports for offline fitting. See docs/architecture.md#dependency-boundaries."""

from sklearn import __version__ as SKLEARN_VERSION
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
