"""Optional offline calibration dependencies, imported only when fitting."""

from sklearn import __version__ as SKLEARN_VERSION
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
