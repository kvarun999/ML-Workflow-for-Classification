import logging
import numpy as np
from typing import Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

# Configure logging to show time and level
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_and_preprocess_data(dataset_name: str, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    dataset_map = {
        "breast_cancer": load_breast_cancer,
        "iris": load_iris,
        "wine": load_wine
    }

    try:
        #1. Load the dataset based on dataset_name string.
        if dataset_name not in dataset_map:
            logger.error(f"invalid dataset name: {dataset_name}" )
            raise ValueError("invalid dataset name is given")
        
        loader = dataset_map[dataset_name]
        dataset = loader()
        X = dataset.data
        y = dataset.target

        logger.info(f"X shape: {X.shape}, Y shape: {y.shape}")

        #2. Split into Train/Test.
        X_train_un, X_test_un, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
        #3. Fit a StandardScaler on Train.
        scaler = StandardScaler()
        
        #4. Transform both Train and Test.
        X_train = scaler.fit_transform(X_train_un)
        X_test = scaler.transform(X_test_un)

        #5. Return X_train, X_test, y_train, y_test, and the fitted scaler.

        return (
            X_train, X_test, y_train, y_test, scaler
        )
    
    except Exception :
        logger.error("error occured during loading and preprocessing data :", exc_info=True)
        raise