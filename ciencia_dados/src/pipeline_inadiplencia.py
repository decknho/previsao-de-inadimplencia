# Importações
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


# Carregando o dataset
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "credit_risk_dataset_processed.csv"

dataset = pd.read_csv(DATA_PATH)


# Definindo o alvo e as colunas categóricas, numéricas e ordinais
target = 'loan_status'

colunas_categoricas = ['person_home_ownership', 'loan_intent', 'loan_grade']

colunas_numericas = dataset.select_dtypes(include=['int64', 'float64']).columns.tolist()
colunas_numericas.remove(target)

colunas_ordinal = ['loan_grade']

# Definindo a ordem dos valores ordinais para a coluna 'loan_grade'
loan_grade = ['A', 'B', 'C', 'D', 'E', 'F', 'G']


# Definindo o pré-processador para as colunas do dataset
preprocessor = ColumnTransformer(
    transformers=[
        # Transformação das variáveis nominais
        ("nominal", OneHotEncoder(handle_unknown='ignore'), colunas_categoricas),

        # Transformação das variáveis ordinais
        ("ordinal", OrdinalEncoder(categories=[loan_grade]), colunas_ordinal),

        # Transformação das variáveis numéricas
        ("numerical", StandardScaler(), colunas_numericas)
    ]
)


# Definindo o pipeline de pré-processamento para inadimplência
pipeline_inadiplencia = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42))
])

# Treinando o pipeline de pré-processamento com o dataset completo
X = dataset.drop(target, axis=1)
y = dataset[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline_inadiplencia.fit(X_train, y_train)


# Exportando o pipeline de pré-processamento
import joblib

# joblib.dump(pipeline_inadiplencia, '../modelos/pipeline_inadimplencia.pkl')