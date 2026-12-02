from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.utils import get_default_model_for_input_data, RELEASE_MODELS
from train_data.trainer import criar_features


def predict_approval(series: pd.Series, model_name= None,
                     return_features= False, threshold = None, percentil = None):
    """
    Função para prever a aprovação de registros em um DataFrame usando um modelo treinado.

    Args:
        series (pd.Series): Serie contendo os dados a serem previstos.
        model_name (str): Nome do modelo treinado a ser usado para previsão.

    Returns:
        pd.DataFrame: DataFrame com uma nova coluna 'aprovado' indicando a previsão de aprovação.
    """
    df = pd.DataFrame(series).T
    # Carregar o modelo treinado
    if model_name is None:
        model_name = get_default_model_for_input_data(df)

    artefatos = joblib.load(f'{RELEASE_MODELS}/{model_name}')

    modelo = artefatos['modelo']
    imputer = artefatos['imputer']
    scaler = artefatos['scaler']
    ocsvm = artefatos['ocsvm']
    c = artefatos['c']
    colunas_notas = artefatos['colunas_notas']
    s_min = artefatos['scaler_score_min']
    s_max = artefatos['scaler_score_max']
    pesos_disciplinas = artefatos.get('pesos_disciplinas', None)
    k_ultimas = artefatos.get('k_ultimas', None)
    threshold_salvo = artefatos.get('threshold', None)  # NOVO
    percentil_salvo = artefatos.get('percentil', None)  # NOVO

    for col in colunas_notas:
        if col not in df.columns:
            df[col] = -1.0

    features = criar_features(df[colunas_notas], colunas_notas, pesos_disciplinas=pesos_disciplinas,
                              k_ultimas=k_ultimas)
    features = features.reindex(columns=modelo.feature_names_in_, fill_value=0)

    X = pd.DataFrame(imputer.transform(features), columns=features.columns, index=features.index)

    prob_pu = np.clip(modelo.predict_proba(X)[:, 1] / c, 0.0, 1.0)

    score_oneclass = ocsvm.decision_function(scaler.transform(X))
    prob_oneclass = np.clip((score_oneclass - s_min) / (s_max - s_min + 1e-9), 0.0, 1.0)

    score_final = 0.7 * prob_pu + 0.3 * prob_oneclass

    # Determina o threshold (prioridade: parâmetro > salvo no modelo > default)
    if percentil is not None:
        threshold_efetivo = float(np.percentile(score_final, percentil))
    elif threshold is not None:
        threshold_efetivo = float(threshold)
    elif threshold_salvo is not None:
        threshold_efetivo = float(threshold_salvo)
    else:
        threshold_efetivo = float(np.percentile(score_final, 90))

    def classificar(pu, one, score):
        if score >= threshold_efetivo:
            return 'PROVÁVEL APROVADO'
        elif pu >= 0.4 and one >= 0.4:
            return 'MÉDIA CONFIANÇA'
        elif pu >= 0.2 or one >= 0.2:
            return 'BAIXA CONFIANÇA'
        else:
            return 'PERFIL DIFERENTE'

    resultado = pd.DataFrame({
        'prob_pu': prob_pu,
        'prob_oneclass': prob_oneclass,
        'score_final': score_final,
        'threshold': threshold_efetivo,
        'confianca': [classificar(p, o, s) for p, o, s in zip(prob_pu, prob_oneclass, score_final)],
        'media_geral': features['media_geral'].values
    }, index=df.index)

    if return_features:
        return resultado, features
    return resultado