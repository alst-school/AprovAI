import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.utils import get_default_model_for_input_data, RELEASE_MODELS, json_to_dataframe, fill_input_data
from train_data.trainer import criar_features


def predict_approval(series: pd.Series, model_name=None,
                     return_features=False, threshold=None, percentil=None,
                     prob_base=None, simplify: bool = True) -> dict:
    """
    Função para prever a aprovação de registros em um DataFrame usando um modelo treinado.

    Args:
        series (pd.Series): Serie contendo os dados a serem previstos.
        model_name (str): Nome do modelo treinado a ser usado para previsão.
        return_features (bool): Se True, retorna também as features usadas.
        threshold (float): Threshold absoluto opcional (sobrescreve o salvo).
        percentil (float): Percentil opcional para calcular o threshold dinamicamente.
        prob_base (float): Probabilidade base (prior) de aprovação usada no cálculo de
            `aprovacao_esperada` quando o perfil é atípico (prob_oneclass baixo).
            Se None, usa a taxa de aprovação do treino (n_positivos / n_amostras)
            quando disponível; caso contrário, 0.5.

    Returns:
        pd.DataFrame: DataFrame com as colunas 'prob_pu', 'prob_oneclass',
            'score_final', 'threshold', 'confianca', 'media_geral' e
            'aprovacao_esperada'.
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
    threshold_salvo = artefatos.get('threshold', None)
    percentil_salvo = artefatos.get('percentil', None)

    # Prior de aprovação: parâmetro > taxa do treino > neutro 0.5
    if prob_base is None:
        metricas = artefatos.get('metricas', {}) or {}
        n_pos = metricas.get('n_positivos')
        n_tot = metricas.get('n_amostras')
        if n_pos is not None and n_tot:
            prob_base = float(n_pos) / float(n_tot)
        else:
            prob_base = 0.5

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

    # Probabilidade esperada de aprovação: pesa a predição do classificador
    # pela tipicidade do perfil. Perfil atípico (prob_oneclass -> 0) recua para
    # a probabilidade base, evitando confiar em um prob_pu alto de um aluno fora
    # da distribuição dos aprovados do treino.
    #   prob_oneclass = 1  -> aprovacao_esperada = prob_pu
    #   prob_oneclass = 0  -> aprovacao_esperada = prob_base
    aprovacao_esperada = np.clip(
        prob_pu * prob_oneclass + prob_base * (1.0 - prob_oneclass),
        0.0, 1.0
    )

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
            return 'ALTA'
        elif pu >= 0.4 and one >= 0.4:
            return 'MÉDIA'
        elif pu >= 0.2 or one >= 0.2:
            return 'BAIXA'
        else:
            return 'MUITO BAIXA'

    if simplify:
        resultado = {
            'confianca_aprovacao': [classificar(p, o, s) for p, o, s in zip(prob_pu, prob_oneclass, score_final)][0],
            'media_geral': features['media_geral'].values[0],
            'aprovacao_esperada': aprovacao_esperada[0],
        }
    else:
        resultado = {
            'prob_pu': prob_pu[0],
            'prob_oneclass': prob_oneclass[0],
            'score_final': score_final[0],
            'threshold': threshold_efetivo,
            'confianca_aprovacao': [classificar(p, o, s) for p, o, s in zip(prob_pu, prob_oneclass, score_final)][0],
            'media_geral': features['media_geral'].values[0],
            'aprovacao_esperada': aprovacao_esperada[0],
        }

    result = resultado
    result['model_name'] = model_name

    if return_features:
        result['extra_features'] = json.loads(json.dumps(features.to_dict(orient='list')))

    return result


def predict_approval_from_json(data: dict, model_name=None, return_features=False,
                               threshold=None, percentil=None, prob_base=None, simplify: bool = True):
    input_data = fill_input_data(data)
    df = json_to_dataframe(input_data)
    return predict_approval(df.iloc[0], model_name=model_name,
                            return_features=return_features,
                            threshold=threshold,
                            percentil=percentil,
                            prob_base=prob_base,
                            simplify=simplify)