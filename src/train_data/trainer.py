import os
import re
import json
import shutil
import time
import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
import joblib
import matplotlib

from src.core.utils import extract_academic_years, academic_years_to_string_sufix

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from datetime import datetime
from scipy import stats
from itertools import product
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import OneClassSVM
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, precision_score, recall_score
)
from joblib import Parallel, delayed

from src.core.utils import RegisterProcessingTime

warnings.filterwarnings('ignore')

MODELS_ROOT_PATH = os.getcwd() + os.sep + 'models' + os.sep
CHARTS_PATH = MODELS_ROOT_PATH + 'charts' + os.sep
METRICS_PATH = MODELS_ROOT_PATH + 'metrics' + os.sep
DATASET_PATH = os.getcwd() + os.sep + 'datasets' + os.sep

# Cria as pastas necessárias logo na importação do módulo
for _dir in (MODELS_ROOT_PATH, CHARTS_PATH, METRICS_PATH):
    os.makedirs(_dir, exist_ok=True)

# ============================================================
# ENGENHARIA DE FEATURES
# ============================================================
PESOS_DISCIPLINAS = {
    'biologia': 5.0,   # peso alto
    'quimica': 4.0,
    'fisica': 3.0,
    'producaotextual': 3.0,
    'matematica': 2.0,
    'portugues': 1.5,
    'humanidades': 1.0
}


def _ordenar_colunas_temporal(colunas):
    """
    Ordena as colunas de notas por ordem temporal.
    Ex: '#biologia#av1', '#biologia#av2', '#biologia#rec'

    Regra: 'av' + número vem primeiro, ordenado pelo número.
           'rec' e outras strings vêm depois.
    """
    def chave_ordenacao(col):
        # Extrai o sufixo depois da segunda '#'
        partes = col.split('#')
        if len(partes) < 3:
            return (0, 0)

        sufixo = partes[2].lower()

        # Se for av1, av2, av3... ordena pelo número
        match_av = re.match(r'av(\d+)', sufixo)
        if match_av:
            return (1, int(match_av.group(1)))

        # Se for rec, sim, rep etc., vem depois
        match_num = re.search(r'(\d+)', sufixo)
        if match_num:
            return (2, int(match_num.group(1)))

        # Qualquer outra coisa, por ordem alfabética no final
        return (3, sufixo)

    return sorted(colunas, key=chave_ordenacao)


def _features_temporais_por_disciplina(df, cols_disc_ordenadas, disc, features, k_ultimas=2):
    """
    Adiciona features temporais para uma disciplina específica.
    """
    # Pega apenas as notas válidas (não-NaN) em ordem temporal
    # Mas precisamos manter a posição para calcular a tendência corretamente

    notas_ordenadas = df[cols_disc_ordenadas].values  # shape: (n_alunos, n_provas)
    n_provas = notas_ordenadas.shape[1]

    if n_provas < 2:
        # Se só tem uma prova, não dá para calcular tendência
        features[f'{disc}_tendencia'] = np.nan
        features[f'{disc}_dif_ultima_primeira'] = np.nan
        features[f'{disc}_media_ultimas_k'] = notas_ordenadas[:, 0]
        features[f'{disc}_media_primeiras_k'] = notas_ordenadas[:, 0]
        features[f'{disc}_razao_ultimas_primeiras'] = 1.0
        features[f'{disc}_volatilidade_temporal'] = 0.0
        features[f'{disc}_max_quedas_seguidas'] = 0
        return features

    # --- TENDÊNCIA (slope da regressão linear) ---
    # Para cada aluno, regressão nota ~ posição_da_prova
    x = np.arange(n_provas)
    slopes = np.full(len(df), np.nan)

    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        mascara = ~np.isnan(notas_i)
        if mascara.sum() >= 2:
            slope, _, _, _, _ = stats.linregress(x[mascara], notas_i[mascara])
            slopes[i] = slope

    features[f'{disc}_tendencia'] = slopes

    # --- DIFERENÇA ÚLTIMA - PRIMEIRA (com notas válidas) ---
    dif_ult_primeira = np.full(len(df), np.nan)
    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        notas_validas = notas_i[~np.isnan(notas_i)]
        if len(notas_validas) >= 2:
            dif_ult_primeira[i] = notas_validas[-1] - notas_validas[0]
    features[f'{disc}_dif_ultima_primeira'] = dif_ult_primeira

    # --- MÉDIA DAS ÚLTIMAS K NOTAS ---
    media_ultimas = np.full(len(df), np.nan)
    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        notas_validas = notas_i[~np.isnan(notas_i)]
        if len(notas_validas) > 0:
            k = min(k_ultimas, len(notas_validas))
            media_ultimas[i] = notas_validas[-k:].mean()
    features[f'{disc}_media_ultimas_k'] = media_ultimas

    # --- MÉDIA DAS PRIMEIRAS K NOTAS ---
    media_primeiras = np.full(len(df), np.nan)
    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        notas_validas = notas_i[~np.isnan(notas_i)]
        if len(notas_validas) > 0:
            k = min(k_ultimas, len(notas_validas))
            media_primeiras[i] = notas_validas[:k].mean()
    features[f'{disc}_media_primeiras_k'] = media_primeiras

    # --- RAZÃO ÚLTIMAS / PRIMEIRAS ---
    features[f'{disc}_razao_ultimas_primeiras'] = (
        features[f'{disc}_media_ultimas_k'] /
        (features[f'{disc}_media_primeiras_k'] + 1e-9)
    )

    # --- VOLATILIDADE TEMPORAL (std das diferenças consecutivas) ---
    volatilidade = np.full(len(df), np.nan)
    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        notas_validas = notas_i[~np.isnan(notas_i)]
        if len(notas_validas) >= 2:
            diffs = np.diff(notas_validas)
            volatilidade[i] = np.std(diffs)
    features[f'{disc}_volatilidade_temporal'] = volatilidade

    # --- MÁXIMO DE QUEDAS SEGUIDAS ---
    max_quedas = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        notas_i = notas_ordenadas[i, :]
        notas_validas = notas_i[~np.isnan(notas_i)]
        if len(notas_validas) >= 2:
            diffs = np.diff(notas_validas)
            # Conta sequências negativas
            atual = 0
            max_atual = 0
            for d in diffs:
                if d < 0:
                    atual += 1
                    max_atual = max(max_atual, atual)
                else:
                    atual = 0
            max_quedas[i] = max_atual
    features[f'{disc}_max_quedas_seguidas'] = max_quedas

    return features


def criar_features(df_entrada, colunas_notas, pesos_disciplinas=None, k_ultimas: int = None):
    """
    Cria features agregadas por disciplina, incluindo features temporais.
    Funciona para 1 ou N alunos.
    """
    df = df_entrada.copy()
    df[colunas_notas] = df[colunas_notas].replace(-1.0, np.nan)

    def extrair_disciplina(coluna):
        match = re.match(r'#(.+?)#', coluna)
        return match.group(1) if match else None

    mapa_disciplinas = {c: extrair_disciplina(c) for c in colunas_notas}
    disciplinas = {d for d in mapa_disciplinas.values() if d is not None}

    features = pd.DataFrame(index=df.index)

    # ============================================================
    # FEATURES ESTATÍSTICAS POR DISCIPLINA (versão original)
    # ============================================================
    for disc in disciplinas:
        cols_disc = [c for c, d in mapa_disciplinas.items() if d == disc]

        features[f'{disc}_media'] = df[cols_disc].mean(axis=1)
        features[f'{disc}_mediana'] = df[cols_disc].median(axis=1)
        features[f'{disc}_std'] = df[cols_disc].std(axis=1)
        features[f'{disc}_max'] = df[cols_disc].max(axis=1)
        features[f'{disc}_min'] = df[cols_disc].min(axis=1)
        features[f'{disc}_qtd_notas'] = df[cols_disc].notna().sum(axis=1)

    # ============================================================
    # FEATURES TEMPORAIS POR DISCIPLINA (NOVO)
    # ============================================================
    if k_ultimas is not None and k_ultimas > 1:
        for disc in disciplinas:
            cols_disc = [c for c, d in mapa_disciplinas.items() if d == disc]
            cols_disc_ordenadas = _ordenar_colunas_temporal(cols_disc)

            features = _features_temporais_por_disciplina(
                df, cols_disc_ordenadas, disc, features, k_ultimas=k_ultimas
            )

    # ============================================================
    # FEATURES GLOBAIS
    # ============================================================
    medias = [c for c in features.columns if c.endswith('_media')]

    features['media_geral'] = features[medias].mean(axis=1)
    features['consistencia_geral'] = features[medias].std(axis=1)
    features['qtd_disciplinas_com_nota'] = features[medias].notna().sum(axis=1)

    # Features temporais globais
    if k_ultimas is not None and k_ultimas > 1:
        tendencias = [c for c in features.columns if c.endswith('_tendencia')]
        features['tendencia_geral'] = features[tendencias].mean(axis=1)
        features['qtd_disciplinas_melhorando'] = (features[tendencias] > 0.1).sum(axis=1)
        features['qtd_disciplinas_piorando'] = (features[tendencias] < -0.1).sum(axis=1)

    # Peso por disciplina (se fornecido)
    if pesos_disciplinas is not None:
        soma_pesos = sum(pesos_disciplinas.values())
        pesos_norm = {k: v / soma_pesos for k, v in pesos_disciplinas.items()}

        media_ponderada = pd.Series(0.0, index=df.index)
        for disc, peso in pesos_norm.items():
            col = f'{disc}_media'
            if col in features.columns:
                media_ponderada += peso * features[col].fillna(0)

        features['media_geral_ponderada'] = media_ponderada
        features['razao_ponderada_simples'] = (
            features['media_geral_ponderada'] /
            (features['media_geral'] + 1e-9)
        )

    cols_rec = [c for c in colunas_notas if 'rec' in c]
    features['qtd_recuperacoes'] = df[cols_rec].notna().sum(axis=1)
    features['qtd_faltas_av'] = df[colunas_notas].isna().sum(axis=1)

    return features


def _calcular_sample_weight(df, features, pesos_disciplinas=PESOS_DISCIPLINAS):
    """
    Dá mais peso de treino aos alunos que são fortes nas matérias críticas.
    """
    # Média ponderada (mesma lógica da Forma 1)
    soma_pesos = sum(pesos_disciplinas.values())
    pesos_norm = {k: v / soma_pesos for k, v in pesos_disciplinas.items()}

    media_ponderada = pd.Series(0.0, index=df.index)
    for disc, peso in pesos_norm.items():
        col = f'{disc}_media'
        if col in features.columns:
            media_ponderada += peso * features[col].fillna(0)

    # Transforma a média ponderada em peso de amostra
    # Alunos com alta média ponderada têm mais influência
    sample_weight = (media_ponderada - media_ponderada.min() + 1.0) / \
                    (media_ponderada.max() - media_ponderada.min() + 1.0)

    return sample_weight.values



# ============================================================
# SUBAMOSTRAGEM
# ============================================================
def subamostrar_por_proporcao(df, ratio=10, coluna_alvo='aprovado', random_state=42):
    """
    Mantém todos os aprovado=1 e 'ratio' negativos para cada positivo.
    Ex: ratio=5 → 5 zeros para cada 1.
    """
    df_pos = df[df[coluna_alvo] == 1].copy()
    df_neg = df[df[coluna_alvo] == 0].copy()

    n_pos = len(df_pos)
    n_neg_desejado = min(int(ratio * n_pos), len(df_neg))

    df_neg_amostra = df_neg.sample(n=n_neg_desejado, random_state=random_state)

    return pd.concat([df_pos, df_neg_amostra], ignore_index=True)


def subamostrar_por_quantidade(df, n_zeros_manter, coluna_alvo='aprovado', random_state=42):
    """
    Mantém todos os aprovado=1 e uma quantidade fixa de aprovado=0.
    """
    df_pos = df[df[coluna_alvo] == 1].copy()
    df_neg = df[df[coluna_alvo] == 0].copy()

    if n_zeros_manter >= len(df_neg):
        print(f"⚠ Número solicitado ({n_zeros_manter}) é maior ou igual ao total "
              f"de negativos ({len(df_neg)}). Retornando dataframe original.")
        return df.copy()

    df_neg_amostra = df_neg.sample(n=n_zeros_manter, random_state=random_state)

    return pd.concat([df_pos, df_neg_amostra], ignore_index=True)


# ============================================================
# OTIMIZAÇÃO COM PSO
# ============================================================
def _espaco_busca_pso(nome_modelo):
    """
    Retorna os limites inferiores e superiores do espaço de busca
    para cada modelo. A ordem dos parâmetros deve bater com
    _criar_modelo_particula.
    """
    if nome_modelo == 'histgradientboosting':
        # [learning_rate, max_iter, max_depth, min_samples_leaf, l2_regularization]
        lb = np.array([0.01, 100,   3,  5,  0.0])
        ub = np.array([0.20, 1000, 10, 50, 10.0])
        return lb, ub

    elif nome_modelo == 'randomforest':
        # [n_estimators, max_depth, min_samples_leaf, max_features]
        lb = np.array([100,  5,  2, 0.3])
        ub = np.array([800, 20, 20, 1.0])
        return lb, ub

    elif nome_modelo == 'xgboost':
        # [n_estimators, learning_rate, max_depth, min_child_weight,
        #  subsample, colsample_bytree, reg_alpha, reg_lambda]
        lb = np.array([100,  0.01, 3,  1,  0.5, 0.5, 0.0,  0.0])
        ub = np.array([800,  0.30, 10, 20, 1.0, 1.0, 10.0, 10.0])
        return lb, ub

    elif nome_modelo == 'ocsvm':
        # [nu, gamma_log]  gamma = 10 ** gamma_log
        lb = np.array([0.01, -3.0])
        ub = np.array([0.50,  1.0])
        return lb, ub

    else:
        raise ValueError(f"Modelo {nome_modelo} não suportado para PSO.")


def _criar_modelo_particula(nome_modelo, posicao, y=None):
    """
    Converte uma posição do enxame (vetor contínuo) em um modelo instanciado.

    Nota sobre paralelismo: os modelos são instanciados com n_jobs=1 de
    propósito, porque o paralelismo é feito no nível DAS PARTÍCULAS
    (via joblib.Parallel). Isso evita paralelismo aninhado.
    """
    if nome_modelo == 'histgradientboosting':
        lr, max_iter, max_depth, min_samples_leaf, l2 = posicao
        return HistGradientBoostingClassifier(
            learning_rate=float(lr),
            max_iter=int(round(max_iter)),
            max_depth=int(round(max_depth)),
            min_samples_leaf=int(round(min_samples_leaf)),
            l2_regularization=float(l2),
            class_weight='balanced',
            early_stopping=False,
            random_state=42
        )

    elif nome_modelo == 'randomforest':
        n_est, max_depth, min_samples_leaf, max_features = posicao
        return RandomForestClassifier(
            n_estimators=int(round(n_est)),
            max_depth=int(round(max_depth)),
            min_samples_leaf=int(round(min_samples_leaf)),
            max_features=float(max_features),
            class_weight='balanced_subsample',
            random_state=42,
            n_jobs=1
        )

    elif nome_modelo == 'xgboost':
        from xgboost import XGBClassifier
        n_est, lr, max_depth, min_child, subsample, colsample, reg_a, reg_l = posicao
        return XGBClassifier(
            n_estimators=int(round(n_est)),
            learning_rate=float(lr),
            max_depth=int(round(max_depth)),
            min_child_weight=float(min_child),
            subsample=float(subsample),
            colsample_bytree=float(colsample),
            reg_alpha=float(reg_a),
            reg_lambda=float(reg_l),
            scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()) if y is not None else 1.0,
            eval_metric='aucpr',
            random_state=42,
            n_jobs=1
        )

    elif nome_modelo == 'ocsvm':
        nu, gamma_log = posicao
        gamma = 10 ** float(gamma_log)
        return OneClassSVM(
            kernel='rbf',
            gamma=gamma,
            nu=float(nu)
        )

    else:
        raise ValueError(f"Modelo {nome_modelo} não suportado.")


def _avaliar_particula(nome_modelo, posicao, X, y, cv):
    """
    Avalia uma única partícula do PSO.
    Retorna o custo (-AP) que o PSO deve minimizar.

    Está no nível de módulo para que o joblib (backend loky) consiga
    serializá-la corretamente.
    """
    try:
        modelo = _criar_modelo_particula(nome_modelo, posicao, y=y)
        probs = cross_val_predict(
            modelo, X, y, cv=cv, method='predict_proba', n_jobs=1
        )[:, 1]
        ap = average_precision_score(y, probs)
        return -ap
    except Exception:
        # Parâmetros inválidos → penaliza com custo alto
        return 1.0


def _funcao_objetivo_pso(nome_modelo, X, y, cv, n_jobs_pso=1):
    """
    Retorna a função de fitness que o PSO vai minimizar.
    Maximizamos Average Precision (AP), então minimizamos -AP.

    n_jobs_pso: número de partículas avaliadas em paralelo.
                -1 usa todos os cores disponíveis.
    """
    def fitness(posicao):
        n_particulas = posicao.shape[0]

        if n_jobs_pso == 1:
            # Modo sequencial
            custos = np.zeros(n_particulas)
            for i in range(n_particulas):
                custos[i] = _avaliar_particula(nome_modelo, posicao[i], X, y, cv)
        else:
            # Modo paralelo: cada partícula em um processo separado
            custos = np.array(
                Parallel(n_jobs=n_jobs_pso, backend='loky', verbose=0)(
                    delayed(_avaliar_particula)(nome_modelo, posicao[i], X, y, cv)
                    for i in range(n_particulas)
                )
            )

        return custos

    return fitness


def otimizar_modelo_pso(nome_modelo, X, y, cv=None,
                        n_particulas=8, iteracoes=10,
                        verbose=True, w=0.7, c1=0.5, c2=0.5,
                        n_jobs_pso=-1, plotar_evolucao=True):
    """
    Roda PSO para otimizar hiperparâmetros de um modelo candidato.

    Parâmetros:
    - n_jobs_pso: paralelismo na avaliação das partículas (-1 = todos os cores)
    - plotar_evolucao: salva gráfico da evolução do AP ao longo das iterações

    Retorna:
    - melhor_pos: vetor com a melhor posição encontrada
    - melhor_ap: melhor AP encontrado
    - historico: lista com o melhor AP de cada iteração
    """
    try:
        import pyswarms as ps
    except ImportError:
        raise ImportError(
            "Biblioteca 'pyswarms' não instalada. Execute: pip install pyswarms"
        )

    if cv is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lb, ub = _espaco_busca_pso(nome_modelo)

    options = {
        'c1': c1,
        'c2': c2,
        'w': w,
        'k': 3,        # vizinhos (topologia ring)
        'p': 2         # norma L2
    }

    otimizador = ps.single.LocalBestPSO(
        n_particles=n_particulas,
        dimensions=len(lb),
        options=options,
        bounds=(lb, ub)
    )

    if verbose:
        print(f"\nOtimizando {nome_modelo} com PSO...")
        print(f"  Partículas: {n_particulas} | Iterações: {iteracoes} | "
              f"n_jobs_pso: {n_jobs_pso}")

    melhor_custo, melhor_pos = otimizador.optimize(
        _funcao_objetivo_pso(nome_modelo, X, y, cv, n_jobs_pso=n_jobs_pso),
        iters=iteracoes,
        verbose=verbose
    )

    melhor_ap = -melhor_custo
    historico = [-c for c in otimizador.cost_history]

    if verbose:
        print(f"  Melhor AP: {melhor_ap:.4f}")
        print(f"  Melhor posição: {np.round(melhor_pos, 4)}")

    if plotar_evolucao:
        _plotar_evolucao_pso(historico, nome_modelo)

    return melhor_pos, melhor_ap, historico


def _plotar_evolucao_pso(historico, nome_modelo):
    """
    Plota e salva a evolução do AP ao longo das iterações do PSO.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    iteracoes = range(1, len(historico) + 1)

    ax.plot(iteracoes, historico, 'o-', color='#2ecc71', linewidth=2,
            markersize=8, label='Melhor AP')

    ax.axhline(y=historico[-1], color='red', linestyle='--', linewidth=1.5,
               alpha=0.7, label=f'AP final = {historico[-1]:.4f}')

    ax.set_xlabel('Iteração', fontsize=12)
    ax.set_ylabel('Average Precision (AP)', fontsize=12)
    ax.set_title(f'Evolução do PSO - {nome_modelo}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(historico))

    ax.annotate(f'{historico[0]:.4f}', xy=(1, historico[0]),
                xytext=(1.5, historico[0] + 0.02),
                fontsize=10, color='blue')
    ax.annotate(f'{historico[-1]:.4f}', xy=(len(historico), historico[-1]),
                xytext=(len(historico) - 0.5, historico[-1] + 0.02),
                fontsize=10, color='red')

    plt.tight_layout()

    caminho = f'{CHARTS_PATH}pso_evolucao_{nome_modelo}.png'
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  → Gráfico de evolução salvo: {caminho}")


def otimizar_ocsvm_pso(X_positivos, X_nao_rotulados,
                       n_particulas=8, iteracoes=10, verbose=True,
                       w=0.7, c1=0.5, c2=0.5):
    """
    Otimiza One-Class SVM maximizando a separação entre positivos e
    uma amostra de não-rotulados.

    Retorna:
    - melhor_pos: vetor [nu, gamma_log] otimizado
    """
    try:
        import pyswarms as ps
    except ImportError:
        raise ImportError(
            "Biblioteca 'pyswarms' não instalada. Execute: pip install pyswarms"
        )

    lb, ub = _espaco_busca_pso('ocsvm')

    options = {'c1': c1, 'c2': c2, 'w': w, 'k': 3, 'p': 2}

    otimizador = ps.single.LocalBestPSO(
        n_particles=n_particulas,
        dimensions=len(lb),
        options=options,
        bounds=(lb, ub)
    )

    scaler = StandardScaler()
    X_pos_scaled = scaler.fit_transform(X_positivos)

    # Amostra de não-rotulados para validação (limita a 2000 p/ velocidade)
    rng = np.random.RandomState(42)
    if len(X_nao_rotulados) > 2000:
        idx = rng.choice(len(X_nao_rotulados), 2000, replace=False)
        X_neg_sample = X_nao_rotulados[idx]
    else:
        X_neg_sample = X_nao_rotulados

    X_neg_scaled = scaler.transform(X_neg_sample)

    def fitness(posicao):
        n_particulas = posicao.shape[0]
        custos = np.zeros(n_particulas)

        for i in range(n_particulas):
            try:
                modelo = _criar_modelo_particula('ocsvm', posicao[i])

                # Ajusta no treino
                modelo.fit(X_pos_scaled)

                # Score nos positivos (quanto maior, melhor)
                scores_pos = modelo.score_samples(X_pos_scaled)
                # Score nos negativos (quanto menor, melhor)
                scores_neg = modelo.score_samples(X_neg_scaled)

                # Métrica: separação entre distribuições
                media_pos = np.mean(scores_pos)
                media_neg = np.mean(scores_neg)
                std_pos = np.std(scores_pos) + 1e-9

                # Queremos: scores_pos >> scores_neg
                separacao = (media_pos - media_neg) / std_pos
                custos[i] = -separacao

            except Exception:
                custos[i] = 1.0

        return custos

    if verbose:
        print("\nOtimizando One-Class SVM com PSO...")

    melhor_custo, melhor_pos = otimizador.optimize(
        fitness, iters=iteracoes, verbose=verbose
    )

    if verbose:
        nu_otim, gamma_log_otim = melhor_pos
        print(f"  Melhor nu: {nu_otim:.4f} | Melhor gamma: {10 ** gamma_log_otim:.4f}")

    return melhor_pos


# ============================================================
# CANDIDATOS DE MODELOS (aceita PSO)
# ============================================================
def _criar_candidatos(y, params_otimizados=None):
    """
    Retorna lista de tuplas (nome, instancia_modelo).
    Ignora LightGBM devido a incompatibilidade no ambiente atual.

    params_otimizados: dict opcional {nome_modelo: posicao_otimizada}
    onde posicao_otimizada é o vetor contínuo retornado pelo PSO.

    Nota: os modelos são criados com n_jobs=1 para o paralelismo ser
    feito no nível DOS MODELOS (via joblib.Parallel), evitando
    paralelismo aninhado.
    """
    candidatos = []
    params_otimizados = params_otimizados or {}

    # 1. HistGradientBoostingClassifier (sklearn)
    if 'histgradientboosting' in params_otimizados:
        candidatos.append((
            'histgradientboosting',
            _criar_modelo_particula('histgradientboosting', params_otimizados['histgradientboosting'], y=y)
        ))
    else:
        candidatos.append((
            'histgradientboosting',
            HistGradientBoostingClassifier(
                learning_rate=0.03,
                max_iter=800,
                max_depth=8,
                min_samples_leaf=10,
                l2_regularization=1.0,
                class_weight='balanced',
                early_stopping=False,
                random_state=42
            )
        ))

    # 2. RandomForestClassifier (sklearn)
    if 'randomforest' in params_otimizados:
        candidatos.append((
            'randomforest',
            _criar_modelo_particula('randomforest', params_otimizados['randomforest'], y=y)
        ))
    else:
        candidatos.append((
            'randomforest',
            RandomForestClassifier(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=5,
                class_weight='balanced_subsample',
                random_state=42,
                n_jobs=1
            )
        ))

    # 3. XGBoost
    try:
        from xgboost import XGBClassifier
        if 'xgboost' in params_otimizados:
            candidatos.append((
                'xgboost',
                _criar_modelo_particula('xgboost', params_otimizados['xgboost'], y=y)
            ))
        else:
            candidatos.append((
                'xgboost',
                XGBClassifier(
                    n_estimators=800,
                    learning_rate=0.03,
                    max_depth=8,
                    min_child_weight=10,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()),
                    eval_metric='aucpr',
                    random_state=42,
                    n_jobs=1
                )
            ))
    except ImportError:
        pass

    return candidatos


# ============================================================
# AVALIACAO DE CANDIDATOS (PARALELA)
# ============================================================
def _avaliar_modelo_individual(nome, modelo, X, y, cv):
    """
    Avalia um único modelo candidato via cross_val_predict.
    Retorna None em caso de erro.

    Está no nível de módulo para que o joblib (backend loky) consiga
    serializá-la corretamente.
    """
    try:
        probs = cross_val_predict(
            modelo, X, y, cv=cv, method='predict_proba', n_jobs=1
        )[:, 1]

        pred_bin = (probs >= np.percentile(probs, 90)).astype(int)

        ap = average_precision_score(y, probs)
        auc = roc_auc_score(y, probs)
        f1 = f1_score(y, pred_bin, zero_division=0)

        score = 0.40 * ap + 0.40 * auc + 0.20 * f1

        return {
            'nome': nome,
            'modelo': modelo,
            'probs': probs,
            'ap': ap,
            'auc': auc,
            'f1': f1,
            'score': score
        }

    except Exception as e:
        print(f"     ✗ {nome} falhou: {type(e).__name__}: {e}")
        return None


def _avaliar_candidatos(X, y, cv, verbose=True, params_otimizados=None, n_jobs=-1):
    """
    Testa todos os candidatos via cross_val_predict EM PARALELO.

    Parâmetros:
    - n_jobs: número de modelos avaliados em paralelo (-1 = todos os cores)

    Retorna:
    - ranking ordenado
    - probabilidades OOF do melhor
    - nome do melhor
    - instancia do melhor
    """
    if verbose:
        print(f"\nAvaliando modelos candidatos em paralelo (n_jobs={n_jobs})...")

    candidatos = _criar_candidatos(y, params_otimizados=params_otimizados)

    resultados = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(
        delayed(_avaliar_modelo_individual)(nome, modelo, X, y, cv)
        for nome, modelo in candidatos
    )

    resultados = [r for r in resultados if r is not None]

    if not resultados:
        raise RuntimeError("Nenhum modelo candidato conseguiu ser avaliado.")

    resultados = sorted(resultados, key=lambda x: x['score'], reverse=True)

    if verbose:
        for r in resultados:
            print(f"  → {r['nome']}: AP={r['ap']:.4f} | AUC={r['auc']:.4f} | "
                  f"F1={r['f1']:.4f} | score={r['score']:.4f}")
        print(f"\nMelhor modelo: {resultados[0]['nome']} "
              f"(score={resultados[0]['score']:.4f})")

    return resultados


# ============================================================
# OTIMIZAÇÃO DE THRESHOLD E PERCENTIL (NOVO)
# ============================================================
def _avaliar_metrica_score(y_true, probs, threshold, metrica='f1', k=100):
    """
    Avalia uma métrica para um threshold específico.
    """
    pred_bin = (probs >= threshold).astype(int)

    if metrica == 'f1':
        return f1_score(y_true, pred_bin, zero_division=0)
    elif metrica == 'precision':
        return precision_score(y_true, pred_bin, zero_division=0)
    elif metrica == 'recall':
        return recall_score(y_true, pred_bin, zero_division=0)
    elif metrica == 'precision_at_k':
        # Precision@K: dos K maiores scores, quantos são positivos
        k_eff = min(k, len(y_true))
        idx_top = np.argsort(probs)[-k_eff:]
        return float(y_true[idx_top].mean())
    else:
        raise ValueError(f"Métrica {metrica} não suportada.")


def _otimizar_threshold_grid(y_true, probs, metrica='f1',
                             thresholds=None, k=100):
    """
    Otimiza o threshold via grid search simples.

    Retorna:
    - melhor_threshold
    - melhor_valor_metrica
    - resultados_df (DataFrame com todos os testes)
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)  # 0.05, 0.10, ..., 0.95

    resultados = []
    for thresh in thresholds:
        valor = _avaliar_metrica_score(y_true, probs, thresh, metrica, k)
        resultados.append({'threshold': thresh, metrica: valor})

    df_resultados = pd.DataFrame(resultados)
    melhor_idx = df_resultados[metrica].idxmax()
    melhor_threshold = float(df_resultados.loc[melhor_idx, 'threshold'])
    melhor_valor = float(df_resultados.loc[melhor_idx, metrica])

    return melhor_threshold, melhor_valor, df_resultados


def _otimizar_percentil_grid(y_true, probs, metrica='f1',
                             percentis=None, k=100):
    """
    Otimiza o percentil para definir o threshold.
    O threshold é definido como o valor no percentil das probabilidades.

    Retorna:
    - melhor_percentil (0-100)
    - melhor_threshold
    - melhor_valor_metrica
    - resultados_df
    """
    if percentis is None:
        percentis = np.arange(80, 99, 1)  # 80%, 81%, ..., 98%

    resultados = []
    for pct in percentis:
        threshold = np.percentile(probs, pct)
        valor = _avaliar_metrica_score(y_true, probs, threshold, metrica, k)
        resultados.append({'percentil': int(pct), 'threshold': threshold, metrica: valor})

    df_resultados = pd.DataFrame(resultados)
    melhor_idx = df_resultados[metrica].idxmax()
    melhor_percentil = int(df_resultados.loc[melhor_idx, 'percentil'])
    melhor_threshold = float(df_resultados.loc[melhor_idx, 'threshold'])
    melhor_valor = float(df_resultados.loc[melhor_idx, metrica])

    return melhor_percentil, melhor_threshold, melhor_valor, df_resultados


def _plotar_otimizacao_threshold(df_resultados, metrica, nome_modelo, salvar=True):
    """
    Plota a evolução da métrica em função do threshold.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    coluna_metrica = metrica
    coluna_x = 'threshold' if 'threshold' in df_resultados.columns else 'percentil'

    ax.plot(df_resultados[coluna_x], df_resultados[coluna_metrica], 'o-',
            color='#2ecc71', linewidth=2, markersize=8)

    # Marca o ponto ótimo
    melhor_idx = df_resultados[coluna_metrica].idxmax()
    melhor_x = df_resultados.loc[melhor_idx, coluna_x]
    melhor_y = df_resultados.loc[melhor_idx, coluna_metrica]
    ax.axvline(melhor_x, color='red', linestyle='--', alpha=0.7)
    ax.annotate(f'Ótimo: {melhor_y:.4f}', xy=(melhor_x, melhor_y),
                xytext=(melhor_x + 0.02, melhor_y - 0.05),
                fontsize=10, color='red')

    ax.set_xlabel(f'{coluna_x.title()}', fontsize=12)
    ax.set_ylabel(f'{metrica.upper()}', fontsize=12)
    ax.set_title(f'Otimização de {coluna_x} - {nome_modelo}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if salvar:
        caminho = f'{CHARTS_PATH}otimizacao_{coluna_x}_{nome_modelo}.png'
        plt.savefig(caminho, dpi=150, bbox_inches='tight')
        print(f"  → Gráfico salvo: {caminho}")

    plt.close(fig)


def otimizar_threshold_e_percentil(y_true, probs, metrica='f1',
                                   salvar_graficos=True, verbose=True,
                                   nome_modelo='modelo'):
    """
    Função completa: otimiza threshold e percentil.

    Retorna dict com resultados.
    """
    resultados = {}

    # Otimiza threshold absoluto
    melhor_thresh, melhor_thresh_valor, df_thresh = _otimizar_threshold_grid(
        y_true, probs, metrica=metrica
    )
    resultados['threshold_otimo'] = {
        'valor': melhor_thresh,
        'metrica': round(melhor_thresh_valor, 4)
    }

    # Otimiza percentil
    melhor_pct, melhor_pct_thresh, melhor_pct_valor, df_pct = _otimizar_percentil_grid(
        y_true, probs, metrica=metrica
    )
    resultados['percentil_otimo'] = {
        'percentil': melhor_pct,
        'threshold': round(melhor_pct_thresh, 4),
        'metrica': round(melhor_pct_valor, 4)
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"OTIMIZAÇÃO DE THRESHOLD E PERCENTIL ({metrica.upper()})")
        print(f"{'='*60}")
        print(f"  Threshold ótimo: {melhor_thresh:.3f} → {metrica}={melhor_thresh_valor:.4f}")
        print(f"  Percentil ótimo: {melhor_pct}% → threshold={melhor_pct_thresh:.3f} → "
              f"{metrica}={melhor_pct_valor:.4f}")

        # Decisão
        if melhor_pct_valor >= melhor_thresh_valor:
            print(f"\n  ✅ Recomendado: usar PERCENTIL {melhor_pct}%")
            print(f"     (threshold dinâmico = {melhor_pct_thresh:.3f})")
            resultados['recomendacao'] = 'percentil'
        else:
            print(f"\n  ✅ Recomendado: usar THRESHOLD ABSOLUTO {melhor_thresh:.3f}")
            resultados['recomendacao'] = 'threshold'

    if salvar_graficos:
        _plotar_otimizacao_threshold(df_thresh, metrica, nome_modelo, salvar=True)
        _plotar_otimizacao_threshold(df_pct, metrica, nome_modelo, salvar=True)

    return resultados


# ============================================================
# OTIMIZAÇÃO COMBINADA (SUBAMOSTRAGEM + THRESHOLD) (NOVO)
# ============================================================
def _avaliar_combinacao(df, ratio, threshold, metrica='f1',
                        random_state=42, k=100, usar_pso=False,
                        modelos_pso=None, n_particulas=8, iteracoes_pso=10,
                        n_jobs=-1, n_jobs_pso=-1,
                        cv_splits_pso=3, cv_splits_final=5,
                        coluna_alvo='aprovado'):
    """
    Avalia uma combinação específica de (ratio, threshold).
    Retorna as métricas do modelo treinado.

    NOTA: Esta função é pesada (treina um modelo inteiro). Use com cuidado.
    """
    # Subamostra
    df_sub = subamostrar_por_proporcao(
        df, ratio=ratio, coluna_alvo=coluna_alvo, random_state=random_state
    )

    # Treina modelo PADRÃO (sem otimizar hiperparâmetros, p/ velocidade)
    # Isso assume que a função treinar_modelo já está definida
    # Para teste rápido, usamos configuração simplificada

    # Pipeline simplificado
    colunas_notas = [c for c in df_sub.columns if c != coluna_alvo]
    y = df_sub[coluna_alvo].values

    features = criar_features(df_sub, colunas_notas,
                              pesos_disciplinas=PESOS_DISCIPLINAS, k_ultimas=2)

    imputer = SimpleImputer(strategy='median')
    X_imp = pd.DataFrame(imputer.fit_transform(features), columns=features.columns, index=features.index)

    cv = StratifiedKFold(n_splits=cv_splits_final, shuffle=True, random_state=42)

    # Modelo rápido (XGBoost com parâmetros padrão)
    from xgboost import XGBClassifier
    modelo = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()),
        eval_metric='aucpr',
        random_state=42,
        n_jobs=n_jobs
    )

    probs = cross_val_predict(modelo, X_imp, y, cv=cv, method='predict_proba', n_jobs=1)[:, 1]

    # Avalia com o threshold dado
    valor_metrica = _avaliar_metrica_score(y, probs, threshold, metrica, k)

    return {
        'ratio': ratio,
        'threshold': threshold,
        'metrica': valor_metrica,
        'ap': average_precision_score(y, probs),
        'auc': roc_auc_score(y, probs),
        'n_amostras': len(df_sub),
        'n_positivos': int(y.sum())
    }


def otimizar_ratio_threshold(df, model_name: str, ratios=None, thresholds=None, metrica='f1',
                             random_state=42, k=100, n_jobs=-1, verbose=True,
                             coluna_alvo='aprovado'):
    """
    Otimiza simultaneamente a proporção de subamostragem e o threshold.

    Parâmetros:
    - ratios: lista de ratios a testar (ex: [5, 7, 10, 15, 20])
    - thresholds: lista de thresholds a testar (ex: [0.3, 0.4, 0.5, 0.6, 0.7])
    - metrica: métrica a maximizar ('f1', 'precision', 'recall', 'precision_at_k')
    - k: para precision_at_k

    Retorna:
    - melhor combinação (ratio, threshold)
    - DataFrame com todos os resultados
    """
    if ratios is None:
        ratios = [5, 7, 10, 15, 20]
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

    if verbose:
        print(f"\n{'='*60}")
        print(f"OTIMIZAÇÃO COMBINADA DE SUBAMOSTRAGEM E THRESHOLD")
        print(f"{'='*60}")
        print(f"  Ratios a testar: {ratios}")
        print(f"  Thresholds a testar: {thresholds}")
        print(f"  Métrica alvo: {metrica.upper()}")

    # Testa todas as combinações em paralelo
    combinacoes = list(product(ratios, thresholds))

    if verbose:
        print(f"  Total de combinações: {len(combinacoes)}")
        print(f"  (isso pode demorar... cada combinação treina um modelo)")

    resultados_paralelos = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(
        delayed(_avaliar_combinacao)(
            df, ratio, threshold, metrica=metrica,
            random_state=random_state, k=k,
            coluna_alvo=coluna_alvo
        )
        for ratio, threshold in combinacoes
    )

    df_resultados = pd.DataFrame(resultados_paralelos)

    # Encontra a melhor combinação
    melhor_idx = df_resultados['metrica'].idxmax()
    melhor_ratio = int(df_resultados.loc[melhor_idx, 'ratio'])
    melhor_threshold = float(df_resultados.loc[melhor_idx, 'threshold'])
    melhor_valor = float(df_resultados.loc[melhor_idx, 'metrica'])

    if verbose:
        print(f"\n  ✅ Melhor combinação: ratio={melhor_ratio}, threshold={melhor_threshold:.3f}")
        print(f"     {metrica} = {melhor_valor:.4f}")
        print(f"     N amostras: {df_resultados.loc[melhor_idx, 'n_amostras']}")

    return {
        'melhor_ratio': melhor_ratio,
        'melhor_threshold': melhor_threshold,
        'melhor_metrica': melhor_valor,
        'resultados_df': df_resultados
    }



# ============================================================
# DIAGNÓSTICO DO C
# ============================================================
def diagnosticar_calibracao_c(y_true, probs_pu, nome_modelo: str, probs_obs=None, c=None,
                              verbose=True, plotar=False):
    """
    Diagnostica por que o C da calibração de Elkan-Noto está baixo.

    Ajuda a decidir entre:
      - CASO A: C baixo porque existem muitos positivos escondidos
                (modelo reconhece bem os 149 rotulados)
      - CASO B: C baixo porque o modelo não reconhece os próprios positivos
                (precisa melhorar features/tuning)

    Retorna um dict com o resumo do diagnóstico.
    """
    y_true = np.asarray(y_true)
    probs_pu = np.asarray(probs_pu)
    if probs_obs is not None:
        probs_obs = np.asarray(probs_obs)

    mascara_pos = (y_true == 1)
    n_pos = mascara_pos.sum()
    n_total = len(y_true)

    probs_pos = probs_pu[mascara_pos]
    probs_neg = probs_pu[~mascara_pos]

    pct_abaixo_05 = 100 * (probs_pos < 0.5).sum() / n_pos
    pct_abaixo_03 = 100 * (probs_pos < 0.3).sum() / n_pos

    if verbose:
        print("\n" + "=" * 72)
        print("DIAGNÓSTICO DA CALIBRAÇÃO C")
        print("=" * 72)

        print(f"\n📊 Contexto:")
        print(f"   Positivos rotulados: {n_pos}")
        print(f"   Não-rotulados:       {(~mascara_pos).sum()}")
        print(f"   Taxa base observada: {100 * n_pos / n_total:.2f}%")

    if c is not None and verbose:
        print(f"\n🔧 Calibração:")
        print(f"   C estimado:                 {c:.4f}")
        print(f"   Positivos reais estimados:  {n_pos / c:.0f}")
        print(f"   Positivos escondidos estim.: {n_pos / c - n_pos:.0f}")

    if verbose:
        print(f"\n📈 Estatísticas prob_pu nos {n_pos} positivos:")
        print(f"   Média:    {probs_pos.mean():.4f}")
        print(f"   Mediana:  {np.median(probs_pos):.4f}")
        print(f"   Min:      {probs_pos.min():.4f}")
        print(f"   Max:      {probs_pos.max():.4f}")
        print(f"   < 0.5:    {pct_abaixo_05:.1f}%")
        print(f"   < 0.3:    {pct_abaixo_03:.1f}%")

        if probs_obs is not None:
            probs_pos_obs = probs_obs[mascara_pos]
            print(f"\n🔍 prob_obs (antes de calibrar) nos positivos:")
            print(f"   Média: {probs_pos_obs.mean():.4f}")

        print("\n" + "=" * 72)
        print("VEREDICTO")
        print("=" * 72)

        if pct_abaixo_05 > 30:
            print(f"🔴 CASO B: {pct_abaixo_05:.1f}% dos positivos têm prob_pu < 0.5.")
            print("   O modelo NÃO reconhece bem os próprios positivos.")
            print("   Ações: melhorar features, tuning conservador, coletar mais positivos.")
        elif pct_abaixo_05 > 10:
            print(f"🟡 CASO MISTO: {pct_abaixo_05:.1f}% dos positivos têm prob_pu < 0.5.")
            print("   Parte dos positivos não é bem reconhecida.")
            print("   Ações: investigar subgrupos, recalibrar C conservador, dar mais peso ao OCSVM.")
        else:
            print(f"🟢 CASO A: apenas {pct_abaixo_05:.1f}% dos positivos têm prob_pu < 0.5.")
            print("   O modelo reconhece bem os positivos; C baixo = muitos escondidos.")
            print("   Ações: confiar no ranking, usar Precision@K, validar top manualmente.")

    if plotar:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(probs_pos, bins=20, color='#2ecc71', edgecolor='black', alpha=0.8)
        axes[0].axvline(probs_pos.mean(), color='red', linestyle='--', lw=2,
                        label=f'Média = {probs_pos.mean():.3f}')
        axes[0].axvline(0.5, color='black', linestyle=':', lw=2, label='threshold = 0.5')
        axes[0].set_xlabel('prob_pu (calibrada)')
        axes[0].set_ylabel('Frequência')
        axes[0].set_title(f'Distribuição nos {n_pos} positivos')
        axes[0].legend()
        axes[0].set_xlim(0, 1)

        axes[1].hist(probs_neg, bins=50, color='gray', alpha=0.5,
                     label='Não-rotulados', density=True)
        axes[1].hist(probs_pos, bins=20, color='#2ecc71', alpha=0.8,
                     label='Positivos', density=True)
        axes[1].set_xlabel('prob_pu (calibrada)')
        axes[1].set_ylabel('Densidade')
        axes[1].set_title('Positivos vs não-rotulados')
        axes[1].legend()
        axes[1].set_xlim(0, 1)

        plt.tight_layout()
        plt.savefig(CHARTS_PATH + f'diagnostico_c_{nome_modelo}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    return {
        'pct_positivos_abaixo_05': float(pct_abaixo_05),
        'pct_positivos_abaixo_03': float(pct_abaixo_03),
        'media_prob_positivos': float(probs_pos.mean()),
    }


# ============================================================
# MÉTRICAS
# ============================================================
def _calcular_metricas(modelo, X, y, probs_obs, probs_calibradas, c,
                       nome_modelo, features_treino, threshold=None, percentil=None):
    """
    Calcula métricas completas do modelo final, incluindo Precision@K.
    Adiciona os rótulos (y_true) e probs_obs para testes de significância.
    """
    if threshold is None:
        threshold = float(np.percentile(probs_calibradas, 90))

    pred_bin = (probs_calibradas >= threshold).astype(int)

    try:
        importancias = dict(sorted(
            dict(zip(features_treino, modelo.feature_importances_.tolist())).items(),
            key=lambda x: x[1], reverse=True
        ))
    except AttributeError:
        importancias = {}

    # Precision@K: proporção de positivos entre os K maiores scores
    k_precision = min(100, max(10, int(0.1 * len(y))))
    idx_top = np.argsort(probs_calibradas)[-k_precision:]
    precision_at_k = float(y[idx_top].mean()) if len(y) > 0 else 0.0

    metricas = {
        'modelo': nome_modelo,
        'timestamp': datetime.now().isoformat(),
        'n_amostras': int(len(y)),
        'n_positivos': int(y.sum()),
        'n_nao_confirmados': int((y == 0).sum()),

        'c_calibracao': float(c),
        'auc_roc': float(roc_auc_score(y, probs_obs)),
        'average_precision': float(average_precision_score(y, probs_calibradas)),
        'precision': float(precision_score(y, pred_bin, zero_division=0)),
        'recall': float(recall_score(y, pred_bin, zero_division=0)),
        'f1_score': float(f1_score(y, pred_bin, zero_division=0)),
        'threshold': float(threshold),
        'percentil': percentil,  # NOVO
        'precision_at_k': precision_at_k,

        'feature_importance': importancias,

        # Arrays para testes de significância na promoção de release
        'y_true': y.tolist(),
        'probs_obs': probs_obs.tolist(),
    }
    return metricas


# ============================================================
# PLOTAGEM
# ============================================================
def _plotar_metricas(metricas, y, probs_obs, probs_calibradas, nome_modelo,
                     pasta_graficos,
                     verbose=True, exibir=False, salvar=True):
    """
    Gera gráficos das métricas do modelo.
    """
    caminhos_salvos = []

    pasta_graficos = CHARTS_PATH + pasta_graficos

    if salvar:
        os.makedirs(pasta_graficos, exist_ok=True)

    # ─────────────────────────────────────────
    # (A) Gráfico principal 2x2
    # ─────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].hist(probs_calibradas[y == 1], bins=30, alpha=0.7,
                    label='Aprovados', color='green', density=True)
    axes[0, 0].hist(probs_calibradas[y == 0], bins=30, alpha=0.5,
                    label='Não confirmados', color='red', density=True)
    axes[0, 0].set_xlabel('Probabilidade calibrada')
    axes[0, 0].set_ylabel('Densidade')
    axes[0, 0].set_title('Distribuição das probabilidades')
    axes[0, 0].legend()

    fpr, tpr, _ = roc_curve(y, probs_obs)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2)
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0, 1].set_xlabel('FPR')
    axes[0, 1].set_ylabel('TPR')
    axes[0, 1].set_title(f"ROC (AUC = {metricas['auc_roc']:.4f})")

    prec, rec, _ = precision_recall_curve(y, probs_calibradas)
    axes[1, 0].plot(rec, prec, color='purple', lw=2)
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title(f"P-R (AP = {metricas['average_precision']:.4f})")

    imp = metricas['feature_importance']
    if imp:
        top = dict(list(imp.items())[:15])
        axes[1, 1].barh(list(top.keys())[::-1], list(top.values())[::-1], color='steelblue')
        axes[1, 1].set_title('Top 15 features')
    else:
        axes[1, 1].text(0.5, 0.5, 'N/D', ha='center', va='center')
        axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])

    plt.tight_layout()

    if salvar:
        try:
            caminho = os.path.join(pasta_graficos, f'metricas_principais_{nome_modelo}.png')
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
            caminhos_salvos.append(caminho)
            if verbose:
                print(f"  → Gráfico salvo: {caminho}")
        except Exception as e:
            if verbose:
                print(f"  ⚠ Erro ao salvar gráfico principal: {e}")

    if exibir:
        plt.show()

    plt.close(fig)

    # ─────────────────────────────────────────
    # (B) Curva de calibração
    # ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 11)
    digitized = np.clip(np.digitize(probs_calibradas, bins) - 1, 0, len(bins) - 2)
    frac_pos = [y[digitized == i].mean() if (digitized == i).sum() > 0 else np.nan
                for i in range(len(bins) - 1)]
    ax.plot(bins[:-1] + 0.05, frac_pos, 'o-', color='blue')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('Probabilidade prevista')
    ax.set_ylabel('Fração de positivos real')
    ax.set_title('Curva de calibração')
    plt.tight_layout()

    if salvar:
        try:
            caminho = os.path.join(pasta_graficos, f'curva_calibracao_{nome_modelo}.png')
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
            caminhos_salvos.append(caminho)
            if verbose:
                print(f"  → Gráfico salvo: {caminho}")
        except Exception as e:
            if verbose:
                print(f"  ⚠ Erro ao salvar curva de calibração: {e}")

    if exibir:
        plt.show()

    plt.close(fig)

    return caminhos_salvos


# ============================================================
# TREINAMENTO COM SELECAO AUTOMATICA DE MODELO (+ PSO + PARALELISMO)
# ============================================================
def treinar_modelo(df, caminho_salvar='modelo_aprovacao_medicina.pkl',
                   verbose=True, plotar_metricas=True, salvar_metricas=True,
                   exibir_graficos=True, use_sample_weight=False,
                   pesos_disciplinas=None, k_ultimas: int = None,
                   usar_pso=False, modelos_pso=None,
                   n_particulas=8, iteracoes_pso=10,
                   otimizar_ocsvm=False,
                   n_jobs=-1, n_jobs_pso=-1,
                   cv_splits_pso=3, cv_splits_final=5,
                   otimizar_threshold_do_modelo=False,  # NOVO
                   metrica_otimizacao='f1',             # NOVO
                   threshold_especifico=None,           # NOVO
                   percentil_especifico=None):          # NOVO
    """
    Treina o modelo PU + One-Class SVM, testando automaticamente
    HistGradientBoosting, RandomForest e XGBoost, e escolhendo o melhor.

    Parâmetros de PSO:
    - usar_pso: ativa a otimização dos hiperparâmetros com PSO
    - modelos_pso: lista de modelos a otimizar (ex: ['xgboost'])
    - n_particulas: número de partículas do enxame
    - iteracoes_pso: número de iterações do PSO
    - otimizar_ocsvm: se True, otimiza também o One-Class SVM

    Parâmetros de paralelismo:
    - n_jobs: paralelismo na avaliação dos modelos candidatos (-1 = todos os cores)
    - n_jobs_pso: paralelismo na avaliação das partículas do PSO (-1 = todos os cores)
    - cv_splits_pso: folds usados DENTRO do PSO (menos folds = mais rápido)
    - cv_splits_final: folds usados na avaliação final (mais folds = mais robusto)

    NOVOS Parâmetros:
    - otimizar_threshold_do_modelo: se True, otimiza threshold e percentil
    - metrica_otimizacao: métrica para otimizar ('f1', 'precision', 'recall', 'precision_at_k')
    - threshold_especifico: se definido, usa este threshold fixo
    - percentil_especifico: se definido, usa este percentil fixo

    Retorna:
    - (artefatos, metricas)
    """
    colunas_notas = [c for c in df.columns if c != 'aprovado']
    y = df['aprovado'].values

    if verbose:
        print(f"Treinando com {df.shape[0]} alunos ({y.sum()} positivos)")

    features = criar_features(df, colunas_notas, pesos_disciplinas=pesos_disciplinas, k_ultimas=k_ultimas)
    X = features.copy()

    imputer = SimpleImputer(strategy='median')
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

    # CV mais leve para o PSO (rápido) e mais robusto para avaliação final
    cv_pso = StratifiedKFold(n_splits=cv_splits_pso, shuffle=True, random_state=42)
    cv_final = StratifiedKFold(n_splits=cv_splits_final, shuffle=True, random_state=42)

    # === OTIMIZAÇÃO COM PSO ===
    params_otimizados = {}
    historicos_pso = {}
    if usar_pso:
        modelos_a_otimizar = modelos_pso or ['histgradientboosting', 'randomforest', 'xgboost']
        for nome in modelos_a_otimizar:
            try:
                melhor_pos, melhor_ap, historico = otimizar_modelo_pso(
                    nome, X_imp, y, cv=cv_pso,
                    n_particulas=n_particulas,
                    iteracoes=iteracoes_pso,
                    verbose=verbose,
                    n_jobs_pso=n_jobs_pso,
                    plotar_evolucao=True
                )
                params_otimizados[nome] = melhor_pos
                historicos_pso[nome] = historico
            except Exception as e:
                if verbose:
                    print(f"⚠ PSO falhou para {nome}: {e}")

    # === ESCOLHER MELHOR MODELO (avaliação final em paralelo) ===
    ranking = _avaliar_candidatos(X_imp, y, cv_final, verbose=verbose,
                                  params_otimizados=params_otimizados,
                                  n_jobs=n_jobs)
    melhor = ranking[0]

    nome_modelo = melhor['nome']
    probs_obs = melhor['probs']

    if verbose:
        print(f"\nTreinando modelo final: {nome_modelo}")

    # Treina o melhor no dataset completo
    modelo = melhor['modelo']
    if nome_modelo in ['xgboost', 'histgradientboosting'] and use_sample_weight:
        sample_weight = _calcular_sample_weight(df, features, PESOS_DISCIPLINAS)
        modelo.fit(X_imp, y, sample_weight=sample_weight)
    else:
        modelo.fit(X_imp, y)

    # Calibração Elkan-Noto
    c = probs_obs[y == 1].mean()
    probs_calibradas = np.clip(probs_obs / c, 0.0, 1.0)
    probs_pu = probs_calibradas

    # ─────────────────────────────────────────────────────────────
    # DIAGNÓSTICO DO C (executar aqui, antes do One-Class SVM)
    # ─────────────────────────────────────────────────────────────
    try:
        diagnostico_c = diagnosticar_calibracao_c(
            y, probs_pu, nome_modelo,  # <-- nome_modelo adicionado aqui
            probs_obs=probs_obs, c=c,
            verbose=verbose, plotar=False
        )
    except Exception as e:
        diagnostico_c = None
        if verbose:
            print(f"⚠ Diagnóstico do C falhou: {e}")

    # ─────────────────────────────────────────────────────────────

    # One-Class SVM
    positivos = X_imp[y == 1]
    scaler = StandardScaler()

    if otimizar_ocsvm:
        try:
            melhor_pos_ocsvm = otimizar_ocsvm_pso(
                positivos.values, X_imp[y == 0].values,
                n_particulas=n_particulas,
                iteracoes=iteracoes_pso,
                verbose=verbose
            )
            ocsvm = _criar_modelo_particula('ocsvm', melhor_pos_ocsvm)
        except Exception as e:
            if verbose:
                print(f"⚠ PSO OCSVM falhou, usando default: {e}")
            ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
    else:
        ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)

    ocsvm.fit(scaler.fit_transform(positivos))

    score_oneclass_treino = ocsvm.decision_function(scaler.transform(X_imp))
    scaler_score_min = score_oneclass_treino.min()
    scaler_score_max = score_oneclass_treino.max()

    # DataFrame de resultado
    df_resultado = df.copy()
    df_resultado['prob_pu'] = probs_calibradas
    df_resultado['prob_oneclass'] = np.clip(
        (score_oneclass_treino - scaler_score_min) / (scaler_score_max - scaler_score_min + 1e-9),
        0.0, 1.0
    )
    df_resultado['score_final'] = 0.7 * df_resultado['prob_pu'] + 0.3 * df_resultado['prob_oneclass']

    # ─────────────────────────────────────────────────────────────
    # OTIMIZAÇÃO DE THRESHOLD (NOVO)
    # ─────────────────────────────────────────────────────────────
    threshold_final = None
    percentil_final = None
    resultados_otimizacao = None

    if threshold_especifico is not None:
        threshold_final = float(threshold_especifico)
        if verbose:
            print(f"\n🎯 Usando threshold fixo: {threshold_final}")
    elif percentil_especifico is not None:
        percentil_final = int(percentil_especifico)
        threshold_final = float(np.percentile(probs_calibradas, percentil_final))
        if verbose:
            print(f"\n🎯 Usando percentil fixo: {percentil_final}% (threshold={threshold_final:.4f})")
    elif otimizar_threshold_do_modelo:
        try:
            resultados_otimizacao = otimizar_threshold_e_percentil(
                y, probs_calibradas, metrica=metrica_otimizacao,
                salvar_graficos=True, verbose=verbose,
                nome_modelo=nome_modelo
            )

            # Usa a recomendação
            if resultados_otimizacao['recomendacao'] == 'percentil':
                pct_info = resultados_otimizacao['percentil_otimo']
                threshold_final = pct_info['threshold']
                percentil_final = pct_info['percentil']
            else:
                threshold_final = resultados_otimizacao['threshold_otimo']['valor']
                percentil_final = None
        except Exception as e:
            if verbose:
                print(f"⚠ Otimização de threshold falhou: {e}")
            threshold_final = float(np.percentile(probs_calibradas, 90))
    else:
        # Default: percentil 90 (comportamento original)
        threshold_final = float(np.percentile(probs_calibradas, 90))
        percentil_final = 90
    # ─────────────────────────────────────────────────────────────

    # === MÉTRICAS ===
    metricas = _calcular_metricas(
        modelo, X_imp, y, probs_obs, probs_calibradas, c,
        nome_modelo, X.columns.tolist(),
        threshold=threshold_final,
        percentil=percentil_final
    )

    # Adiciona ranking dos candidatos às métricas
    metricas['ranking_candidatos'] = [
        {'nome': r['nome'], 'ap': round(r['ap'], 4), 'auc': round(r['auc'], 4),
         'f1': round(r['f1'], 4), 'score': round(r['score'], 4)}
        for r in ranking
    ]

    # Adiciona informações do PSO às métricas
    metricas['usar_pso'] = usar_pso
    if params_otimizados:
        metricas['params_otimizados'] = {
            k: [round(float(v), 4) for v in vec]
            for k, vec in params_otimizados.items()
        }
    if historicos_pso:
        metricas['historicos_pso'] = {
            k: [round(float(x), 4) for x in v]
            for k, v in historicos_pso.items()
        }

    if diagnostico_c is not None:
        metricas['diagnostico_c'] = diagnostico_c

    # Adiciona resultados da otimização de threshold (se houver)
    if resultados_otimizacao is not None:
        metricas['otimizacao_threshold'] = resultados_otimizacao

    if verbose:
        print(f"\nMétricas do modelo final ({nome_modelo}):")
        print(f"  AUC-ROC:           {metricas['auc_roc']:.4f}")
        print(f"  Average Precision: {metricas['average_precision']:.4f}")
        print(f"  Precision:         {metricas['precision']:.4f}")
        print(f"  Recall:            {metricas['recall']:.4f}")
        print(f"  F1-Score:          {metricas['f1_score']:.4f}")
        print(f"  Precision@K:       {metricas['precision_at_k']:.4f}")
        print(f"  C (calibração):    {metricas['c_calibracao']:.4f}")
        print(f"  Threshold:         {metricas['threshold']:.4f}")
        if metricas.get('percentil') is not None:
            print(f"  Percentil:         {metricas['percentil']}%")

    # === PLOTAGEM ===
    if plotar_metricas:
        pasta_graficos = caminho_salvar.replace('.pkl', '_graficos')
        if verbose:
            print(f"\nPlotando métricas em: {pasta_graficos}")
        _plotar_metricas(
            metricas, y, probs_obs, probs_calibradas,
            nome_modelo=nome_modelo,
            pasta_graficos=pasta_graficos,
            verbose=verbose,
            exibir=exibir_graficos,
            salvar=True
        )

    # === PERSISTÊNCIA ===
    artefatos = {
        'modelo': modelo,
        'nome_modelo': nome_modelo,
        'imputer': imputer,
        'scaler': scaler,
        'ocsvm': ocsvm,
        'c': c,
        'colunas_notas': colunas_notas,
        'scaler_score_min': scaler_score_min,
        'scaler_score_max': scaler_score_max,
        'features_treino': X.columns.tolist(),
        'metricas': metricas,
        'k_ultimas': k_ultimas,
        'pesos_disciplinas': pesos_disciplinas,
        'threshold': threshold_final,      # NOVO: salva o threshold
        'percentil': percentil_final       # NOVO: salva o percentil
    }

    if salvar_metricas:
        caminho_json = MODELS_ROOT_PATH + caminho_salvar.replace('.pkl', '_metricas.json')
        metricas_para_json = dict(metricas)
        # Remove arrays grandes do JSON (eles ficam no .pkl)
        metricas_para_json.pop('y_true', None)
        metricas_para_json.pop('probs_obs', None)
        metricas_para_json['feature_importance'] = dict(
            list(metricas['feature_importance'].items())[:30]
        )
        with open(caminho_json, 'w', encoding='utf-8') as f:
            json.dump(metricas_para_json, f, indent=2, ensure_ascii=False)
        artefatos['metricas_json'] = caminho_json
        if verbose:
            print(f"Métricas salvas em: {caminho_json}")

    joblib.dump(artefatos, MODELS_ROOT_PATH + caminho_salvar)
    if verbose:
        print(f"Modelo salvo em: {MODELS_ROOT_PATH}{caminho_salvar}")

    return artefatos, metricas


# ============================================================
# PREVISAO
# ============================================================
def prever(df_alunos, caminho_modelo='modelo_aprovacao_medicina.pkl',
           retornar_features=False, threshold=None, percentil=None):
    """
    Preve scores para 1 ou mais alunos a partir de linhas do CSV original.

    threshold: se None, usa o salvo no modelo.
    percentil: se definido, calcula o threshold como o percentil das probs.
    """
    artefatos = joblib.load(caminho_modelo)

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
        if col not in df_alunos.columns:
            df_alunos[col] = -1.0

    features = criar_features(df_alunos[colunas_notas], colunas_notas, pesos_disciplinas=pesos_disciplinas, k_ultimas=k_ultimas)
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
    }, index=df_alunos.index)

    if retornar_features:
        return resultado, features
    return resultado


# ============================================================
# CARREGAR MÉTRICAS
# ============================================================
def carregar_metricas(caminho_modelo='modelo_aprovacao_medicina.pkl'):
    """
    Recupera as métricas de um modelo salvo.

    Aceita um caminho absoluto ou apenas o nome do arquivo
    (nesse caso assume o diretório MODELS_ROOT_PATH).
    """
    # Normaliza o caminho: relativo -> MODELS_ROOT_PATH
    if not os.path.isabs(caminho_modelo):
        caminho_modelo = os.path.join(MODELS_ROOT_PATH, caminho_modelo)
    caminho_modelo = os.path.normpath(caminho_modelo)

    # 1ª tentativa: métricas embutidas no .pkl (mantém y_true/probs_obs)
    if os.path.exists(caminho_modelo):
        try:
            artefatos = joblib.load(caminho_modelo)
            if isinstance(artefatos, dict) and artefatos.get('metricas') is not None:
                return artefatos['metricas']
        except Exception:
            pass  # cai no fallback do JSON

    # 2ª tentativa: arquivo *_metricas.json ao lado do modelo
    caminho_json = caminho_modelo.replace('.pkl', '_metricas.json')
    if os.path.exists(caminho_json):
        with open(caminho_json, 'r', encoding='utf-8') as f:
            return json.load(f)

    return None


# ============================================================
# VALIDAÇÃO DE RELEASE (MELHORADA)
# ============================================================
def _teste_significancia_pareado(probs_novo, probs_antigo, y, n_bootstraps=1000, random_state=42):
    """
    Testa se a melhoria no AP do modelo novo é estatisticamente significativa
    em relação ao modelo antigo, usando bootstrap pareado.

    Retorna:
    - melhoria_media: melhoria média do AP
    - p_valor: proporção de bootstraps onde o novo não foi melhor
    - ic_inferior: limite inferior do IC 95% da melhoria
    """
    rng = np.random.RandomState(random_state)
    n = len(y)

    diferencas = []
    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        ap_novo = average_precision_score(y[idx], probs_novo[idx])
        ap_antigo = average_precision_score(y[idx], probs_antigo[idx])
        diferencas.append(ap_novo - ap_antigo)

    diferencas = np.array(diferencas)
    melhoria_media = float(np.mean(diferencas))
    ic_inferior = float(np.percentile(diferencas, 2.5))
    p_valor = float(np.mean(diferencas <= 0))  # P(novo não melhorar)

    return melhoria_media, p_valor, ic_inferior


def _estabilidade_features(imp_novo, imp_antigo, top_k=15):
    """
    Calcula a correlação de Spearman entre os rankings de features
    dos dois modelos. Retorna um valor entre -1 e 1.
    """
    features_comuns = set(imp_novo.keys()) & set(imp_antigo.keys())

    if len(features_comuns) < 5:
        return 0.0  # poucas features em comum → instável

    ranking_novo = np.array([imp_novo.get(f, 0) for f in features_comuns])
    ranking_antigo = np.array([imp_antigo.get(f, 0) for f in features_comuns])

    corr, _ = stats.spearmanr(ranking_novo, ranking_antigo)
    return float(corr)


def _precision_at_k(y_true, probs, k=100):
    """
    Precision@K: dos K alunos com maior score, quantos são realmente positivos.
    """
    k = min(k, len(y_true))
    idx_top = np.argsort(probs)[-k:]
    return float(y_true[idx_top].mean())


def _score_qualidade(metricas):
    """
    Score combinado com peso maior para AP e adicionando Precision@K.
    """
    ap = metricas.get('average_precision', 0) or 0
    auc = metricas.get('auc_roc', 0) or 0
    f1 = metricas.get('f1_score', 0) or 0
    p_at_k = metricas.get('precision_at_k', 0) or 0

    # AP e Precision@K são mais importantes no cenário PU
    return 0.35 * ap + 0.25 * auc + 0.15 * f1 + 0.25 * p_at_k


def comparar_metricas(metricas_novas, metricas_anteriores,
                      probs_novo=None, probs_antigo=None):
    """
    Compara métricas entre dois modelos, incluindo teste de significância
    estatística se as probabilidades OOF forem fornecidas.
    """
    chaves = ['auc_roc', 'average_precision', 'f1_score', 'precision', 'recall', 'precision_at_k']
    comparacao = {}

    for chave in chaves:
        ant = metricas_anteriores.get(chave, 0) or 0
        nov = metricas_novas.get(chave, 0) or 0
        comparacao[chave] = {
            'anterior': round(ant, 4),
            'nova': round(nov, 4),
            'variacao': round(nov - ant, 4),
        }

    # Teste de significância estatística
    if probs_novo is not None and probs_antigo is not None:
        y_true = np.array(metricas_novas.get('y_true', metricas_anteriores.get('y_true', [])))
        if len(y_true) > 0:
            melhoria_media, p_valor, ic_inferior = _teste_significancia_pareado(
                probs_novo, probs_antigo, y_true
            )
            comparacao['significancia'] = {
                'melhoria_media_ap': round(melhoria_media, 4),
                'p_valor': round(p_valor, 4),
                'ic_95_inferior': round(ic_inferior, 4)
            }

    # Estabilidade das features
    imp_novo = metricas_novas.get('feature_importance')
    imp_antigo = metricas_anteriores.get('feature_importance')
    if imp_novo is not None and imp_antigo is not None:
        comparacao['estabilidade_features'] = round(
            _estabilidade_features(imp_novo, imp_antigo), 4
        )

    score_ant = _score_qualidade(metricas_anteriores)
    score_nov = _score_qualidade(metricas_novas)
    comparacao['score_qualidade'] = {
        'anterior': round(score_ant, 4),
        'nova': round(score_nov, 4),
        'variacao': round(score_nov - score_ant, 4),
    }

    # Compara thresholds (NOVO)
    threshold_ant = metricas_anteriores.get('threshold', None)
    threshold_nov = metricas_novas.get('threshold', None)
    if threshold_ant is not None and threshold_nov is not None:
        comparacao['threshold'] = {
            'anterior': round(threshold_ant, 4),
            'nova': round(threshold_nov, 4),
            'variacao': round(threshold_nov - threshold_ant, 4),
        }
        comparacao['percentil'] = {
            'anterior': metricas_anteriores.get('percentil', None),
            'nova': metricas_novas.get('percentil', None),
        }

    return comparacao


def promover_release(caminho_modelo_novo, caminho_modelo_atual=None,
                     pasta_releases=f'{MODELS_ROOT_PATH}releases', min_melhoria=0.005,
                     min_melhoria_absoluta=0.01, p_valor_max=0.05,
                     min_estabilidade_features=0.5, requer_significancia=True,
                     verbose=True):
    """
    Compara modelo novo com release atual e decide se promove.
    """
    # FIX: aceita nome simples ou caminho absoluto
    if not os.path.isabs(caminho_modelo_novo):
        caminho_modelo_novo = os.path.join(caminho_modelo_novo)
    caminho_modelo_novo = os.path.normpath(caminho_modelo_novo)

    # FIX: não concatena MODELS_ROOT_PATH manualmente
    metricas_novas = carregar_metricas(caminho_modelo_novo)
    if metricas_novas is None:
        raise ValueError(f"Não foi possível carregar métricas de {caminho_modelo_novo}")

    os.makedirs(pasta_releases, exist_ok=True)
    releases_existentes = [f for f in os.listdir(pasta_releases) if f.endswith(caminho_modelo_novo)]
    proxima_versao = len(releases_existentes) + 1

    # Primeiro release: promove automaticamente, mas com alerta
    if caminho_modelo_atual is None and proxima_versao == 1:
        destino_pkl = os.path.join(pasta_releases, f"v1_{os.path.basename(caminho_modelo_novo)}")
        shutil.copy2(MODELS_ROOT_PATH + caminho_modelo_novo, destino_pkl)
        json_novo = caminho_modelo_novo.replace('.pkl', '_metricas.json')
        if os.path.exists(json_novo):
            shutil.copy2(json_novo, destino_pkl.replace('.pkl', '_metricas.json'))
        if verbose:
            print(f"✓ Primeiro release criado: v1 (sem baseline para comparação)")
        return {'promovido': True, 'versao': 'v1', 'comparacao': None,
                'motivo': 'Primeiro release'}

    # Encontra release atual se não especificado
    if caminho_modelo_atual is None and proxima_versao > 1:
        releases_ordenados = sorted(
            releases_existentes,
            key=lambda f: int(f.split('_')[0][1:])
        )
        caminho_modelo_atual = os.path.join(pasta_releases, releases_ordenados[-1])

    if caminho_modelo_atual is None or not os.path.exists(caminho_modelo_atual):
        metricas_anteriores = None
    else:
        metricas_anteriores = carregar_metricas(caminho_modelo_atual)

    # Sem release anterior: promove, mas alerta
    if metricas_anteriores is None:
        destino_pkl = os.path.join(pasta_releases, f"v{proxima_versao}_{os.path.basename(caminho_modelo_novo)}")
        shutil.copy2(caminho_modelo_novo, destino_pkl)
        if verbose:
            print(f"✓ Release v{proxima_versao} criado — sem release anterior")
        return {'promovido': True, 'versao': f'v{proxima_versao}', 'comparacao': None,
                'motivo': 'Sem release anterior'}

    # Extrai probabilidades para teste de significância
    probs_novo = np.array(metricas_novas.get('probs_obs', [])) if 'probs_obs' in metricas_novas else None
    probs_antigo = np.array(metricas_anteriores.get('probs_obs', [])) if 'probs_obs' in metricas_anteriores else None

    # Compara métricas
    comparacao = comparar_metricas(
        metricas_novas, metricas_anteriores,
        probs_novo=probs_novo, probs_antigo=probs_antigo
    )
    variacao_score = comparacao['score_qualidade']['variacao']

    motivos_rejeicao = []

    if variacao_score < min_melhoria_absoluta:
        motivos_rejeicao.append(
            f"Melhoria de score ({variacao_score:+.4f}) abaixo do mínimo "
            f"absoluto ({min_melhoria_absoluta:.4f})"
        )

    if requer_significancia and 'significancia' in comparacao:
        sig = comparacao['significancia']
        if sig['p_valor'] >= p_valor_max:
            motivos_rejeicao.append(
                f"Melhoria não significativa (p={sig['p_valor']:.4f} >= {p_valor_max:.4f})"
            )
        if sig['ic_95_inferior'] <= 0:
            motivos_rejeicao.append(
                f"IC 95% da melhoria inclui zero ({sig['ic_95_inferior']:+.4f})"
            )

    if 'estabilidade_features' in comparacao:
        if comparacao['estabilidade_features'] < min_estabilidade_features:
            motivos_rejeicao.append(
                f"Estabilidade de features baixa "
                f"({comparacao['estabilidade_features']:.4f} < {min_estabilidade_features:.4f})"
            )

    ap_var = comparacao.get('average_precision', {}).get('variacao', 0)
    auc_var = comparacao.get('auc_roc', {}).get('variacao', 0)

    if ap_var < -0.02:
        motivos_rejeicao.append(f"AP caiu significativamente ({ap_var:+.4f})")
    if auc_var < -0.03:
        motivos_rejeicao.append(f"AUC caiu significativamente ({auc_var:+.4f})")

    if variacao_score < min_melhoria:
        motivos_rejeicao.append(
            f"Melhoria ({variacao_score:+.4f}) abaixo do threshold relativo ({min_melhoria:.4f})"
        )

    if motivos_rejeicao:
        if verbose:
            print(f"✗ Modelo NÃO promovido.")
            print(f"  Score: {comparacao['score_qualidade']['anterior']:.4f} → "
                  f"{comparacao['score_qualidade']['nova']:.4f} ({variacao_score:+.4f})")
            print("  Motivos:")
            for motivo in motivos_rejeicao:
                print(f"    - {motivo}")
        return {'promovido': False, 'versao': None,
                'comparacao': comparacao, 'motivo': motivos_rejeicao}

    # Promoção aprovada
    destino_pkl = os.path.join(pasta_releases, f"v{proxima_versao}_{os.path.basename(caminho_modelo_novo)}")
    shutil.copy2(caminho_modelo_novo, destino_pkl)
    json_novo = caminho_modelo_novo.replace('.pkl', '_metricas.json')
    if os.path.exists(json_novo):
        shutil.copy2(json_novo, destino_pkl.replace('.pkl', '_metricas.json'))

    if verbose:
        print(f"✓ Modelo PROMOVIDO como v{proxima_versao}!")
        print(f"  Score: {comparacao['score_qualidade']['anterior']:.4f} → "
              f"{comparacao['score_qualidade']['nova']:.4f} (+{variacao_score:.4f})")
        if 'significancia' in comparacao:
            sig = comparacao['significancia']
            print(f"  Melhoria AP: {sig['melhoria_media_ap']:+.4f} "
                  f"(p={sig['p_valor']:.4f}, IC95%={sig['ic_95_inferior']:+.4f})")
        if 'estabilidade_features' in comparacao:
            print(f"  Estabilidade features: {comparacao['estabilidade_features']:.4f}")
        if 'threshold' in comparacao:
            print(f"  Threshold: {comparacao['threshold']['anterior']:.4f} → "
                  f"{comparacao['threshold']['nova']:.4f}")

    return {'promovido': True, 'versao': f'v{proxima_versao}',
            'comparacao': comparacao, 'motivo': 'Métricas melhores e significativas'}


# ============================================================
# HISTÓRICO
# ============================================================
def registrar_historico(metricas, anos_ensino, caminho_historico=f'{MODELS_ROOT_PATH}historico_metricas'):
    """Acumula métricas de cada treinamento em arquivo JSON."""
    registro = {k: v for k, v in metricas.items() if k not in ['feature_importance', 'y_true', 'probs_obs']}
    registro['feature_importance'] = dict(list(metricas['feature_importance'].items())[:10])
    caminho_historico += f'_{anos_ensino}.json'
    if os.path.exists(caminho_historico):
        with open(caminho_historico, 'r', encoding='utf-8') as f:
            historico = json.load(f)
    else:
        historico = []

    historico.append(registro)

    with open(caminho_historico, 'w', encoding='utf-8') as f:
        json.dump(historico, f, indent=2, ensure_ascii=False)


def train_model(df: pd.DataFrame, pso_particles:int = 20, pso_iterations:int = 100):
    # ============================================================
    # EXECUÇÃO (exemplo de uso) 1º ano
    # ============================================================
    #%matplotlib
    #inline

    register_processing: RegisterProcessingTime = RegisterProcessingTime()
    register_processing.register_starting()

    # 1. Carregar dados
    #df = pd.read_csv('Dados_Tratados_20261121_1435_1ano.csv', sep=';', low_memory=False)

    anos_letivos = extract_academic_years(df)
    print(f'anos letivos = {anos_letivos}')
    anos_ensino = academic_years_to_string_sufix(anos_letivos)
    print(f'anos_ensino = {anos_ensino}')

    nome_modelo = f'modelo_aprovacao_medicina_{anos_ensino}'


    print("=" * 60)
    print("ANÁLISE DO DATASET ORIGINAL")
    print("=" * 60)
    print(f"Total de alunos: {len(df)}")
    print(f"Aprovados: {df['aprovado'].sum()}")
    print(f"Não-aprovados: {(df['aprovado'] == 0).sum()}")

    # 2. OPCIONAL: otimizar ratio e threshold ANTES do treino final
    # ⚠️ Isso treina vários modelos e pode demorar muito!
    # Descomente apenas se quiser testar vários ratios/thresholds
    # """
    print("\n" + "=" * 60)
    print("OTIMIZAÇÃO COMBINADA DE RATIO E THRESHOLD")
    print("=" * 60)
    resultado_otimizacao = otimizar_ratio_threshold(
        df,
        model_name=f'{nome_modelo}.pkl',
        ratios=[5, 7, 10, 15, 20],
        thresholds=[0.3, 0.4, 0.5, 0.6, 0.7],
        metrica='f1',
        n_jobs=3,  # paraleliza os treinos (cUIDADO com RAM)
        verbose=True
    )
    melhor_ratio: int = resultado_otimizacao['melhor_ratio']

    # 3. Subamostragem (definida manualmente ou do passo 2)
    print("\n" + "=" * 60)
    print("SUBAMOSTRAGEM")
    print("=" * 60)
    #df_sub = subamostrar_por_proporcao(df, ratio=10, random_state=42)
    df_sub = subamostrar_por_proporcao(df, ratio=melhor_ratio, random_state=42)
    print(f"Aprovados: {df_sub['aprovado'].sum()}")
    print(f"Não-aprovados: {(df_sub['aprovado'] == 0).sum()}")

    # 4. Treinar com otimização de threshold
    print("\n" + "=" * 60)
    print("TREINAMENTO")
    print("=" * 60)
    artefatos, metricas = treinar_modelo(
        df_sub,
        caminho_salvar=f'{nome_modelo}.pkl',
        plotar_metricas=True,
        exibir_graficos=False,
        salvar_metricas=True,
        use_sample_weight=True,

        # PSO
        usar_pso=True,
        modelos_pso=['xgboost'],
        n_particulas=pso_particles,
        iteracoes_pso=pso_iterations,
        otimizar_ocsvm=True,

        # Paralelismo
        n_jobs=-1,
        n_jobs_pso=-1,
        cv_splits_pso=3,
        cv_splits_final=5,

        # OTIMIZAÇÃO DE THRESHOLD (NOVO)
        # Escolha UMA opção:
        otimizar_threshold_do_modelo=True,  # Opção 1: otimiza automaticamente
        # metrica_otimizacao='f1',             # métrica a otimizar
        # threshold_especifico=0.5,           # Opção 2: threshold fixo
        # percentil_especifico=90,            # Opção 3: percentil fixo
    )

    print(f"\nModelo escolhido: {metricas['modelo']}")
    print(f"Threshold: {metricas['threshold']:.4f}")
    print(f"Percentil: {metricas.get('percentil', 'N/A')}")
    print(f"Ranking: {metricas['ranking_candidatos']}")

    # 5. Registrar histórico e promover release
    registrar_historico(metricas, anos_ensino)
    resultado = promover_release(
        f'{nome_modelo}.pkl',
        min_melhoria=0.005,
        min_melhoria_absoluta=0.01,
        p_valor_max=0.05,
        min_estabilidade_features=0.6,
        requer_significancia=True
    )
    print(resultado)

    register_processing.register_finished()


def train_batch(filenames: List[str], pso_particles:int = 20, pso_iterations:int = 100):
    register_processing: RegisterProcessingTime = RegisterProcessingTime(label='Treinamento em batch iniciado')
    register_processing.register_starting()

    for filename in filenames:
        df = pd.read_csv(f'{DATASET_PATH}{filename}', sep=';', low_memory=False, encoding='cp1252')
        print(f'filename = {filename}')
        train_model(df, pso_particles=pso_particles, pso_iterations=pso_iterations)

    register_processing.register_finished(label1='Treinamento Batch concluído em', label2='Tempo total do treinamento em bach')


def list_models() -> List[str]:
    """
    Lista os modelos salvos no diretório MODELS_ROOT_PATH.
    """
    modelos = []
    for f in os.listdir(f'{MODELS_ROOT_PATH}'):
        if f.endswith('.pkl') and not f.endswith('_metricas.pkl'):
            modelos.append(f)
    return sorted(modelos)