# ============================================================
# PIPELINE PU LEARNING — PREVISÃO DE APROVAÇÃO (MEDICINA)
# v2 — Estrutura em classes:
#   • TrainModel   : engenharia de features, PSO, treino, métricas, release
#   • ModelPredict : previsão, SHAP, diagnóstico, contrafactual, meta
#
# Organização de arquivos:
#   models/
#     modelo_medicina_[ano]ano_v[versao].pkl
#     release/   → modelos aprovados (pkl)
#     metrics/   → métricas (*_metricas.json, histórico)
#     charts/    → gráficos (png)
#
# Anos letivos possíveis: 1, 2, 3, 1_2, 2_3, 1_2_3
# ============================================================

import os
import re
import json
import shutil
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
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

warnings.filterwarnings('ignore')


# ============================================================
# CLASSE TRAIN MODEL
# ============================================================
class TrainModel:
    """
    Responsável por TODO o ciclo de treinamento:
    - engenharia de features
    - subamostragem (PU learning)
    - otimização PSO de hiperparâmetros
    - seleção automática de modelo (HistGB, RandomForest, XGBoost)
    - calibração Elkan-Noto + One-Class SVM
    - otimização de threshold/percentil
    - métricas, gráficos e históricos
    - gestão de releases
    """

    PESOS_DISCIPLINAS = {
        'biologia': 5.0,   # peso alto
        'quimica': 4.0,
        'fisica': 3.0,
        'producaotextual': 3.0,
        'matematica': 2.0,
        'portugues': 1.5,
        'humanidades': 1.0,
    }

    # ============================================================
    # INICIALIZAÇÃO — caminhos e nomenclatura
    # ============================================================
    def __init__(self, ano_letivo='1', versao=None, pasta_base='models'):
        """
        ano_letivo : 1, 2, 3, 1_2, 2_3 ou 1_2_3
        versao     : se None, descobre automaticamente (maior + 1)
        pasta_base : raiz onde ficam modelo, release/, metrics/ e charts/
        """
        self.ano_letivo = str(ano_letivo)
        self.pasta_base = pasta_base

        self.pasta_modelos = pasta_base
        self.pasta_release = os.path.join(pasta_base, 'release')
        self.pasta_metricas = os.path.join(pasta_base, 'metrics')
        self.pasta_graficos = os.path.join(pasta_base, 'charts')

        for pasta in [self.pasta_modelos, self.pasta_release,
                      self.pasta_metricas, self.pasta_graficos]:
            os.makedirs(pasta, exist_ok=True)

        self.versao = int(versao) if versao is not None else self._descobrir_versao()
        self.nome_modelo = f'modelo_medicina_{self.ano_letivo}ano_v{self.versao}'

        self.caminho_modelo = os.path.join(
            self.pasta_modelos, f'{self.nome_modelo}.pkl'
        )
        self.caminho_metricas_json = os.path.join(
            self.pasta_metricas, f'{self.nome_modelo}_metricas.json'
        )
        self.caminho_historico = os.path.join(
            self.pasta_metricas, 'historico_medicina.json'
        )

    def _extrair_versao(self, nome_arquivo):
        """Extrai a versão de um nome de arquivo, se seguir o padrão deste ano."""
        padrao = rf'modelo_medicina_{re.escape(self.ano_letivo)}ano_v(\d+)\.pkl'
        m = re.match(padrao, nome_arquivo)
        return int(m.group(1)) if m else None

    def _descobrir_versao(self):
        """Maior versão existente (em models/ e models/release/) + 1."""
        versoes = []
        for pasta in [self.pasta_modelos, self.pasta_release]:
            if not os.path.isdir(pasta):
                continue
            for f in os.listdir(pasta):
                v = self._extrair_versao(f)
                if v is not None:
                    versoes.append(v)
        return max(versoes) + 1 if versoes else 1

    def _listar_releases(self):
        """Lista os releases deste ano letivo: [(versao, caminho_pkl)]."""
        releases = []
        if os.path.isdir(self.pasta_release):
            for f in os.listdir(self.pasta_release):
                v = self._extrair_versao(f)
                if v is not None:
                    releases.append((v, os.path.join(self.pasta_release, f)))
        return releases

    def _caminho_grafico(self, sufixo):
        """Caminho de um gráfico dentro de models/charts com o nome do modelo."""
        return os.path.join(self.pasta_graficos, f'{self.nome_modelo}_{sufixo}.png')

    # ============================================================
    # ENGENHARIA DE FEATURES
    # ============================================================
    @staticmethod
    def _ordenar_colunas_temporal(colunas):
        """
        Ordena colunas de notas temporalmente.
        Ex: '#biologia#av1', '#biologia#av2', '#biologia#rec'
        """
        def chave_ordenacao(col):
            partes = col.split('#')
            if len(partes) < 3:
                return (0, 0)
            sufixo = partes[2].lower()
            match_av = re.match(r'av(\d+)', sufixo)
            if match_av:
                return (1, int(match_av.group(1)))
            match_num = re.search(r'(\d+)', sufixo)
            if match_num:
                return (2, int(match_num.group(1)))
            return (3, sufixo)

        return sorted(colunas, key=chave_ordenacao)

    @staticmethod
    def _features_temporais_por_disciplina(df, cols_disc_ordenadas, disc,
                                           features, k_ultimas=2):
        """
        Adiciona features temporais para uma disciplina específica.
        """
        notas_ordenadas = df[cols_disc_ordenadas].values
        n_provas = notas_ordenadas.shape[1]

        if n_provas < 2:
            features[f'{disc}_tendencia'] = np.nan
            features[f'{disc}_dif_ultima_primeira'] = np.nan
            features[f'{disc}_media_ultimas_k'] = notas_ordenadas[:, 0]
            features[f'{disc}_media_primeiras_k'] = notas_ordenadas[:, 0]
            features[f'{disc}_razao_ultimas_primeiras'] = 1.0
            features[f'{disc}_volatilidade_temporal'] = 0.0
            features[f'{disc}_max_quedas_seguidas'] = 0
            return features

        # TENDÊNCIA (slope da regressão)
        x = np.arange(n_provas)
        slopes = np.full(len(df), np.nan)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            mascara = ~np.isnan(notas_i)
            if mascara.sum() >= 2:
                slope, _, _, _, _ = stats.linregress(x[mascara], notas_i[mascara])
                slopes[i] = slope
        features[f'{disc}_tendencia'] = slopes

        # DIFERENÇA ÚLTIMA - PRIMEIRA
        dif_ult_primeira = np.full(len(df), np.nan)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            notas_validas = notas_i[~np.isnan(notas_i)]
            if len(notas_validas) >= 2:
                dif_ult_primeira[i] = notas_validas[-1] - notas_validas[0]
        features[f'{disc}_dif_ultima_primeira'] = dif_ult_primeira

        # MÉDIA DAS ÚLTIMAS K NOTAS
        media_ultimas = np.full(len(df), np.nan)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            notas_validas = notas_i[~np.isnan(notas_i)]
            if len(notas_validas) > 0:
                k = min(k_ultimas, len(notas_validas))
                media_ultimas[i] = notas_validas[-k:].mean()
        features[f'{disc}_media_ultimas_k'] = media_ultimas

        # MÉDIA DAS PRIMEIRAS K NOTAS
        media_primeiras = np.full(len(df), np.nan)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            notas_validas = notas_i[~np.isnan(notas_i)]
            if len(notas_validas) > 0:
                k = min(k_ultimas, len(notas_validas))
                media_primeiras[i] = notas_validas[:k].mean()
        features[f'{disc}_media_primeiras_k'] = media_primeiras

        # RAZÃO ÚLTIMAS / PRIMEIRAS
        features[f'{disc}_razao_ultimas_primeiras'] = (
            features[f'{disc}_media_ultimas_k'] /
            (features[f'{disc}_media_primeiras_k'] + 1e-9)
        )

        # VOLATILIDADE TEMPORAL
        volatilidade = np.full(len(df), np.nan)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            notas_validas = notas_i[~np.isnan(notas_i)]
            if len(notas_validas) >= 2:
                diffs = np.diff(notas_validas)
                volatilidade[i] = np.std(diffs)
        features[f'{disc}_volatilidade_temporal'] = volatilidade

        # MÁXIMO DE QUEDAS SEGUIDAS
        max_quedas = np.zeros(len(df), dtype=int)
        for i in range(len(df)):
            notas_i = notas_ordenadas[i, :]
            notas_validas = notas_i[~np.isnan(notas_i)]
            if len(notas_validas) >= 2:
                diffs = np.diff(notas_validas)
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

    @staticmethod
    def criar_features(df_entrada, colunas_notas, pesos_disciplinas=None,
                       k_ultimas=None):
        """
        Cria features agregadas por disciplina, incluindo temporais.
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

        # Estatísticas por disciplina
        for disc in disciplinas:
            cols_disc = [c for c, d in mapa_disciplinas.items() if d == disc]

            features[f'{disc}_media'] = df[cols_disc].mean(axis=1)
            features[f'{disc}_mediana'] = df[cols_disc].median(axis=1)
            features[f'{disc}_std'] = df[cols_disc].std(axis=1)
            features[f'{disc}_max'] = df[cols_disc].max(axis=1)
            features[f'{disc}_min'] = df[cols_disc].min(axis=1)
            features[f'{disc}_qtd_notas'] = df[cols_disc].notna().sum(axis=1)

        # Features temporais
        if k_ultimas is not None and k_ultimas > 1:
            for disc in disciplinas:
                cols_disc = [c for c, d in mapa_disciplinas.items() if d == disc]
                cols_disc_ordenadas = TrainModel._ordenar_colunas_temporal(cols_disc)
                features = TrainModel._features_temporais_por_disciplina(
                    df, cols_disc_ordenadas, disc, features, k_ultimas=k_ultimas
                )

        # Features globais
        medias = [c for c in features.columns if c.endswith('_media')]
        features['media_geral'] = features[medias].mean(axis=1)
        features['consistencia_geral'] = features[medias].std(axis=1)
        features['qtd_disciplinas_com_nota'] = features[medias].notna().sum(axis=1)

        if k_ultimas is not None and k_ultimas > 1:
            tendencias = [c for c in features.columns if c.endswith('_tendencia')]
            features['tendencia_geral'] = features[tendencias].mean(axis=1)
            features['qtd_disciplinas_melhorando'] = (features[tendencias] > 0.1).sum(axis=1)
            features['qtd_disciplinas_piorando'] = (features[tendencias] < -0.1).sum(axis=1)

        # Peso por disciplina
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

    @staticmethod
    def _calcular_sample_weight(df, features, pesos_disciplinas=None):
        """Dá mais peso de treino aos alunos fortes nas matérias críticas."""
        pesos_disciplinas = pesos_disciplinas or TrainModel.PESOS_DISCIPLINAS
        soma_pesos = sum(pesos_disciplinas.values())
        pesos_norm = {k: v / soma_pesos for k, v in pesos_disciplinas.items()}

        media_ponderada = pd.Series(0.0, index=df.index)
        for disc, peso in pesos_norm.items():
            col = f'{disc}_media'
            if col in features.columns:
                media_ponderada += peso * features[col].fillna(0)

        sample_weight = (media_ponderada - media_ponderada.min() + 1.0) / \
                        (media_ponderada.max() - media_ponderada.min() + 1.0)
        return sample_weight.values

    # ============================================================
    # SUBAMOSTRAGEM
    # ============================================================
    @staticmethod
    def subamostrar_por_proporcao(df, ratio=10, coluna_alvo='aprovado',
                                   random_state=42):
        """Mantém todos os positivos e 'ratio' negativos para cada positivo."""
        df_pos = df[df[coluna_alvo] == 1].copy()
        df_neg = df[df[coluna_alvo] == 0].copy()

        n_pos = len(df_pos)
        n_neg_desejado = min(int(ratio * n_pos), len(df_neg))
        df_neg_amostra = df_neg.sample(n=n_neg_desejado, random_state=random_state)

        return pd.concat([df_pos, df_neg_amostra], ignore_index=True)

    @staticmethod
    def subamostrar_por_quantidade(df, n_zeros_manter, coluna_alvo='aprovado',
                                   random_state=42):
        """Mantém todos os positivos e uma quantidade fixa de negativos."""
        df_pos = df[df[coluna_alvo] == 1].copy()
        df_neg = df[df[coluna_alvo] == 0].copy()

        if n_zeros_manter >= len(df_neg):
            print(f"⚠ Quantidade solicitada ({n_zeros_manter}) >= total de "
                  f"negativos ({len(df_neg)}). Retornando original.")
            return df.copy()

        df_neg_amostra = df_neg.sample(n=n_zeros_manter, random_state=random_state)
        return pd.concat([df_pos, df_neg_amostra], ignore_index=True)

    # ============================================================
    # OTIMIZAÇÃO COM PSO
    # ============================================================
    @staticmethod
    def _espaco_busca_pso(nome_modelo):
        """Limites inferiores/superiores do espaço de busca por modelo."""
        if nome_modelo == 'histgradientboosting':
            return (np.array([0.01, 100,   3,  5,  0.0]),
                    np.array([0.20, 1000, 10, 50, 10.0]))
        elif nome_modelo == 'randomforest':
            return (np.array([100,  5,  2, 0.3]),
                    np.array([800, 20, 20, 1.0]))
        elif nome_modelo == 'xgboost':
            return (np.array([100,  0.01, 3,  1,  0.5, 0.5, 0.0,  0.0]),
                    np.array([800,  0.30, 10, 20, 1.0, 1.0, 10.0, 10.0]))
        elif nome_modelo == 'ocsvm':
            return (np.array([0.01, -3.0]),
                    np.array([0.50,  1.0]))
        else:
            raise ValueError(f"Modelo {nome_modelo} não suportado para PSO.")

    @staticmethod
    def _criar_modelo_particula(nome_modelo, posicao, y=None):
        """Converte posição do enxame (vetor contínuo) em modelo instanciado."""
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
                random_state=42,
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
                n_jobs=1,
            )

        elif nome_modelo == 'xgboost':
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
                n_jobs=1,
            )

        elif nome_modelo == 'ocsvm':
            nu, gamma_log = posicao
            return OneClassSVM(kernel='rbf', gamma=10 ** float(gamma_log), nu=float(nu))

        else:
            raise ValueError(f"Modelo {nome_modelo} não suportado.")

    @staticmethod
    def _avaliar_particula(nome_modelo, posicao, X, y, cv):
        """Avalia uma partícula do PSO (custo = -AP)."""
        try:
            modelo = TrainModel._criar_modelo_particula(nome_modelo, posicao, y=y)
            probs = cross_val_predict(
                modelo, X, y, cv=cv, method='predict_proba', n_jobs=1
            )[:, 1]
            return -average_precision_score(y, probs)
        except Exception:
            return 1.0

    @staticmethod
    def _funcao_objetivo_pso(nome_modelo, X, y, cv, n_jobs_pso=1):
        """Função de fitness do PSO (maximiza AP → minimiza -AP)."""
        def fitness(posicao):
            n_particulas = posicao.shape[0]
            if n_jobs_pso == 1:
                custos = np.zeros(n_particulas)
                for i in range(n_particulas):
                    custos[i] = TrainModel._avaliar_particula(
                        nome_modelo, posicao[i], X, y, cv
                    )
            else:
                custos = np.array(
                    Parallel(n_jobs=n_jobs_pso, backend='loky', verbose=0)(
                        delayed(TrainModel._avaliar_particula)(
                            nome_modelo, posicao[i], X, y, cv
                        )
                        for i in range(n_particulas)
                    )
                )
            return custos
        return fitness

    def otimizar_modelo_pso(self, nome_modelo, X, y, cv=None,
                            n_particulas=8, iteracoes=10, verbose=True,
                            w=0.7, c1=0.5, c2=0.5, n_jobs_pso=-1,
                            plotar_evolucao=True):
        """Roda PSO e salva gráfico de evolução em models/charts."""
        try:
            import pyswarms as ps
        except ImportError:
            raise ImportError(
                "Biblioteca 'pyswarms' não instalada. Execute: pip install pyswarms"
            )

        if cv is None:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        lb, ub = self._espaco_busca_pso(nome_modelo)

        options = {'c1': c1, 'c2': c2, 'w': w, 'k': 3, 'p': 2}

        otimizador = ps.single.LocalBestPSO(
            n_particles=n_particulas,
            dimensions=len(lb),
            options=options,
            bounds=(lb, ub),
        )

        if verbose:
            print(f"\nOtimizando {nome_modelo} com PSO...")
            print(f"  Partículas: {n_particulas} | Iterações: {iteracoes} | "
                  f"n_jobs_pso: {n_jobs_pso}")

        melhor_custo, melhor_pos = otimizador.optimize(
            self._funcao_objetivo_pso(nome_modelo, X, y, cv, n_jobs_pso=n_jobs_pso),
            iters=iteracoes,
            verbose=verbose,
        )

        melhor_ap = -melhor_custo
        historico = [-c for c in otimizador.cost_history]

        if verbose:
            print(f"  Melhor AP: {melhor_ap:.4f}")
            print(f"  Melhor posição: {np.round(melhor_pos, 4)}")

        if plotar_evolucao:
            self._plotar_evolucao_pso(historico, nome_modelo)

        return melhor_pos, melhor_ap, historico

    def _plotar_evolucao_pso(self, historico, nome_modelo):
        """Plota evolução do AP ao longo das iterações do PSO."""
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
                    xytext=(1.5, historico[0] + 0.02), fontsize=10, color='blue')
        ax.annotate(f'{historico[-1]:.4f}', xy=(len(historico), historico[-1]),
                    xytext=(len(historico) - 0.5, historico[-1] + 0.02),
                    fontsize=10, color='red')

        plt.tight_layout()
        caminho = self._caminho_grafico(f'pso_evolucao_{nome_modelo}')
        plt.savefig(caminho, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  → Gráfico de evolução salvo: {caminho}")

    def otimizar_ocsvm_pso(self, X_positivos, X_nao_rotulados,
                           n_particulas=8, iteracoes=10, verbose=True,
                           w=0.7, c1=0.5, c2=0.5):
        """Otimiza One-Class SVM maximizando a separação entre classes."""
        try:
            import pyswarms as ps
        except ImportError:
            raise ImportError(
                "Biblioteca 'pyswarms' não instalada. Execute: pip install pyswarms"
            )

        lb, ub = self._espaco_busca_pso('ocsvm')
        options = {'c1': c1, 'c2': c2, 'w': w, 'k': 3, 'p': 2}

        otimizador = ps.single.LocalBestPSO(
            n_particles=n_particulas,
            dimensions=len(lb),
            options=options,
            bounds=(lb, ub),
        )

        scaler = StandardScaler()
        X_pos_scaled = scaler.fit_transform(X_positivos)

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
                    modelo = self._criar_modelo_particula('ocsvm', posicao[i])
                    modelo.fit(X_pos_scaled)
                    scores_pos = modelo.score_samples(X_pos_scaled)
                    scores_neg = modelo.score_samples(X_neg_scaled)
                    media_pos = np.mean(scores_pos)
                    media_neg = np.mean(scores_neg)
                    std_pos = np.std(scores_pos) + 1e-9
                    custos[i] = -((media_pos - media_neg) / std_pos)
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
    @staticmethod
    def _criar_candidatos(y, params_otimizados=None):
        """Retorna lista de (nome, modelo) candidatos."""
        params_otimizados = params_otimizados or {}
        candidatos = []

        if 'histgradientboosting' in params_otimizados:
            candidatos.append((
                'histgradientboosting',
                TrainModel._criar_modelo_particula(
                    'histgradientboosting',
                    params_otimizados['histgradientboosting'], y=y,
                )
            ))
        else:
            candidatos.append((
                'histgradientboosting',
                HistGradientBoostingClassifier(
                    learning_rate=0.03, max_iter=800, max_depth=8,
                    min_samples_leaf=10, l2_regularization=1.0,
                    class_weight='balanced', early_stopping=False, random_state=42,
                )
            ))

        if 'randomforest' in params_otimizados:
            candidatos.append((
                'randomforest',
                TrainModel._criar_modelo_particula(
                    'randomforest', params_otimizados['randomforest'], y=y,
                )
            ))
        else:
            candidatos.append((
                'randomforest',
                RandomForestClassifier(
                    n_estimators=500, max_depth=10, min_samples_leaf=5,
                    class_weight='balanced_subsample', random_state=42, n_jobs=1,
                )
            ))

        try:
            if 'xgboost' in params_otimizados:
                candidatos.append((
                    'xgboost',
                    TrainModel._criar_modelo_particula(
                        'xgboost', params_otimizados['xgboost'], y=y,
                    )
                ))
            else:
                candidatos.append((
                    'xgboost',
                    XGBClassifier(
                        n_estimators=800, learning_rate=0.03, max_depth=8,
                        min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()),
                        eval_metric='aucpr', random_state=42, n_jobs=1,
                    )
                ))
        except ImportError:
            pass

        return candidatos

    # ============================================================
    # AVALIAÇÃO DE CANDIDATOS (PARALELA)
    # ============================================================
    @staticmethod
    def _avaliar_modelo_individual(nome, modelo, X, y, cv):
        """Avalia um único modelo candidato via cross_val_predict."""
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
                'score': score,
            }
        except Exception as e:
            print(f"     ✗ {nome} falhou: {type(e).__name__}: {e}")
            return None

    def _avaliar_candidatos(self, X, y, cv, verbose=True, params_otimizados=None,
                            n_jobs=-1):
        """Testa todos os candidatos EM PARALELO e retorna ranking."""
        if verbose:
            print(f"\nAvaliando modelos candidatos em paralelo (n_jobs={n_jobs})...")

        candidatos = self._criar_candidatos(y, params_otimizados=params_otimizados)

        resultados = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(
            delayed(TrainModel._avaliar_modelo_individual)(nome, modelo, X, y, cv)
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
    # OTIMIZAÇÃO DE THRESHOLD E PERCENTIL
    # ============================================================
    @staticmethod
    def _avaliar_metrica_score(y_true, probs, threshold, metrica='f1', k=100):
        """Avalia uma métrica para um threshold específico."""
        pred_bin = (probs >= threshold).astype(int)

        if metrica == 'f1':
            return f1_score(y_true, pred_bin, zero_division=0)
        elif metrica == 'precision':
            return precision_score(y_true, pred_bin, zero_division=0)
        elif metrica == 'recall':
            return recall_score(y_true, pred_bin, zero_division=0)
        elif metrica == 'precision_at_k':
            k_eff = min(k, len(y_true))
            idx_top = np.argsort(probs)[-k_eff:]
            return float(y_true[idx_top].mean())
        else:
            raise ValueError(f"Métrica {metrica} não suportada.")

    @staticmethod
    def _otimizar_threshold_grid(y_true, probs, metrica='f1',
                                 thresholds=None, k=100):
        """Otimiza threshold absoluto via grid search simples."""
        if thresholds is None:
            thresholds = np.linspace(0.05, 0.95, 19)

        resultados = []
        for thresh in thresholds:
            valor = TrainModel._avaliar_metrica_score(y_true, probs, thresh, metrica, k)
            resultados.append({'threshold': thresh, metrica: valor})

        df_resultados = pd.DataFrame(resultados)
        melhor_idx = df_resultados[metrica].idxmax()
        return (float(df_resultados.loc[melhor_idx, 'threshold']),
                float(df_resultados.loc[melhor_idx, metrica]),
                df_resultados)

    @staticmethod
    def _otimizar_percentil_grid(y_true, probs, metrica='f1',
                                 percentis=None, k=100):
        """Otimiza percentil para definir o threshold."""
        if percentis is None:
            percentis = np.arange(80, 99, 1)

        resultados = []
        for pct in percentis:
            threshold = np.percentile(probs, pct)
            valor = TrainModel._avaliar_metrica_score(y_true, probs, threshold, metrica, k)
            resultados.append({'percentil': int(pct), 'threshold': threshold,
                               metrica: valor})

        df_resultados = pd.DataFrame(resultados)
        melhor_idx = df_resultados[metrica].idxmax()
        return (int(df_resultados.loc[melhor_idx, 'percentil']),
                float(df_resultados.loc[melhor_idx, 'threshold']),
                float(df_resultados.loc[melhor_idx, metrica]),
                df_resultados)

    def _plotar_otimizacao_threshold(self, df_resultados, metrica, nome_modelo,
                                     salvar=True):
        """Plota evolução da métrica em função do threshold/percentil."""
        fig, ax = plt.subplots(figsize=(10, 6))
        coluna_metrica = metrica
        coluna_x = 'threshold' if 'threshold' in df_resultados.columns else 'percentil'

        ax.plot(df_resultados[coluna_x], df_resultados[coluna_metrica], 'o-',
                color='#2ecc71', linewidth=2, markersize=8)

        melhor_idx = df_resultados[coluna_metrica].idxmax()
        melhor_x = df_resultados.loc[melhor_idx, coluna_x]
        melhor_y = df_resultados.loc[melhor_idx, coluna_metrica]
        ax.axvline(melhor_x, color='red', linestyle='--', alpha=0.7)
        ax.annotate(f'Ótimo: {melhor_y:.4f}', xy=(melhor_x, melhor_y),
                    xytext=(melhor_x + 0.02, melhor_y - 0.05),
                    fontsize=10, color='red')

        ax.set_xlabel(f'{coluna_x.title()}', fontsize=12)
        ax.set_ylabel(f'{metrica.upper()}', fontsize=12)
        ax.set_title(f'Otimização de {coluna_x} - {nome_modelo}',
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if salvar:
            caminho = self._caminho_grafico(
                f'otimizacao_{coluna_x}_{nome_modelo}'
            )
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
            print(f"  → Gráfico salvo: {caminho}")

        plt.close(fig)

    def otimizar_threshold_e_percentil(self, y_true, probs, metrica='f1',
                                       salvar_graficos=True, verbose=True,
                                       nome_modelo='modelo'):
        """Otimiza threshold e percentil; retorna dict com resultados."""
        resultados = {}

        melhor_thresh, melhor_thresh_valor, df_thresh = self._otimizar_threshold_grid(
            y_true, probs, metrica=metrica
        )
        resultados['threshold_otimo'] = {
            'valor': melhor_thresh,
            'metrica': round(melhor_thresh_valor, 4),
        }

        melhor_pct, melhor_pct_thresh, melhor_pct_valor, df_pct = \
            self._otimizar_percentil_grid(y_true, probs, metrica=metrica)
        resultados['percentil_otimo'] = {
            'percentil': melhor_pct,
            'threshold': round(melhor_pct_thresh, 4),
            'metrica': round(melhor_pct_valor, 4),
        }

        if verbose:
            print(f"\n{'='*60}")
            print(f"OTIMIZAÇÃO DE THRESHOLD E PERCENTIL ({metrica.upper()})")
            print(f"{'='*60}")
            print(f"  Threshold ótimo: {melhor_thresh:.3f} → {metrica}={melhor_thresh_valor:.4f}")
            print(f"  Percentil ótimo: {melhor_pct}% → threshold={melhor_pct_thresh:.3f} → "
                  f"{metrica}={melhor_pct_valor:.4f}")

            if melhor_pct_valor >= melhor_thresh_valor:
                print(f"\n  ✅ Recomendado: usar PERCENTIL {melhor_pct}%")
                print(f"     (threshold dinâmico = {melhor_pct_thresh:.3f})")
                resultados['recomendacao'] = 'percentil'
            else:
                print(f"\n  ✅ Recomendado: usar THRESHOLD ABSOLUTO {melhor_thresh:.3f}")
                resultados['recomendacao'] = 'threshold'

        if salvar_graficos:
            self._plotar_otimizacao_threshold(df_thresh, metrica, nome_modelo, salvar=True)
            self._plotar_otimizacao_threshold(df_pct, metrica, nome_modelo, salvar=True)

        return resultados

    # ============================================================
    # OTIMIZAÇÃO COMBINADA (SUBAMOSTRAGEM + THRESHOLD)
    # ============================================================
    @staticmethod
    def _avaliar_combinacao(df, ratio, threshold, metrica='f1',
                            random_state=42, k=100, cv_splits_final=5,
                            coluna_alvo='aprovado'):
        """Avalia uma combinação (ratio, threshold)."""
        df_sub = TrainModel.subamostrar_por_proporcao(
            df, ratio=ratio, coluna_alvo=coluna_alvo, random_state=random_state
        )

        colunas_notas = [c for c in df_sub.columns if c != coluna_alvo]
        y = df_sub[coluna_alvo].values

        features = TrainModel.criar_features(
            df_sub, colunas_notas,
            pesos_disciplinas=TrainModel.PESOS_DISCIPLINAS, k_ultimas=2,
        )

        imputer = SimpleImputer(strategy='median')
        X_imp = pd.DataFrame(imputer.fit_transform(features),
                             columns=features.columns, index=features.index)

        cv = StratifiedKFold(n_splits=cv_splits_final, shuffle=True, random_state=42)

        modelo = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()),
            eval_metric='aucpr', random_state=42, n_jobs=1,
        )

        probs = cross_val_predict(modelo, X_imp, y, cv=cv,
                                  method='predict_proba', n_jobs=1)[:, 1]
        valor_metrica = TrainModel._avaliar_metrica_score(y, probs, threshold, metrica, k)

        return {
            'ratio': ratio,
            'threshold': threshold,
            'metrica': valor_metrica,
            'ap': average_precision_score(y, probs),
            'auc': roc_auc_score(y, probs),
            'n_amostras': len(df_sub),
            'n_positivos': int(y.sum()),
        }

    def otimizar_ratio_threshold(self, df, ratios=None, thresholds=None,
                                 metrica='f1', random_state=42, k=100,
                                 n_jobs=-1, verbose=True, coluna_alvo='aprovado'):
        """Otimiza simultaneamente a subamostragem e o threshold."""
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

        combinacoes = list(product(ratios, thresholds))

        if verbose:
            print(f"  Total de combinações: {len(combinacoes)}")
            print(f"  (isso pode demorar... cada combinação treina um modelo)")

        resultados_paralelos = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(
            delayed(TrainModel._avaliar_combinacao)(
                df, ratio, threshold, metrica=metrica,
                random_state=random_state, k=k, coluna_alvo=coluna_alvo,
            )
            for ratio, threshold in combinacoes
        )

        df_resultados = pd.DataFrame(resultados_paralelos)
        melhor_idx = df_resultados['metrica'].idxmax()

        melhor_ratio = int(df_resultados.loc[melhor_idx, 'ratio'])
        melhor_threshold = float(df_resultados.loc[melhor_idx, 'threshold'])
        melhor_valor = float(df_resultados.loc[melhor_idx, 'metrica'])

        if verbose:
            print(f"\n  ✅ Melhor combinação: ratio={melhor_ratio}, "
                  f"threshold={melhor_threshold:.3f}")
            print(f"     {metrica} = {melhor_valor:.4f}")
            print(f"     N amostras: {df_resultados.loc[melhor_idx, 'n_amostras']}")

        return {
            'melhor_ratio': melhor_ratio,
            'melhor_threshold': melhor_threshold,
            'melhor_metrica': melhor_valor,
            'resultados_df': df_resultados,
        }

    # ============================================================
    # DIAGNÓSTICO DO C (CALIBRAÇÃO ELKAN-NOTO)
    # ============================================================
    def diagnosticar_calibracao_c(self, y_true, probs_pu, probs_obs=None, c=None,
                                  verbose=True, plotar=False):
        """Diagnostica por que o C da calibração está baixo."""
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

            axes[0].hist(probs_pos, bins=20, color='#2ecc71', edgecolor='black',
                         alpha=0.8)
            axes[0].axvline(probs_pos.mean(), color='red', linestyle='--', lw=2,
                            label=f'Média = {probs_pos.mean():.3f}')
            axes[0].axvline(0.5, color='black', linestyle=':', lw=2,
                            label='threshold = 0.5')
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
            caminho = self._caminho_grafico('diagnostico_c')
            plt.savefig(caminho, dpi=150, bbox_inches='tight')
            plt.close(fig)

        return {
            'pct_positivos_abaixo_05': float(pct_abaixo_05),
            'pct_positivos_abaixo_03': float(pct_abaixo_03),
            'media_prob_positivos': float(probs_pos.mean()),
        }

    # ============================================================
    # MÉTRICAS
    # ============================================================
    @staticmethod
    def _calcular_metricas(modelo, X, y, probs_obs, probs_calibradas, c,
                           nome_modelo, features_treino, threshold=None,
                           percentil=None):
        """Calcula métricas completas do modelo final, incluindo Precision@K."""
        if threshold is None:
            threshold = float(np.percentile(probs_calibradas, 90))

        pred_bin = (probs_calibradas >= threshold).astype(int)

        try:
            importancias = dict(sorted(
                dict(zip(features_treino, modelo.feature_importances_.tolist())).items(),
                key=lambda x: x[1], reverse=True,
            ))
        except AttributeError:
            importancias = {}

        k_precision = min(100, max(10, int(0.1 * len(y))))
        idx_top = np.argsort(probs_calibradas)[-k_precision:]
        precision_at_k = float(y[idx_top].mean()) if len(y) > 0 else 0.0

        return {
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
            'percentil': percentil,
            'precision_at_k': precision_at_k,

            'feature_importance': importancias,

            'y_true': y.tolist(),
            'probs_obs': probs_obs.tolist(),
        }

    # ============================================================
    # PLOTAGEM
    # ============================================================
    def _plotar_metricas(self, metricas, y, probs_obs, probs_calibradas,
                         verbose=True, exibir=False, salvar=True):
        """Gera gráficos das métricas do modelo em models/charts."""
        caminhos_salvos = []

        # (A) Gráfico principal 2x2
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
            axes[1, 1].barh(list(top.keys())[::-1], list(top.values())[::-1],
                            color='steelblue')
            axes[1, 1].set_title('Top 15 features')
        else:
            axes[1, 1].text(0.5, 0.5, 'N/D', ha='center', va='center')
            axes[1, 1].set_xticks([])
            axes[1, 1].set_yticks([])

        plt.tight_layout()

        if salvar:
            try:
                caminho = self._caminho_grafico('metricas_principais')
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

        # (B) Curva de calibração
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
                caminho = self._caminho_grafico('curva_calibracao')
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
    # TREINAMENTO COMPLETO
    # ============================================================
    def train(self, df, verbose=True, plotar_metricas=True, salvar_metricas=True,
              exibir_graficos=False, use_sample_weight=False,
              pesos_disciplinas=None, k_ultimas=2,
              usar_pso=False, modelos_pso=None,
              n_particulas=8, iteracoes_pso=10,
              otimizar_ocsvm=False,
              n_jobs=-1, n_jobs_pso=-1,
              cv_splits_pso=3, cv_splits_final=5,
              otimizar_threshold_do_modelo=False,
              metrica_otimizacao='f1',
              threshold_especifico=None,
              percentil_especifico=None):
        """
        Treina o modelo PU + One-Class SVM, testando automaticamente
        HistGradientBoosting, RandomForest e XGBoost.

        Salva:
          - modelo    : models/modelo_medicina_[ano]ano_v[versao].pkl
          - métricas  : models/metrics/modelo_medicina_[ano]ano_v[versao]_metricas.json
          - gráficos  : models/charts/modelo_medicina_[ano]ano_v[versao]_*.png

        Retorna (artefatos, metricas).
        """
        colunas_notas = [c for c in df.columns if c != 'aprovado']
        y = df['aprovado'].values

        if verbose:
            print(f"Treinando com {df.shape[0]} alunos ({y.sum()} positivos)")
            print(f"Modelo: {self.nome_modelo} (ano letivo {self.ano_letivo})")

        features = self.criar_features(
            df, colunas_notas, pesos_disciplinas=pesos_disciplinas, k_ultimas=k_ultimas
        )
        X = features.copy()

        imputer = SimpleImputer(strategy='median')
        X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)

        cv_pso = StratifiedKFold(n_splits=cv_splits_pso, shuffle=True, random_state=42)
        cv_final = StratifiedKFold(n_splits=cv_splits_final, shuffle=True, random_state=42)

        # === OTIMIZAÇÃO COM PSO ===
        params_otimizados = {}
        historicos_pso = {}
        if usar_pso:
            modelos_a_otimizar = modelos_pso or ['histgradientboosting', 'randomforest', 'xgboost']
            for nome in modelos_a_otimizar:
                try:
                    melhor_pos, melhor_ap, historico = self.otimizar_modelo_pso(
                        nome, X_imp, y, cv=cv_pso,
                        n_particulas=n_particulas,
                        iteracoes=iteracoes_pso,
                        verbose=verbose,
                        n_jobs_pso=n_jobs_pso,
                        plotar_evolucao=True,
                    )
                    params_otimizados[nome] = melhor_pos
                    historicos_pso[nome] = historico
                except Exception as e:
                    if verbose:
                        print(f"⚠ PSO falhou para {nome}: {e}")

        # === ESCOLHER MELHOR MODELO ===
        ranking = self._avaliar_candidatos(
            X_imp, y, cv_final, verbose=verbose,
            params_otimizados=params_otimizados, n_jobs=n_jobs,
        )
        melhor = ranking[0]

        nome_modelo = melhor['nome']
        probs_obs = melhor['probs']

        if verbose:
            print(f"\nTreinando modelo final: {nome_modelo}")

        modelo = melhor['modelo']
        pesos_para_peso = pesos_disciplinas or self.PESOS_DISCIPLINAS
        if nome_modelo in ['xgboost', 'histgradientboosting'] and use_sample_weight:
            sample_weight = self._calcular_sample_weight(df, features, pesos_para_peso)
            modelo.fit(X_imp, y, sample_weight=sample_weight)
        else:
            modelo.fit(X_imp, y)

        # Calibração Elkan-Noto
        c = probs_obs[y == 1].mean()
        probs_calibradas = np.clip(probs_obs / c, 0.0, 1.0)
        probs_pu = probs_calibradas

        # Diagnóstico do C
        try:
            diagnostico_c = self.diagnosticar_calibracao_c(
                y, probs_pu, probs_obs=probs_obs, c=c,
                verbose=verbose, plotar=False,
            )
        except Exception as e:
            diagnostico_c = None
            if verbose:
                print(f"⚠ Diagnóstico do C falhou: {e}")

        # One-Class SVM
        positivos = X_imp[y == 1]
        scaler = StandardScaler()

        if otimizar_ocsvm:
            try:
                melhor_pos_ocsvm = self.otimizar_ocsvm_pso(
                    positivos.values, X_imp[y == 0].values,
                    n_particulas=n_particulas,
                    iteracoes=iteracoes_pso,
                    verbose=verbose,
                )
                ocsvm = self._criar_modelo_particula('ocsvm', melhor_pos_ocsvm)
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
            (score_oneclass_treino - scaler_score_min) /
            (scaler_score_max - scaler_score_min + 1e-9),
            0.0, 1.0,
        )
        df_resultado['score_final'] = (
            0.7 * df_resultado['prob_pu'] + 0.3 * df_resultado['prob_oneclass']
        )

        # === OTIMIZAÇÃO DE THRESHOLD ===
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
                print(f"\n🎯 Usando percentil fixo: {percentil_final}% "
                      f"(threshold={threshold_final:.4f})")
        elif otimizar_threshold_do_modelo:
            try:
                resultados_otimizacao = self.otimizar_threshold_e_percentil(
                    y, probs_calibradas, metrica=metrica_otimizacao,
                    salvar_graficos=True, verbose=verbose,
                    nome_modelo=nome_modelo,
                )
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
            threshold_final = float(np.percentile(probs_calibradas, 90))
            percentil_final = 90

        # === MÉTRICAS ===
        metricas = self._calcular_metricas(
            modelo, X_imp, y, probs_obs, probs_calibradas, c,
            nome_modelo, X.columns.tolist(),
            threshold=threshold_final,
            percentil=percentil_final,
        )

        metricas['ranking_candidatos'] = [
            {'nome': r['nome'], 'ap': round(r['ap'], 4), 'auc': round(r['auc'], 4),
             'f1': round(r['f1'], 4), 'score': round(r['score'], 4)}
            for r in ranking
        ]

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
            if verbose:
                print(f"\nPlotando métricas em: {self.pasta_graficos}")
            self._plotar_metricas(
                metricas, y, probs_obs, probs_calibradas,
                verbose=verbose, exibir=exibir_graficos, salvar=True,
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
            'threshold': threshold_final,
            'percentil': percentil_final,
            # Distribuição de referência do treino (percentis de diagnóstico)
            'referencia_treino': X_imp.quantile(
                [0.10, 0.25, 0.50, 0.75, 0.90]
            ).to_dict(),
        }

        if salvar_metricas:
            metricas_para_json = dict(metricas)
            metricas_para_json.pop('y_true', None)
            metricas_para_json.pop('probs_obs', None)
            metricas_para_json['feature_importance'] = dict(
                list(metricas['feature_importance'].items())[:30]
            )
            with open(self.caminho_metricas_json, 'w', encoding='utf-8') as f:
                json.dump(metricas_para_json, f, indent=2, ensure_ascii=False)
            artefatos['metricas_json'] = self.caminho_metricas_json
            if verbose:
                print(f"Métricas salvas em: {self.caminho_metricas_json}")

        joblib.dump(artefatos, self.caminho_modelo)
        if verbose:
            print(f"Modelo salvo em: {self.caminho_modelo}")

        return artefatos, metricas

    # ============================================================
    # CARREGAR MÉTRICAS / HISTÓRICO
    # ============================================================
    @staticmethod
    def carregar_metricas(caminho_modelo):
        """Recupera as métricas de um modelo salvo (.pkl)."""
        artefatos = joblib.load(caminho_modelo)
        if 'metricas' in artefatos and artefatos['metricas'] is not None:
            return artefatos['metricas']

        caminho_json = artefatos.get('metricas_json')
        if caminho_json and os.path.exists(caminho_json):
            with open(caminho_json, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def registrar_historico(self, metricas):
        """Acumula métricas de cada treinamento no histórico (models/metrics)."""
        registro = {k: v for k, v in metricas.items()
                    if k not in ['feature_importance', 'y_true', 'probs_obs']}
        registro['feature_importance'] = dict(
            list(metricas['feature_importance'].items())[:10]
        )
        registro['nome_modelo'] = self.nome_modelo
        registro['ano_letivo'] = self.ano_letivo
        registro['versao'] = self.versao

        if os.path.exists(self.caminho_historico):
            with open(self.caminho_historico, 'r', encoding='utf-8') as f:
                historico = json.load(f)
        else:
            historico = []

        historico.append(registro)

        with open(self.caminho_historico, 'w', encoding='utf-8') as f:
            json.dump(historico, f, indent=2, ensure_ascii=False)

        return self.caminho_historico

    # ============================================================
    # VALIDAÇÃO DE RELEASE
    # ============================================================
    @staticmethod
    def _teste_significancia_pareado(probs_novo, probs_antigo, y,
                                     n_bootstraps=1000, random_state=42):
        """Bootstrap pareado da melhoria de AP."""
        rng = np.random.RandomState(random_state)
        n = len(y)
        diferencas = []
        for _ in range(n_bootstraps):
            idx = rng.choice(n, size=n, replace=True)
            ap_novo = average_precision_score(y[idx], probs_novo[idx])
            ap_antigo = average_precision_score(y[idx], probs_antigo[idx])
            diferencas.append(ap_novo - ap_antigo)

        diferencas = np.array(diferencas)
        return (float(np.mean(diferencas)),
                float(np.mean(diferencas <= 0)),
                float(np.percentile(diferencas, 2.5)))

    @staticmethod
    def _estabilidade_features(imp_novo, imp_antigo, top_k=15):
        """Correlação de Spearman entre rankings de features."""
        features_comuns = set(imp_novo.keys()) & set(imp_antigo.keys())
        if len(features_comuns) < 5:
            return 0.0
        ranking_novo = np.array([imp_novo.get(f, 0) for f in features_comuns])
        ranking_antigo = np.array([imp_antigo.get(f, 0) for f in features_comuns])
        corr, _ = stats.spearmanr(ranking_novo, ranking_antigo)
        return float(corr)

    @staticmethod
    def _precision_at_k(y_true, probs, k=100):
        """Precision@K: quantos dos K maiores scores são positivos."""
        k = min(k, len(y_true))
        idx_top = np.argsort(probs)[-k:]
        return float(y_true[idx_top].mean())

    @staticmethod
    def _score_qualidade(metricas):
        """Score combinado com peso maior para AP e Precision@K."""
        ap = metricas.get('average_precision', 0) or 0
        auc = metricas.get('auc_roc', 0) or 0
        f1 = metricas.get('f1_score', 0) or 0
        p_at_k = metricas.get('precision_at_k', 0) or 0
        return 0.35 * ap + 0.25 * auc + 0.15 * f1 + 0.25 * p_at_k

    @staticmethod
    def comparar_metricas(metricas_novas, metricas_anteriores,
                          probs_novo=None, probs_antigo=None):
        """Compara métricas entre dois modelos, incluindo significância."""
        chaves = ['auc_roc', 'average_precision', 'f1_score',
                  'precision', 'recall', 'precision_at_k']
        comparacao = {}

        for chave in chaves:
            ant = metricas_anteriores.get(chave, 0) or 0
            nov = metricas_novas.get(chave, 0) or 0
            comparacao[chave] = {
                'anterior': round(ant, 4),
                'nova': round(nov, 4),
                'variacao': round(nov - ant, 4),
            }

        if probs_novo is not None and probs_antigo is not None:
            y_true = np.array(metricas_novas.get(
                'y_true', metricas_anteriores.get('y_true', [])
            ))
            if len(y_true) > 0:
                melhoria_media, p_valor, ic_inferior = \
                    TrainModel._teste_significancia_pareado(
                        probs_novo, probs_antigo, y_true
                    )
                comparacao['significancia'] = {
                    'melhoria_media_ap': round(melhoria_media, 4),
                    'p_valor': round(p_valor, 4),
                    'ic_95_inferior': round(ic_inferior, 4),
                }

        imp_novo = metricas_novas.get('feature_importance')
        imp_antigo = metricas_anteriores.get('feature_importance')
        if imp_novo is not None and imp_antigo is not None:
            comparacao['estabilidade_features'] = round(
                TrainModel._estabilidade_features(imp_novo, imp_antigo), 4
            )

        score_ant = TrainModel._score_qualidade(metricas_anteriores)
        score_nov = TrainModel._score_qualidade(metricas_novas)
        comparacao['score_qualidade'] = {
            'anterior': round(score_ant, 4),
            'nova': round(score_nov, 4),
            'variacao': round(score_nov - score_ant, 4),
        }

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

    def promover_release(self, min_melhoria=0.005,
                         min_melhoria_absoluta=0.01,
                         p_valor_max=0.05,
                         min_estabilidade_features=0.6,
                         requer_significancia=True,
                         verbose=True):
        """
        Compara o modelo atual com o release vigente e, se melhor,
        copia para models/release/.

        Critérios:
          1. Score combinado melhora pelo menos min_melhoria_absoluta
          2. Melhoria estatisticamente significativa (p < p_valor_max)
          3. Estabilidade das features >= min_estabilidade_features
          4. AP/AUC não podem piorar drasticamente
        """
        metricas_novas = self.carregar_metricas(self.caminho_modelo)
        if metricas_novas is None:
            raise ValueError(
                f"Não foi possível carregar métricas de {self.caminho_modelo}"
            )

        releases = self._listar_releases()

        # Sem release anterior: promove automaticamente
        if not releases:
            destino = os.path.join(self.pasta_release, f'{self.nome_modelo}.pkl')
            shutil.copy2(self.caminho_modelo, destino)
            if verbose:
                print(f"✓ Primeiro release criado: {self.nome_modelo} "
                      f"(sem baseline para comparação)")
            return {'promovido': True, 'versao': self.versao,
                    'comparacao': None, 'motivo': 'Primeiro release'}

        # Maior versão de release deste ano letivo
        versao_atual, caminho_atual = max(releases, key=lambda x: x[0])
        metricas_anteriores = self.carregar_metricas(caminho_atual)

        if metricas_anteriores is None:
            destino = os.path.join(self.pasta_release, f'{self.nome_modelo}.pkl')
            shutil.copy2(self.caminho_modelo, destino)
            if verbose:
                print(f"✓ Release {self.nome_modelo} criado — "
                      f"sem métricas do release anterior")
            return {'promovido': True, 'versao': self.versao,
                    'comparacao': None, 'motivo': 'Sem métricas do release anterior'}

        probs_novo = np.array(metricas_novas.get('probs_obs', [])) \
            if 'probs_obs' in metricas_novas else None
        probs_antigo = np.array(metricas_anteriores.get('probs_obs', [])) \
            if 'probs_obs' in metricas_anteriores else None

        comparacao = self.comparar_metricas(
            metricas_novas, metricas_anteriores,
            probs_novo=probs_novo, probs_antigo=probs_antigo,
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
                    f"Melhoria não significativa (p={sig['p_valor']:.4f} >= "
                    f"{p_valor_max:.4f})"
                )
            if sig['ic_95_inferior'] <= 0:
                motivos_rejeicao.append(
                    f"IC 95% da melhoria inclui zero ({sig['ic_95_inferior']:+.4f})"
                )

        if 'estabilidade_features' in comparacao:
            if comparacao['estabilidade_features'] < min_estabilidade_features:
                motivos_rejeicao.append(
                    f"Estabilidade de features baixa "
                    f"({comparacao['estabilidade_features']:.4f} < "
                    f"{min_estabilidade_features:.4f})"
                )

        ap_var = comparacao.get('average_precision', {}).get('variacao', 0)
        auc_var = comparacao.get('auc_roc', {}).get('variacao', 0)

        if ap_var < -0.02:
            motivos_rejeicao.append(f"AP caiu significativamente ({ap_var:+.4f})")
        if auc_var < -0.03:
            motivos_rejeicao.append(f"AUC caiu significativamente ({auc_var:+.4f})")

        if variacao_score < min_melhoria:
            motivos_rejeicao.append(
                f"Melhoria ({variacao_score:+.4f}) abaixo do threshold "
                f"relativo ({min_melhoria:.4f})"
            )

        if motivos_rejeicao:
            if verbose:
                print(f"✗ Modelo NÃO promovido.")
                print(f"  Score: {comparacao['score_qualidade']['anterior']:.4f} → "
                      f"{comparacao['score_qualidade']['nova']:.4f} "
                      f"({variacao_score:+.4f})")
                print("  Motivos:")
                for motivo in motivos_rejeicao:
                    print(f"    - {motivo}")
            return {'promovido': False, 'versao': None,
                    'comparacao': comparacao, 'motivo': motivos_rejeicao}

        destino = os.path.join(self.pasta_release, f'{self.nome_modelo}.pkl')
        shutil.copy2(self.caminho_modelo, destino)

        if verbose:
            print(f"✓ Modelo PROMOVIDO como {self.nome_modelo}!")
            print(f"  Score: {comparacao['score_qualidade']['anterior']:.4f} → "
                  f"{comparacao['score_qualidade']['nova']:.4f} "
                  f"(+{variacao_score:.4f})")
            if 'significancia' in comparacao:
                sig = comparacao['significancia']
                print(f"  Melhoria AP: {sig['melhoria_media_ap']:+.4f} "
                      f"(p={sig['p_valor']:.4f}, IC95%={sig['ic_95_inferior']:+.4f})")
            if 'estabilidade_features' in comparacao:
                print(f"  Estabilidade features: "
                      f"{comparacao['estabilidade_features']:.4f}")
            if 'threshold' in comparacao:
                print(f"  Threshold: {comparacao['threshold']['anterior']:.4f} → "
                      f"{comparacao['threshold']['nova']:.4f}")

        return {'promovido': True, 'versao': self.versao,
                'comparacao': comparacao, 'motivo': 'Métricas melhores e significativas'}

    # ============================================================
    # CONVENIÊNCIA — PIPELINE COMPLETO
    # ============================================================
    def run_pipeline(self, df, usar_subamostragem=True, ratio=10,
                     registrar_historico=True, promover=True,
                     **train_kwargs):
        """
        Atalho: subamostra (opcional), treina, registra histórico e promove.
        """
        horario_inicio = datetime.now()
        tempo_inicio = time.monotonic()
        print(f"Treinamento iniciado em: "
              f"{horario_inicio.strftime('%d/%m/%Y %H:%M:%S')}\n")

        df_treino = df
        if usar_subamostragem:
            print("=" * 60)
            print("SUBAMOSTRAGEM")
            print("=" * 60)
            df_treino = self.subamostrar_por_proporcao(
                df, ratio=ratio, coluna_alvo='aprovado', random_state=42
            )
            print(f"Aprovados: {df_treino['aprovado'].sum()}")
            print(f"Não-aprovados: {(df_treino['aprovado'] == 0).sum()}")

        print("\n" + "=" * 60)
        print("TREINAMENTO")
        print("=" * 60)
        artefatos, metricas = self.train(df_treino, **train_kwargs)

        if registrar_historico:
            self.registrar_historico(metricas)

        resultado_release = None
        if promover:
            resultado_release = self.promover_release(
                min_melhoria=0.005,
                min_melhoria_absoluta=0.01,
                p_valor_max=0.05,
                min_estabilidade_features=0.6,
                requer_significancia=True,
            )

        tempo_fim = time.monotonic()
        segundos_totais = tempo_fim - tempo_inicio
        horas = int(segundos_totais // 3600)
        minutos = int((segundos_totais % 3600) // 60)
        segundos = segundos_totais % 60

        print("-" * 50)
        print(f"Treinamento concluído: {horario_inicio.strftime('%d/%m/%Y %H:%M:%S')}")
        print(f"Tempo total: {horas}h {minutos}m {segundos:.2f}s")
        print("-" * 50)

        return artefatos, metricas, resultado_release


# ============================================================
# CLASSE MODEL PREDICT
# ============================================================
class ModelPredict:
    """
    Responsável pela PREVISÃO e pelo suporte à decisão:
    - prever() → scores + classificação + incerteza
    - explicar_aluno() → SHAP individual
    - diagnosticar_disciplinas() → diagnóstico pedagógico
    - simular_cenarios_contrafactuais() → "e se a nota subisse?"
    - meta_para_aprovar() → meta mínima por disciplina
    - relatorio_aluno_completo() → tudo consolidado
    """

    def __init__(self, ano_letivo='1', versao=None, pasta_base='models',
                 preferir_release=True):
        """
        ano_letivo      : 1, 2, 3, 1_2, 2_3 ou 1_2_3
        versao          : se None, usa a maior versão disponível
        preferir_release: se True, prioriza models/release/ em vez de models/
        """
        self.ano_letivo = str(ano_letivo)
        self.pasta_base = pasta_base
        self.pasta_release = os.path.join(pasta_base, 'release')

        self.caminho_modelo = self._resolver_caminho(versao, preferir_release)
        self.artefatos = joblib.load(self.caminho_modelo)
        self.nome_modelo = os.path.basename(self.caminho_modelo).replace('.pkl', '')

        self.modelo = self.artefatos['modelo']
        self.imputer = self.artefatos['imputer']
        self.scaler = self.artefatos['scaler']
        self.ocsvm = self.artefatos['ocsvm']
        self.c = float(self.artefatos['c'])
        self.colunas_notas = self.artefatos['colunas_notas']
        self.s_min = float(self.artefatos['scaler_score_min'])
        self.s_max = float(self.artefatos['scaler_score_max'])
        self.pesos_disciplinas = self.artefatos.get('pesos_disciplinas', None)
        self.k_ultimas = self.artefatos.get('k_ultimas', None)
        self.threshold_salvo = self.artefatos.get('threshold', None)
        self.percentil_salvo = self.artefatos.get('percentil', None)
        self.referencia_treino = self.artefatos.get('referencia_treino', {})

    def _resolver_caminho(self, versao, preferir_release):
        """Localiza o .pkl (models/release/ com prioridade, se pedido)."""
        padrao = rf'modelo_medicina_{re.escape(self.ano_letivo)}ano_v(\d+)\.pkl'

        def listar(pasta):
            if not os.path.isdir(pasta):
                return []
            versoes = []
            for f in os.listdir(pasta):
                m = re.match(padrao, f)
                if m:
                    versoes.append((int(m.group(1)), os.path.join(pasta, f)))
            return versoes

        if versao is not None:
            nome = f'modelo_medicina_{self.ano_letivo}ano_v{int(versao)}.pkl'
            if preferir_release:
                candidato = os.path.join(self.pasta_release, nome)
                if os.path.exists(candidato):
                    return candidato
            candidato = os.path.join(self.pasta_base, nome)
            if os.path.exists(candidato):
                return candidato
            raise FileNotFoundError(
                f"Modelo '{nome}' não encontrado em {self.pasta_base}/ "
                f"nem em {self.pasta_release}/"
            )

        candidatos = listar(self.pasta_release) if preferir_release else []
        if not candidatos:
            candidatos = listar(self.pasta_base)

        if not candidatos:
            raise FileNotFoundError(
                f"Nenhum modelo encontrado para ano letivo '{self.ano_letivo}'. "
                f"Treine primeiro com TrainModel(ano_letivo='{self.ano_letivo}')."
            )

        return max(candidatos, key=lambda x: x[0])[1]

    # ============================================================
    # HELPERS INTERNOS
    # ============================================================
    def _features_cols(self):
        cols = self.artefatos.get('features_treino', None)
        if cols:
            return list(cols)
        if hasattr(self.modelo, 'feature_names_in_'):
            return list(self.modelo.feature_names_in_)
        raise ValueError(
            "Artefatos sem 'features_treino' e modelo sem feature_names_in_."
        )

    def _disciplinas_disponiveis(self):
        pesos = self.artefatos.get('pesos_disciplinas', None)
        if pesos and isinstance(pesos, dict):
            return sorted(pesos.keys())
        disciplinas = set()
        for c in self._features_cols():
            if isinstance(c, str) and c.endswith('_media'):
                disciplinas.add(c[: -len('_media')])
        return sorted(disciplinas)

    def _disciplina_da_feature(self, col, disciplinas):
        if not isinstance(col, str):
            return 'global'
        for d in disciplinas:
            if col.startswith(d + '_'):
                return d
        return 'global'

    def _features_brutas(self, df_alunos):
        """Re-engenharia as features a partir das notas brutas."""
        df = df_alunos.copy()
        for col in self.colunas_notas:
            if col not in df.columns:
                df[col] = -1.0
        return TrainModel.criar_features(
            df[self.colunas_notas], self.colunas_notas,
            pesos_disciplinas=self.pesos_disciplinas,
            k_ultimas=self.k_ultimas,
        )

    def _montar_features_previsao(self, df_alunos):
        """Features imputadas + X pronto para o modelo."""
        features = self._features_brutas(df_alunos)
        cols = self._features_cols()
        features_idx = features.reindex(columns=cols, fill_value=0.0)
        X = pd.DataFrame(
            self.imputer.transform(features_idx),
            columns=features_idx.columns,
            index=features_idx.index,
        )
        return X, features_idx

    def _predizer_score(self, X):
        """Retorna (prob_pu, prob_oneclass, score_final)."""
        prob_pu = np.clip(self.modelo.predict_proba(X)[:, 1] / self.c, 0.0, 1.0)

        score_oneclass = self.ocsvm.decision_function(self.scaler.transform(X))
        prob_oneclass = np.clip(
            (score_oneclass - self.s_min) / (self.s_max - self.s_min + 1e-9),
            0.0, 1.0,
        )

        score_final = 0.7 * prob_pu + 0.3 * prob_oneclass
        return prob_pu, prob_oneclass, score_final

    def _threshold_efetivo(self):
        t = self.artefatos.get('threshold', None)
        return float(t) if t is not None else 0.7

    @staticmethod
    def _percentil_por_quantis(valor, ref_feature):
        """Interpola o percentil de 'valor' usando os quantis de treino."""
        if not isinstance(ref_feature, dict) or pd.isna(valor):
            return np.nan
        try:
            qs = sorted(ref_feature.keys())
            xs = [float(ref_feature[q]) for q in qs]
            ps = [int(round(float(q) * 100)) for q in qs]
            if len(xs) < 2 or any(pd.isna(x) for x in xs) or len(set(xs)) < 2:
                return np.nan
            return float(np.interp(valor, xs, ps))
        except Exception:
            return np.nan

    # ============================================================
    # PREVISÃO
    # ============================================================
    def prever(self, df_alunos, threshold=None, percentil=None,
               retornar_features=False):
        """
        Preve scores para 1 ou N alunos a partir de linhas do CSV original.

        threshold : se None, usa o salvo no modelo.
        percentil : se definido, calcula o threshold como percentil das probs.
        """
        for col in self.colunas_notas:
            if col not in df_alunos.columns:
                df_alunos[col] = -1.0

        features = self._features_brutas(df_alunos[list(df_alunos.columns)])
        features_reindex = features.reindex(
            columns=self._features_cols(), fill_value=0.0
        )
        X = pd.DataFrame(
            self.imputer.transform(features_reindex),
            columns=features_reindex.columns,
            index=features_reindex.index,
        )

        prob_pu, prob_oneclass, score_final = self._predizer_score(X)

        if percentil is not None:
            threshold_efetivo = float(np.percentile(score_final, percentil))
        elif threshold is not None:
            threshold_efetivo = float(threshold)
        elif self.threshold_salvo is not None:
            threshold_efetivo = float(self.threshold_salvo)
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
            'confianca': [
                classificar(p, o, s)
                for p, o, s in zip(prob_pu, prob_oneclass, score_final)
            ],
            'media_geral': features_reindex['media_geral'].values,
        }, index=df_alunos.index)

        if retornar_features:
            return resultado, features
        return resultado

    # ============================================================
    # MELHORIA 1 — EXPLICAÇÃO SHAP POR ALUNO
    # ============================================================
    def explicar_aluno(self, df_alunos, aluno_idx=0, top_k=8, disciplinas=None):
        """
        SHAP individual: "por que o modelo deu ESSE score para este aluno?"
        Valores em log-odds; sinal positivo → empurra para aprovação.
        """
        import shap

        X, _ = self._montar_features_previsao(df_alunos)

        if aluno_idx < 0 or aluno_idx >= len(X):
            raise IndexError(f"aluno_idx={aluno_idx} inválido (0..{len(X) - 1}).")

        prob_pu, prob_oneclass, score_final = self._predizer_score(X)

        try:
            explainer = shap.TreeExplainer(self.modelo, feature_names=list(X.columns))
        except Exception:
            explainer = shap.TreeExplainer(self.modelo)

        shap_vals = explainer.shap_values(X.iloc[[aluno_idx]].values)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_vals = np.asarray(shap_vals).ravel()

        expected = explainer.expected_value
        if isinstance(expected, (list, tuple, np.ndarray)):
            expected = float(np.asarray(expected).ravel()[-1])
        else:
            expected = float(expected)

        contrib = pd.DataFrame({
            'feature': list(X.columns),
            'valor_feature': X.iloc[aluno_idx].values,
            'valor_shap': shap_vals,
        })
        contrib['direcao'] = np.where(contrib['valor_shap'] >= 0, 'AJUDA', 'ATRAPALHA')
        contrib['magnitude'] = contrib['valor_shap'].abs()
        contrib = contrib.sort_values('magnitude', ascending=False).reset_index(drop=True)

        out = {
            'aluno_idx': aluno_idx,
            'indice_original': X.index[aluno_idx],
            'expected_value_logodds': expected,
            'previsao': {
                'prob_pu': float(prob_pu[aluno_idx]),
                'prob_oneclass': float(prob_oneclass[aluno_idx]),
                'score_final': float(score_final[aluno_idx]),
            },
            'contribuicoes': contrib,
            'top_ajudam': contrib[contrib['valor_shap'] > 0].head(top_k).reset_index(drop=True),
            'top_atrapalham': contrib[contrib['valor_shap'] < 0].head(top_k).reset_index(drop=True),
        }

        disciplinas = disciplinas or self._disciplinas_disponiveis()
        contrib['disciplina'] = contrib['feature'].apply(
            lambda f: self._disciplina_da_feature(f, disciplinas)
        )
        resumo = (contrib.groupby('disciplina')['valor_shap'].sum()
                  .sort_values().reset_index())
        resumo.columns = ['disciplina', 'impacto_agregado_logodds']
        out['resumo_por_disciplina'] = resumo

        return out

    @staticmethod
    def plotar_explicacao_shap(aluno_explicacao, max_display=12):
        """Plota waterfall SHAP a partir do dict de explicar_aluno()."""
        import shap
        c = aluno_explicacao['contribuicoes']
        exp = shap.Explanation(
            values=c['valor_shap'].values,
            base_values=aluno_explicacao['expected_value_logodds'],
            data=c['valor_feature'].values,
            feature_names=c['feature'].tolist(),
        )
        return shap.plots.waterfall(exp, max_display=max_display, show=False)

    # ============================================================
    # MELHORIA 2 — DIAGNÓSTICO PEDAGÓGICO POR DISCIPLINA
    # ============================================================
    def diagnosticar_disciplinas(self, features_aluno, disciplinas=None,
                                 nota_minima=6.0, nota_boa=7.5,
                                 limiar_tendencia=0.3):
        """
        Diagnóstico por disciplina: nota, tendência, percentil de coorte,
        prioridade de intervenção e alertas.

        features_aluno: Series OU DataFrame (1 linha) com features de UM aluno
                        (use _features_brutas para preservar NaNs temporais).
        """
        if isinstance(features_aluno, pd.DataFrame):
            if len(features_aluno) != 1:
                raise ValueError("features_aluno deve ter exatamente 1 linha.")
            linha = features_aluno.iloc[0]
        else:
            linha = features_aluno

        disciplinas = disciplinas or self._disciplinas_disponiveis()
        registros, alertas = [], []
        referencia = self.referencia_treino or {}

        for disc in disciplinas:
            media = linha.get(f'{disc}_media', np.nan)
            std = linha.get(f'{disc}_std', np.nan)
            tendencia = linha.get(f'{disc}_tendencia', np.nan)
            razao = linha.get(f'{disc}_razao_ultimas_primeiras', np.nan)
            volat = linha.get(f'{disc}_volatilidade_temporal', np.nan)
            quedas = linha.get(f'{disc}_max_quedas_seguidas', np.nan)
            qtd = linha.get(f'{disc}_qtd_notas', np.nan)

            if pd.isna(media):
                nivel = 'SEM NOTAS'
            elif media < nota_minima:
                nivel = 'BAIXA'
            elif media < nota_boa:
                nivel = 'MÉDIA'
            else:
                nivel = 'ALTA'

            if pd.isna(tendencia):
                tend_label = 'N/D'
            elif tendencia > limiar_tendencia:
                tend_label = 'MELHORANDO'
            elif tendencia < -limiar_tendencia:
                tend_label = 'PIORANDO'
            else:
                tend_label = 'ESTÁVEL'

            percentil = np.nan
            if f'{disc}_media' in referencia:
                percentil = self._percentil_por_quantis(
                    media, referencia[f'{disc}_media']
                )

            queda_int = int(quedas) if not pd.isna(quedas) else 0
            prioridade = 0
            if nivel == 'BAIXA':
                prioridade += 40
            elif nivel == 'MÉDIA':
                prioridade += 20
            if tend_label == 'PIORANDO':
                prioridade += 30
            elif tend_label == 'ESTÁVEL' and not pd.isna(media) and media < nota_minima:
                prioridade += 10
            prioridade += min(queda_int, 4) * 5
            prioridade = max(0, min(100, prioridade))

            registros.append({
                'disciplina': disc,
                'media': media,
                'std': std,
                'tendencia': tendencia,
                'razao_ultimas_primeiras': razao,
                'volatilidade_temporal': volat,
                'max_quedas_seguidas': queda_int,
                'qtd_notas': int(qtd) if not pd.isna(qtd) else 0,
                'nivel': nivel,
                'tendencia_label': tend_label,
                'percentil_coorte_treino': percentil,
                'prioridade_intervencao': prioridade,
            })

            if nivel == 'BAIXA' and tend_label == 'PIORANDO':
                alertas.append(f"[URGENTE] {disc}: nota baixa E em queda")
            elif nivel == 'BAIXA':
                alertas.append(f"[ATENÇÃO] {disc}: nota baixa")
            elif tend_label == 'PIORANDO':
                alertas.append(f"[OBSERVAÇÃO] {disc}: trajetória de queda")

        df_diag = pd.DataFrame(registros).sort_values(
            'prioridade_intervencao', ascending=False
        ).reset_index(drop=True)

        return {'diagnostico': df_diag, 'alertas': alertas}

    # ============================================================
    # MELHORIA 3 — SIMULAÇÃO CONTRAFACTUAL + META DE APROVAÇÃO
    # ============================================================
    def simular_cenarios_contrafactuais(self, df_alunos, aluno_idx=0,
                                        disciplinas_alvo=None, deltas=None,
                                        teto_nota=None):
        """
        "E se a nota desta disciplina subisse X pontos?"
        Altera notas BRUTAS, re-engenharia features e re-prevê.
        """
        disciplinas = disciplinas_alvo or self._disciplinas_disponiveis()
        deltas = list(deltas) if deltas is not None else [0.5, 1.0, 1.5, 2.0]

        linha = df_alunos.iloc[[aluno_idx]].copy()

        X_orig, _ = self._montar_features_previsao(linha)
        _, _, score_orig = self._predizer_score(X_orig)
        s_orig = float(score_orig[0])
        threshold = self._threshold_efetivo()
        passou_orig = s_orig >= threshold

        resultados = []
        for disc in disciplinas:
            cols_disc = [c for c in self.colunas_notas
                         if re.match(r'#' + re.escape(disc) + r'#', c)]
            if not cols_disc:
                continue
            for delta in deltas:
                nova = linha.copy()
                tem_nota = False
                for col in cols_disc:
                    val = nova.iloc[0][col]
                    if pd.notna(val) and val >= 0:
                        novo = val + delta
                        if teto_nota is not None:
                            novo = min(novo, teto_nota)
                        nova.iloc[0, nova.columns.get_loc(col)] = novo
                        tem_nota = True

                if not tem_nota:
                    resultados.append({
                        'disciplina': disc, 'delta_nota': delta,
                        'score_original': s_orig, 'score_novo': np.nan,
                        'delta_score': np.nan, 'cruza_threshold': False,
                        'observacao': 'sem notas na disciplina',
                    })
                    continue

                X_novo, _ = self._montar_features_previsao(nova)
                _, _, s_novo = self._predizer_score(X_novo)
                s_new = float(s_novo[0])
                resultados.append({
                    'disciplina': disc, 'delta_nota': delta,
                    'score_original': s_orig, 'score_novo': s_new,
                    'delta_score': s_new - s_orig,
                    'cruza_threshold': (not passou_orig) and (s_new >= threshold),
                })

        return {
            'threshold': threshold,
            'score_original': s_orig,
            'passou_original': passou_orig,
            'resultados': pd.DataFrame(resultados),
        }

    def meta_para_aprovar(self, df_alunos, aluno_idx=0, disciplinas_alvo=None,
                          delta_max=5.0, passo=0.5, teto_nota=None):
        """
        Quantos pontos cada disciplina precisaria subir (em média) para
        o score_final cruzar o threshold salvo? None se inviável.
        """
        disciplinas = disciplinas_alvo or self._disciplinas_disponiveis()

        linha = df_alunos.iloc[[aluno_idx]].copy()
        X_orig, _ = self._montar_features_previsao(linha)
        _, _, score_orig = self._predizer_score(X_orig)
        threshold = self._threshold_efetivo()

        metas = []
        for disc in disciplinas:
            cols_disc = [c for c in self.colunas_notas
                         if re.match(r'#' + re.escape(disc) + r'#', c)]
            delta_min = None
            if not cols_disc:
                metas.append({'disciplina': disc, 'delta_minimo_pontos': None})
                continue
            for delta in np.arange(passo, delta_max + passo, passo):
                nova = linha.copy()
                aplicou = False
                for col in cols_disc:
                    val = nova.iloc[0][col]
                    if pd.notna(val) and val >= 0:
                        novo = val + delta
                        if teto_nota is not None:
                            novo = min(novo, teto_nota)
                        nova.iloc[0, nova.columns.get_loc(col)] = novo
                        aplicou = True
                if not aplicou:
                    break
                X_novo, _ = self._montar_features_previsao(nova)
                _, _, s_novo = self._predizer_score(X_novo)
                if float(s_novo[0]) >= threshold:
                    delta_min = round(float(delta), 2)
                    break
            metas.append({'disciplina': disc, 'delta_minimo_pontos': delta_min})

        return {
            'threshold': threshold,
            'score_original': float(score_orig[0]),
            'metas': pd.DataFrame(metas),
        }

    # ============================================================
    # RELATÓRIO CONSOLIDADO
    # ============================================================
    def relatorio_aluno_completo(self, df_alunos, aluno_idx=0,
                                 top_k=8, disciplinas=None):
        """Previsão + incerteza + SHAP + diagnóstico + contrafactual + meta."""
        X, _ = self._montar_features_previsao(df_alunos)
        prob_pu, prob_oneclass, score_final = self._predizer_score(X)
        threshold = self._threshold_efetivo()

        incerteza = abs(float(prob_pu[aluno_idx]) - float(prob_oneclass[aluno_idx]))

        features_brutas = self._features_brutas(df_alunos)

        return {
            'aluno_idx': aluno_idx,
            'indice_original': X.index[aluno_idx],
            'previsao': {
                'prob_pu': float(prob_pu[aluno_idx]),
                'prob_oneclass': float(prob_oneclass[aluno_idx]),
                'score_final': float(score_final[aluno_idx]),
                'threshold': threshold,
                'classificacao': ('APROVÁVEL'
                                  if float(score_final[aluno_idx]) >= threshold
                                  else 'RISCO DE REPROVAÇÃO'),
                'incerteza_modelos': incerteza,
                'flag_revisao_manual': bool(incerteza > 0.3),
            },
            'shap': self.explicar_aluno(df_alunos, aluno_idx,
                                        top_k=top_k, disciplinas=disciplinas),
            'diagnostico': self.diagnosticar_disciplinas(
                features_brutas.iloc[[aluno_idx]],
                disciplinas=disciplinas,
            ),
            'contrafactual': self.simular_cenarios_contrafactuais(
                df_alunos, aluno_idx, disciplinas_alvo=disciplinas,
            ),
            'meta': self.meta_para_aprovar(df_alunos, aluno_idx,
                                           disciplinas_alvo=disciplinas),
        }


# ============================================================
# EXEMPLO DE USO
# ============================================================
if __name__ == '__main__':
    # 0. Carregar dados (mesmas colunas do treino)
    # df = pd.read_csv('Dados_Tratados_20261121_1435_1ano.csv',
    #                  sep=';', low_memory=False)

    # ============================================================
    # TREINAMENTO — TRAIN MODEL
    # ============================================================
    # anos possíveis: '1', '2', '3', '1_2', '2_3', '1_2_3'
    treinador = TrainModel(ano_letivo='1')

    # df_sub = TrainModel.subamostrar_por_proporcao(df, ratio=10, random_state=42)

    # artefatos, metricas = treinador.train(
    #     df_sub,
    #     use_sample_weight=True,
    #     k_ultimas=2,          # ativa features temporais (diagnóstico completo)
    #     usar_pso=True,
    #     modelos_pso=['xgboost'],
    #     n_particulas=10,
    #     iteracoes_pso=60,
    #     otimizar_ocsvm=True,
    #     n_jobs=-1,
    #     n_jobs_pso=-1,
    #     cv_splits_pso=3,
    #     cv_splits_final=5,
    #     otimizar_threshold_do_modelo=True,
    # )

    # treinador.registrar_historico(metricas)
    # resultado = treinador.promover_release()

    # ============================================================
    # PREVISÃO — MODEL PREDICT
    # ============================================================
    previsor = ModelPredict(ano_letivo='1', preferir_release=True)

    # previsao = previsor.prever(df, retornar_features=False)
    # relatorio = previsor.relatorio_aluno_completo(df, aluno_idx=0)
    # print(relatorio['previsao'])
    pass
