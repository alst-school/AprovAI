import re
import os
import time
from pathlib import Path

import unicodedata
import numpy as np
from datetime import datetime
from typing import List, Dict

import pandas as pd


RELEASE_MODELS = os.getcwd() + os.sep + 'models' + os.sep + 'releases'
SUBJECTS = ['biologia', 'fisica', 'quimica', 'matematica', 'portugues', 'producaotextual', 'humanidades']
UNITS = [1, 2, 3]


def extract_academic_years(df: pd.DataFrame) -> List[int]:
    # 1. Extrai os números que vêm logo após "#_" e antes do próximo "_"
    extracted_years = df.columns.str.extract(r'#_(\d+)_')[0]
    # 2. Remove valores nulos (colunas que não seguem o padrão), converte para inteiro e pega os únicos
    academic_years = list(map(int, sorted(extracted_years.dropna().astype(int).unique().tolist())))
    #print(f'anos letivos = {academic_years}')

    return academic_years


def extract_academic_years_from_dict(data: dict) -> list[int]:
    subjects_list = data.get("discipllinas") or data.get("disciplinas", [])
    academic_years = sorted({
        item["ano_ensino"]
        for item in subjects_list
        if "ano_ensino" in item and item["ano_ensino"] is not None
    })

    return academic_years


def academic_years_to_string_sufix(academic_years: List[int]) -> str:
    string_years = '_'.join(map(str, academic_years))
    string_years += 'anos' if len(string_years) > 1 else 'ano'
    # print(f'anos_ensino = {string_years}')

    return string_years


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def json_to_dataframe(dados: dict) -> pd.DataFrame:
    registro = {}

    # Lê 'discipllinas' (como no JSON) ou 'disciplinas' como fallback
    disciplinas = dados.get("discipllinas") or dados.get("disciplinas", [])

    for item in disciplinas:
        disciplina_sem_acento = remover_acentos(item["disciplina"]).lower().strip()
        ano = item["ano_ensino"]

        for avaliacao in item["avaliacoes"]:
            unid = avaliacao["uni"]

            for chave, nota in avaliacao.items():
                if chave != "uni":
                    coluna = f"#{disciplina_sem_acento}#_{ano}_{chave}_{unid}uni"
                    registro[coluna] = nota

    return pd.DataFrame([registro]).fillna(np.nan, inplace=True)


def dataframe_to_json(linha: pd.Series) -> dict:
    # Expressão regular para extrair: disciplina, ano_ensino, tipo_av (av1, av2...), unid
    padrao = re.compile(r'^#([^#]+)#_(\d+)_(av\d+)_(\d+)uni$')

    agrupado = {}

    for coluna, valor in linha.items():
        match = padrao.match(coluna)
        if not match:
            continue

        disc_raw, ano_str, tipo_av, unid_str = match.groups()
        ano = int(ano_str)
        unid = int(unid_str)

        # Converte NaN do Pandas de volta para None (que vira null no JSON)
        nota = None if pd.isna(valor) else float(valor)

        nome_disciplina = disc_raw
        chave_disc = (nome_disciplina, ano)

        if chave_disc not in agrupado:
            agrupado[chave_disc] = {
                "disciplina": nome_disciplina,
                "ano_ensino": ano,
                "avaliacoes": {}
            }

        if unid not in agrupado[chave_disc]["avaliacoes"]:
            agrupado[chave_disc]["avaliacoes"][unid] = {"uni": unid}

        agrupado[chave_disc]["avaliacoes"][unid][tipo_av] = nota

    # Converte os dicionários internos de avaliações em listas ordenadas por unidade
    resultado_disciplinas = []
    for item in agrupado.values():
        lista_avaliacoes = [
            item["avaliacoes"][u] for u in sorted(item["avaliacoes"].keys())
        ]
        resultado_disciplinas.append({
            "disciplina": item["disciplina"],
            "ano_ensino": item["ano_ensino"],
            "avaliacoes": lista_avaliacoes
        })

    return {"discipllinas": resultado_disciplinas}


def extrair_versao(nome_arquivo: str) -> int:
    match = re.search(r'^v(\d+)_', nome_arquivo, re.IGNORECASE)
    return int(match.group(1)) if match else -1


def get_default_model_for_input_data(df: pd.DataFrame):
    """
    Função para determinar o modelo padrão a ser usado com base nos dados de entrada.
    Esta função analisa as colunas do DataFrame e retorna o nome do modelo apropriado.

    Args:
        df (pd.DataFrame): DataFrame contendo os dados de entrada.
    Returns: modelo preditivo mais apropriado para os dados de entrada.
    """
    years = extract_academic_years(df)
    academic_years = academic_years_to_string_sufix(years)
    releases_dir = Path(RELEASE_MODELS)
    models = [f.name for f in releases_dir.glob(f'*{academic_years}.pkl') if f.is_file()]
    sorted_models = sorted(models, key=extrair_versao, reverse=True)
    # print(sorted_models)

    return sorted_models[0]


class RegisterProcessingTime:
    def __init__(self, label: str = 'Treinamento iniciado em:'):
        self.__start_label = label
        self.__start_at = None
        self.__start_time = None

    def register_starting(self):
        self.__start_at = datetime.now()
        self.__start_time = time.monotonic()
        print(f" {self.__start_label} {self.__start_at.strftime('%d/%m/%Y %H:%M:%S')}\n")


    def register_finished(self, label1: str = 'Treinamento concluído em', label2: str = 'Tempo total decorrido'):
        if self.__start_at is None:
            self.register_starting()
        # 2. Registra o tempo final
        end_at = time.monotonic()
        end_time = datetime.now()

        # 3. Calcula o tempo total decorrido em segundos
        sum_seconds = end_at - self.__start_time

        # 4. Converte os segundos em Horas, Minutos e Segundos
        hours = int(sum_seconds // 3600)
        minutes = int((sum_seconds % 3600) // 60)
        seconds = sum_seconds % 60

        # 5. Exibe os resultados
        print("-" * 50)
        print(f" {label1}: {end_time.strftime('%d/%m/%Y %H:%M:%S')}")
        print(f" {label2}: {hours}h {minutes}m {seconds:.2f}s")
        print("-" * 50)



def create_mocked_bulletin_json(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Função para criar um boletim falso a partir de um DataFrame de entrada.
    Esta função gera um novo DataFrame com colunas de notas fictícias para cada disciplina e ano de ensino.

    Args:
        df (pd.DataFrame): DataFrame contendo os dados de entrada.
    Returns:
        List[Dict[str, str]]: Lista de dicionários representando o boletim falso.
    """
    fake_boletim = []
    amostra_aprovados = df[df['aprovado'] == 1].sample(n=5).copy()
    amostra_reprovados = df[df['aprovado'] == 0].sample(n=5).copy()
    for i in range(5):
        bulletin = dataframe_to_json(amostra_aprovados.iloc[i])
        fake_boletim.append(bulletin)
        bulletin = dataframe_to_json(amostra_reprovados.iloc[i])
        fake_boletim.append(bulletin)

    return fake_boletim


def fill_input_data(input_data: dict) -> dict:
    # 1. Builds the complete empty structure (with None) and a fast-lookup index O(1)
    subjects_list = []
    lookup_index = {}  # Key: (disciplina, ano_ensino, uni) -> reference to unit dict
    academic_years = extract_academic_years_from_dict(input_data)

    for subject in SUBJECTS:
        for year in academic_years:
            evaluations = []
            for unit in UNITS:
                unit_block = {"uni": unit, "av1": None, "av2": None, "av3": None}
                evaluations.append(unit_block)
                lookup_index[(subject, year, unit)] = unit_block

            subjects_list.append({
                "disciplina": subject,
                "ano_ensino": year,
                "avaliacoes": evaluations
            })

    final_structure = {"discipllinas": subjects_list}

    # 2. Populates values from input_data (if provided)
    if input_data:
        input_items = input_data.get("discipllinas") or input_data.get("disciplinas", [])

        for item in input_items:
            subject = item.get("disciplina")
            year = item.get("ano_ensino")

            for evaluation in item.get("avaliacoes", []):
                unit = evaluation.get("uni") if "uni" in evaluation else evaluation.get("unid")
                target_block = lookup_index.get((subject, year, unit))

                if target_block:
                    for key in ("av1", "av2", "av3"):
                        if key in evaluation and evaluation[key] is not None:
                            target_block[key] = evaluation[key]

    return final_structure