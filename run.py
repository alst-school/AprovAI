import os
from typing import List

from core.utils import json_to_dataframe
from data_processing.data_processing import DataProcessing
from pipeline.pipeline import run_pipeline
from prediction import predict_approval, predict_approval_from_json
from src.train_data.trainer import train_model, train_batch, list_models


def teste_tratamento(segment: str, fit_with_clustering: bool = False):
    data_processing = DataProcessing()
    arquivos = [
        ('2023 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2023.csv')
        ,('2024 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2024.csv')
        ,('2025 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2025.csv')
    ]
    data_processing.process_data(arquivos, verbose=True, segments=[segment], fit_with_clustering=fit_with_clustering)


def teste_varios_tratamentos(segments: List[str] = ['1', '1-2'], fit_with_clustering: bool = False):
    data_processing = DataProcessing()
    arquivos = [
        ('2023 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2023.csv')
        , ('2024 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2024.csv')
        , ('2025 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2025.csv')
    ]
    data_processing.process_data(arquivos, verbose=True, segments=segments, fit_with_clustering=fit_with_clustering)


def teste_treinamento():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    train_model(df)


def testar_train_batch():
    arquivos: List[str] = [
        'Dados_Tratados_20261121_1435_1ano.csv'
        , 'Dados_Tratados_20261121_1435_2ano.csv'
        , 'Dados_Tratados_20261121_1435_3ano.csv'
        , 'Dados_Tratados_20261121_1435_1_2ano.csv'
    ]
    train_batch(arquivos)


import unicodedata
import pandas as pd

dados_json = {
    "discipllinas": [
        {
            "disciplina": "biologia",
            "ano_ensino": 1,
            "avaliacoes": [
                {"uni": 1, "av1": 7.0, "av2": 8.5, "av3": 8.0},
                {"uni": 2, "av1": 8.0, "av2": 9.5, "av3": 7.0},
                {"uni": 3, "av1": 9.0, "av2": 7.5, "av3": None}
            ]
        },
        {
            "disciplina": "matemática",
            "ano_ensino": 2,
            "avaliacoes": [
                {"uni": 1, "av1": 7.0, "av2": 8.5, "av3": 8.0},
                {"uni": 2, "av1": 8.0, "av2": 9.5, "av3": 7.0},
                {"uni": 3, "av1": 9.0, "av2": 7.5, "av3": None}
            ]
        }
    ]
}


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def converter_json_para_df(dados: dict) -> pd.DataFrame:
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


import re
import json
import numpy as np
import pandas as pd

# Exemplo de DataFrame de entrada (mesmo formato gerado anteriormente)
dados_entrada = {
    '#biologia#_1_av1_1uni': [7.0],
    '#biologia#_1_av2_1uni': [8.5],
    '#biologia#_1_av3_1uni': [8.0],
    '#biologia#_1_av1_2uni': [8.0],
    '#biologia#_1_av2_2uni': [9.5],
    '#biologia#_1_av3_2uni': [7.0],
    '#biologia#_1_av1_3uni': [9.0],
    '#biologia#_1_av2_3uni': [7.5],
    '#biologia#_1_av3_3uni': [np.nan],
    '#matematica#_1_av1_1uni': [7.0],
    '#matematica#_1_av2_1uni': [8.5],
    '#matematica#_1_av3_1uni': [8.0],
    '#matematica#_1_av1_2uni': [8.0],
    '#matematica#_1_av2_2uni': [9.5],
    '#matematica#_1_av3_2uni': [7.0],
    '#matematica#_1_av1_3uni': [9.0],
    '#matematica#_1_av2_3uni': [7.5],
    '#matematica#_1_av3_3uni': [np.nan]
}
df = pd.DataFrame(dados_entrada)


def dataframe_para_json(linha: pd.Series) -> dict:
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

def testar_json_to_dataframe():
    print(list_models())
    df = converter_json_para_df(dados_json)
    # Exibindo as colunas e os valores atribuídos
    print(df.T)

def testar_dataframe_para_json():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    resultado_dict = dataframe_para_json(df.iloc[0])
    json_final = json.dumps(resultado_dict, indent=4, ensure_ascii=False)
    print(json_final)


def testar_predict_aproval():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1_2ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')#1ano=586, 842, 980, 1571
    from prediction import predict_approval
    #print(df.iloc[586].T)
    df_result = predict_approval(df.iloc[596], return_features=False, simplify=True)
    # print(type(df_result))
    print(df_result)


def testar_buscar_modelo_padrao_para_dados():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    from core.utils import get_default_model_for_input_data
    modelo_padrao = get_default_model_for_input_data(df)
    print(f'Modelo padrão para os dados: {modelo_padrao}')


def testar_create_mocked_bulletin_json():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    from core.utils import create_mocked_bulletin_json
    boletim_falso = create_mocked_bulletin_json(df)
    print(json.dumps(boletim_falso, indent=4, ensure_ascii=False))


def testar_fake_bulletin_json():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1_2ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    from core.utils import create_mocked_bulletin_json
    boletim_falso = create_mocked_bulletin_json(df)
    for item in boletim_falso:
        bulletin = json_to_dataframe(item)
        df_result, features = predict_approval(bulletin.iloc[0], return_features=True)
        print(df_result.T)

def testar_predict_approval_from_json():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1_2ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    from core.utils import create_mocked_bulletin_json
    boletim_falso = create_mocked_bulletin_json(df)
    for item in boletim_falso:
        df_result, features = predict_approval_from_json(item, return_features=True)
        print(df_result.T)


def testar_run_pipline():
    arquivos = [
        ('2023 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2023.csv')
        , ('2024 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2024.csv')
        , ('2025 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2025.csv')
    ]
    run_pipeline(arquivos, verbose=True, segments=['1', '2', '3', '1-2', '2-3', '1-2-3'],
                 pso_particles=5, pso_iterations=60)


def testar_fill_input_data():
    from core.utils import fill_input_data
    dados_json = {
        "discipllinas": [
            {
                "disciplina": "biologia",
                "ano_ensino": 1,
                "avaliacoes": [
                    {"uni": 1, "av1": 7.0, "av2": 8.5, "av3": 8.0},
                    {"uni": 2, "av1": 8.0, "av2": None, "av3": None},
                ]
            },
            {
                "disciplina": "matematica",
                "ano_ensino": 2,
                "avaliacoes": [
                    {"uni": 1, "av1": 7.0, "av2": 8.5, "av3": 8.0},
                    {"uni": 2, "av1": 8.0, "av2": 9.5, "av3": 7.0},
                    {"uni": 3, "av1": 9.0, "av2": None, "av3": None}
                ]
            }
        ]
    }
    resultado = fill_input_data(dados_json)
    print(json.dumps(resultado, indent=4))


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # test_segment()
    # teste_tratamento(segment='1-2-3', fit_with_clustering=True)
    # teste_varios_tratamentos(segments=['1', '2', '3', '1-2', '1-2-3'], fit_with_clustering=True)
    # teste_treinamento()
    # testar_train_batch()
    # testar_json_to_dataframe()
    # testar_dataframe_para_json()
    # testar_buscar_modelo_padrao_para_dados()
    # testar_create_mocked_bulletin_json()
    # testar_fake_bulletin_json()
    # testar_predict_approval_from_json()
    # testar_predict_aproval()
    testar_run_pipline()
    # testar_fill_input_data()
