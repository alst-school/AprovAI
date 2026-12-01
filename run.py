import os

import pandas as pd
from typing import List, Tuple

from data_processing.data_processing import DataProcessing
from train_data.trainer import train_model, train_batch


def teste_tratamento(segment: str = None, fit_with_clustering: bool = False):
    data_processing = DataProcessing()
    arquivos = [
        ('2023 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2023.csv')
        ,('2024 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2024.csv')
        ,('2025 - Boletins.csv', 'Aprovados - MEDICINA - Turma de 2025.csv')
    ]
    data_processing.process_data(arquivos, verbose=True, segment=segment, fit_with_clustering=fit_with_clustering)


def teste_varios_tratamentos(segments: List[str] = ['1', '1-2'], fit_with_clustering: bool = False):
    for segment in segments:
        teste_tratamento(segment=segment, fit_with_clustering=fit_with_clustering)


def teste_treinamento():
    dataset_path = os.getcwd() + os.sep + 'datasets' + os.sep
    df = pd.read_csv(f'{dataset_path}Dados_Tratados_20261121_1435_1ano.csv',
                     sep=';', low_memory=False, encoding='cp1252')
    train_model(df)


def testar_train_batch():
    arquivos: List[str] = [
        'Dados_Tratados_20261121_1435_1ano.csv'
        , 'Dados_Tratados_20261121_1435_2ano.csv'
        , 'Dados_Tratados_20261121_1435_1_2ano.csv'
    ]
    train_batch(arquivos)

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # test_segment()
    # teste_tratamento(segment='1-2-3', fit_with_clustering=True)
    # teste_varios_tratamentos(segments=['1', '2', '3', '1-2', '1-2-3'], fit_with_clustering=True)
    teste_treinamento()
    # testar_train_batch()


