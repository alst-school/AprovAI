import time
from datetime import datetime
from typing import List

import pandas as pd


def extract_academic_years(df: pd.DataFrame) -> List[int]:
    # 1. Extrai os números que vêm logo após "#_" e antes do próximo "_"
    extracted_years = df.columns.str.extract(r'#_(\d+)_')[0]
    # 2. Remove valores nulos (colunas que não seguem o padrão), converte para inteiro e pega os únicos
    academic_years = list(map(int, sorted(extracted_years.dropna().astype(int).unique().tolist())))
    #print(f'anos letivos = {academic_years}')

    return academic_years


def academic_years_to_string_sufix(academic_years: List[int]) -> str:
    string_years = '_'.join(map(str, academic_years))
    string_years += 'anos' if len(string_years) > 1 else 'ano'
    # print(f'anos_ensino = {string_years}')

    return string_years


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
