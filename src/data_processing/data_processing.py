import os
import numpy as np
from typing import List, Tuple

import pandas as pd
import re
import unicodedata
import time
from pandas.core.frame import DataFrame
from datetime import datetime

from data_processing.kmeans import Cluster


class DataProcessing:
    __skip_columns = []
    __datasets_path = '/datasets'

    def __init__(self):
        spath = os.getcwd()
        self.__skip_columns = ['mat_alumat', 'nome', 'turma_nome', 'fk_unidade', 'fk_serie', 'materia_nome']
        self.__datasets_path = spath + os.sep + 'datasets' + os.sep
        self.__DISCIPLINAS_MEDICINA = ['biologia', 'fisica', 'quimica', 'matematica', 'portugues', 'producaotextual', 'humanidades']

    def process_data(self, csv_names: List[Tuple[str, str]], verbose: bool = True,
                                        segments: List[str] = ['1', '2', '3', '1-2', '1-2-3'],
                                        fit_with_clustering: bool = False, just_filenames: bool = True) -> List[str]:
        results = []
        for segment in segments:
            _, filename = self.__process_data(csv_names, verbose=verbose, segment=segment,
                                              fit_with_clustering=fit_with_clustering)
            results.append(filename.replace(self.__datasets_path, '') if just_filenames else filename)

        return results

    def __process_data(self, csv_names: List[Tuple[str, str]], verbose: bool = True, segment: str = None,
                     fit_with_clustering: bool = False) -> Tuple[DataFrame, str]:
        """
        :param fit_with_clustering: Se True, ajusta o dataset clusterizando os dados com kmeans e marcando
            os aprovados com base nos clusters. Se False, apenas processa os dados sem ajuste.
        :param csv_names: Lista com os nomes dos arquivos .csv com separador ";" no formato
            [(ano - nome_arquivo_boletim.csv, ano - nome_arquivo_aprovas_medicina.csv)]
        :param verbose: Se True, imprime informações sobre o andamento do processamento
        :param segment: Se True, corta o dataset por anos do ensino médio: 1, 2, 3, 1-2, 1-3
        :return: pandas.DataFrame com os dados dos arquivos .csv com uma coluna adicional [ano]
        """
        horario_inicio = datetime.now()
        tempo_inicio = time.monotonic()
        sufixo = datetime.now().strftime('%Y%m%d_%H%M')
        if verbose:
            print(f" Tratamento iniciado em: {horario_inicio.strftime('%d/%m/%Y %H:%M:%S')}\n")

        df_completo, df_aprovados = self.join_datasets(csv_names)

        df_completo['ano_ensino_medio'] = df_completo['turma_nome'].str[0:1]

        if segment:
            df_completo = self.segment_dataset_by_grade_level(df_completo, sufixo, segment=segment)

        padrao = r'\s+\d+$'
        # mascara = df_filtrado['materia_nome'].str.contains(padrao, regex=True, na=False)
        mascara = df_completo['materia_nome'].str.contains(padrao, regex=True, na=False)

        # DataFrame com número no final
        df_com_numero = df_completo[mascara].copy()
        # DataFrame sem número no final
        df_sem_numero = df_completo[~mascara].copy()
        df_com_numero.rename(columns={'materia_nome': 'materia_com_numero'}, inplace=True)

        # Extrai o número do final da string
        df_com_numero['numero_extraido'] = (
            df_com_numero['materia_com_numero']
            .str.extract(r'\s+(\d+)$')
            .astype(int)
        )

        # Remove a parte "espaço + número" para obter o nome base
        df_com_numero['materia_nome'] = (
            df_com_numero['materia_com_numero']
            .str.replace(r'\s+\d+$', '', regex=True)
        )

        # Mapeia nome → média diretamente
        columns = df_com_numero.columns[df_com_numero.columns.str.lower().str.startswith('av')].tolist()
        mapa_medias = df_com_numero.groupby(['nome', 'materia_nome', 'ano_ensino_medio'])[columns].mean()
        # mapa_medias.head(20)

        df_sem_numero_indexado = df_sem_numero.set_index(['nome', 'materia_nome', 'ano_ensino_medio'])
        df_sem_numero_indexado = df_sem_numero_indexado.sort_index()
        # df_sem_numero_indexado.head()

        df_sem_numero_indexado.update(mapa_medias)

        df_sem_numero_atualizado = df_sem_numero_indexado.reset_index()

        dfv4 = df_sem_numero_atualizado.sort_values(['nome', 'ano_ensino_medio', 'materia_nome'],
                                                    ascending=[True, True, True])
        # colunas_todas_nulas = dfv4.columns[dfv4.isna().all()].tolist()
        # colunas_todas_nulas

        # Transforma todos os valores negativos em np.nan
        colunas_numericas = dfv4.select_dtypes(include='number').columns
        dfv4[colunas_numericas] = dfv4[colunas_numericas].mask(dfv4[colunas_numericas] < 0, np.nan)
        # Remove colunas 100% nulas
        dfv4 = dfv4.dropna(axis=1, how='all')
        # Remove linhas cujas colunas numéricas sejam 100% nulas
        colunas_numericas = dfv4.select_dtypes(include='number').columns
        cols = [c for c in colunas_numericas if c not in self.__skip_columns + ['ano']]
        dfv4 = dfv4.dropna(subset=cols, how='all')

        # print(f'colunas numericas = {cols}')
        # print(dfv4[dfv4['nome'] == 'ALUNA TESTE 2024'])
        # print(dfv4.columns)

        dfv4 = dfv4.fillna(-1)

        # Aplica a normalização
        dfv4['materia_nome'] = dfv4['materia_nome'].apply(self.normalize_name)

        if self.check_for_duplicates_with_different_years(dfv4):
            dfv4 = self.remove_earliest_year(dfv4)
        if self.check_complete_duplicates(dfv4):
            dfv4 = self.remove_complete_duplicates(dfv4)

        dfv5 = dfv4.copy().drop(columns=['ano', 'mat_alumat', 'turma_nome', 'fk_unidade', 'fk_serie'])
        df_tratado = pd.DataFrame()
        df_result = self.convert_rows_to_columns(dfv5)
        df_tratado = pd.concat([df_tratado, df_result], ignore_index=True)

        # print(f'Salvando arquivo de dados...')
        # df_tratado.to_csv('Dados_Tratados_20260901.csv', encoding='cp1252', index=False, sep=';')
        # print(f'Arquivo salvo')

        df_completo = df_tratado

        df_completo['aprovado'] = int(0)
        df_completo.loc[df_completo['nome'].isin(df_aprovados['NOME']), 'aprovado'] = int(1)

        df_completo.fillna(-1, inplace=True)

        disciplinas = ['#' + d + '#' for d in self.__DISCIPLINAS_MEDICINA]
        padrao_disciplinas = "|".join(re.escape(d) for d in disciplinas)
        colunas_filtradas = df_completo.columns[df_completo.columns.str.contains(r"av[123]", case=False, na=False)
            & df_completo.columns.str.contains(padrao_disciplinas, case=False, na=False)
        ].tolist()
        colunas_filtradas.append('aprovado')

        df_completo = df_completo[colunas_filtradas]

        if fit_with_clustering:
            df_completo = Cluster().fit_data(df_completo)
            clustered = '_clustered'
        else:
            clustered = ''

        if segment:
            filename = f'{self.__datasets_path}Dados_Tratados_{sufixo}_{segment.replace('-', '_')}ano{clustered}.csv'
        else:
            filename = f'{self.__datasets_path}Dados_Tratados_{sufixo}{clustered}.csv'

        df_completo.to_csv(filename, encoding='cp1252', index=False, sep=';')

        if verbose:
            n_aprovados = df_completo['aprovado'].value_counts()[1]
            n_reprovados = df_completo.groupby('aprovado').size()[0]
            print(f'Aprovados: {n_aprovados} \nReprovados: {n_reprovados}')

            self.record_processing_time(tempo_inicio)


        return df_completo, filename



    def join_datasets(self, csv_names: List[Tuple[str, str]]) -> Tuple[DataFrame, DataFrame]:
        """
        :param csv_names: Lista com os nomes dos arquivos .csv com separador ";" no formato
         [(ano - nome_arquivo_boletim.csv, ano - nome_arquivo_aprovas_medicina.csv)]
        :return: pandas.DataFrame com os dados dos arquivos .csv com uma coluna adicional [ano]
        """
        df_completo = pd.DataFrame()
        df_aprovados = pd.DataFrame()
        for csv_name in csv_names:
            # Extrai o ano do nome do arquivo
            match = re.match(r'(\d{4}) - (.+)\.csv', csv_name[0])
            if match:
                ano = int(match.group(1))
                df_temp = pd.read_csv(self.__datasets_path + csv_name[0], sep=';')
                df_temp = self.convert_object_with_digits_to_numeric(df_temp)
                df_temp2 = pd.read_csv(self.__datasets_path + csv_name[1], sep=';')
                df_temp['ano'] = ano
                df_completo = pd.concat([df_completo, df_temp], ignore_index=True)
                df_aprovados = pd.concat([df_aprovados, df_temp2], ignore_index=True)
            else:
                print(f"Nome de arquivo inválido: {csv_name}. Esperado: 'ano - nome_arquivo.csv'")

        df_completo['nome'] = df_completo.nome.str.upper()
        cols = ['ano'] + [col for col in df_completo.columns if col != 'ano']
        df_completo = df_completo[cols]
        df_aprovados['NOME'] = df_aprovados.NOME.str.upper()

        return (df_completo, df_aprovados)

    def convert_object_with_digits_to_numeric(self, df: DataFrame, skip_columns=None) -> DataFrame:
        if skip_columns is None:
            skip_columns = self.__skip_columns
        for col in df.select_dtypes(include='object').columns:
            if col not in skip_columns:
                # Substitui vírgula por ponto e remove espaços
                convertida = df[col].astype(str).str.replace(',', '.', regex=False).str.strip()
                convertida = pd.to_numeric(convertida, errors='coerce')
                df[col] = convertida

                # if convertida.notna().all():
                #    df[col] = convertida.astype('float64')
                #    print(f"✅ {col} → float64")
        return df

    def remove_earliest_year(seld, df, col_nome='nome', col_ano_letivo='ano_ensino_medio', col_ano='ano'):
        """
        Remove registros do ano menor quando um aluno tem o mesmo ano_letivo
        em anos diferentes, mantendo apenas o ano mais recente.
        """
        ano_maximo = df.groupby([col_nome, col_ano_letivo])[col_ano].transform('max')
        return df[df[col_ano] == ano_maximo].reset_index(drop=True)

    def remove_complete_duplicates(seld, df: DataFrame):
        df_sem_duplicados = df.drop_duplicates(
            subset=['nome', 'ano_ensino_medio', 'materia_nome', 'ano'],
            keep='last'
        )
        print(f"Registros antes: {len(df)}")
        print(f"Registros depois: {len(df_sem_duplicados)}")
        print(f"Removidos: {len(df) - len(df_sem_duplicados)}")
        return df_sem_duplicados

    def check_for_duplicates_with_different_years(self, df: DataFrame, verbose: bool = False) -> bool:
        # Conta quantos anos distintos cada (nome, ano_letivo) possui
        resumo = (
            df.groupby(['nome', 'ano_ensino_medio'])['ano']
            .nunique()
            .reset_index(name='qtd_anos_distintos')
        )
        alunos_problema = resumo[resumo['qtd_anos_distintos'] > 1]
        if verbose:
            print(alunos_problema)

        return not alunos_problema.empty

    def check_complete_duplicates(self, df: DataFrame, verbose:bool = False) -> bool:
        # Conta quantas vezes cada combinação (nome, ano_ensino_medio, ano) aparece
        resumo = (
            df.groupby(['nome', 'ano_ensino_medio', 'materia_nome', 'ano'])
            .size()
            .reset_index(name='qtd_registros')
        )
        registros_problema = resumo[resumo['qtd_registros'] > 1]
        if verbose:
            print(registros_problema)

        return not registros_problema.empty

    def normalize_name(self, nome: str) -> str:
        # Remove acentos
        nome = unicodedata.normalize('NFKD', nome).encode('ASCII', 'ignore').decode('ASCII')
        # Remove espaços
        nome = nome.replace(' ', '')
        # Garante que comece com letra ou underline (opcional)
        return '#' + nome.lower() + '#'

    def convert_rows_to_columns(self, df: DataFrame, filter_by_name: str = None) -> DataFrame:
        if filter_by_name:
            print(f'Processando dados de {filter_by_name}')
        df_filtrado = df[df['nome'] == filter_by_name] if filter_by_name is not None else df
        # Colunas que NÃO serão concatenadas (chaves)
        colunas_chave = ['nome', 'ano_ensino_medio', 'materia_nome']
        # Colunas de nota (todas as demais)
        colunas_notas = [col for col in df_filtrado.columns if col not in colunas_chave]
        # Derreter, concatenar e pivotar
        df_long = df_filtrado.melt(id_vars=colunas_chave, value_vars=colunas_notas, var_name='coluna',
                                   value_name='valor')
        df_long['nova_coluna'] = df_long['materia_nome'] + '_' + df_long['ano_ensino_medio'] + '_' + df_long['coluna']
        df_long['nova_coluna'] = df_long.nova_coluna.str.lower()

        df_result = df_long.pivot(index='nome', columns='nova_coluna', values='valor')
        df_result.columns.name = None
        df_result = df_result.reset_index()

        return df_result

    def record_processing_time(self, tempo_inicio: float) -> None:
        """
        Registra o tempo de processamento em segundos.
        """
        # 2. Registra o tempo final
        tempo_fim = time.monotonic()
        horario_fim = datetime.now()

        # 3. Calcula o tempo total decorrido em segundos
        segundos_totais = tempo_fim - tempo_inicio

        # 4. Converte os segundos em Horas, Minutos e Segundos
        horas = int(segundos_totais // 3600)
        minutos = int((segundos_totais % 3600) // 60)
        segundos = segundos_totais % 60

        # 5. Exibe os resultados
        print("-" * 50)
        print(f" Treinamento concluído em: {horario_fim.strftime('%d/%m/%Y %H:%M:%S')}")
        print(f" Tempo total decorrido: {horas}h {minutos}m {segundos:.2f}s")
        print("-" * 50)

    def segment_dataset_by_grade_level(self, df: DataFrame, sufixo: str, segment: str = None) -> DataFrame:
        """
        :param df: dataset
        :param sufixo: Valor a ser adicionado ao nome do arquivo de saída
        :param segments: valores que indicam o ano do ensino médio do dataset. ex: '1' = 1o ano, '1-2-3' = 1o, 2o e 3o anos
        :return: dataset segmentado por ano do ensino médio e salvo em arquivos .csv com o sufixo informado
        """
        if segment is None:
            return df

        grade_levels = []
        values = segment.split('-')
        if len(values) == 1:
            grade_levels = [values[0]]
        if len(values) > 1:
            grade_levels = [v for v in values]
        df_segment = df.loc[df['ano_ensino_medio'].isin(grade_levels), :].copy()
        # As linhas abaixo são para teste local.
        # filename = f'{self.__datasets_path}Dados_Tratados_{segment.replace('-', '_')}ano_{sufixo}.csv'
        # df_segment.to_csv(filename, encoding='cp1252', index=False, sep=';')

        return df_segment