import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import List

class Cluster:

    def load_dataset(self, filename: str) -> pd.DataFrame:
        df = pd.read_csv(filename, sep=';', encoding='cp1252')
        # 2. Remover a coluna 'aprovado' para o treinamento
        if 'aprovado' in df.columns:
            df_features = df.drop(columns=['aprovado'])
        else:
            df_features = df.copy()

        return df_features

    def __prepare_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        # 3. Pré-processamento: Padronização
        # Fundamental para algoritmos baseados em distância como o K-Means
        scaler = StandardScaler()
        dados_padronizados = scaler.fit_transform(df)

        return dados_padronizados

    def __cluster_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        # Opcional: Como o dataset utiliza -1.0 para dados ausentes/não aplicáveis,
        # K-Means tratará isso como um número real na distância euclidiana.
        # Para a execução direta solicitada, manteremos os dados como estão.

        if 'aprovado' in df.columns:
            df_features = df.drop(columns=['aprovado'])
        else:
            df_features = df.copy()

        # 3. Pré-processamento: Padronização
        # Fundamental para algoritmos baseados em distância como o K-Means
        dados_padronizados = self.__prepare_dataset(df_features)

        # 4. Aplicar o algoritmo K-Means++
        # Definimos k=5 como exemplo inicial. O init='k-means++' garante melhor convergência.
        kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init='auto')
        clusters_predict = kmeans.fit_predict(dados_padronizados)

        # 5. Criar a coluna 'cluster' contendo o número do cluster agrupado
        df['cluster'] = clusters_predict

        return df

    def __get_aproved_clusters(self, df: pd.DataFrame) -> List[int]:
        resumo = (
            df.groupby("cluster", as_index=False)
            .agg(registros=("aprovado", "size"), aprovados=("aprovado", "sum"))
            .astype({"registros": int, "aprovados": int})
            .sort_values(["aprovados", "registros"], ascending=[False, False])
        )

        top2 = resumo.head(2)
        return top2["cluster"].astype(int).tolist()

    def __update_aproved_columns(self, df: pd.DataFrame, clusters: List[int]) -> pd.DataFrame:
        df.loc[df['cluster'].isin(clusters), 'aprovado'] = 1

        return df.drop(columns=['cluster'])

    def process_dataset(self, filename: str) -> pd.DataFrame:
        df = self.load_dataset(filename)
        df_predict = self.__cluster_predict(df)
        clusters = self.__get_aproved_clusters(df_predict)
        df = self.__update_aproved_columns(df, clusters)

        return df

    def get_best_k(self, df: pd.DataFrame) -> List[int]:
        resumos = []
        for k in range(2, 100):
            df_predict = self.__cluster_predict(df)
            resumo = (
                df_predict.groupby("cluster", as_index=False)
                .agg(registros=("aprovado", "size"), aprovados=("aprovado", "sum"))
                .astype({"registros": int, "aprovados": int})
                .sort_values(["aprovados", "registros"], ascending=[False, False])
            )
            resumos.append(resumo)


    def fit_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df_predict = self.__cluster_predict(df)
        clusters = self.__get_aproved_clusters(df_predict)
        df = self.__update_aproved_columns(df, clusters)

        return df

    def plot_clusters(self, df: pd.DataFrame):
        # 6. Redução de dimensionalidade (PCA) para permitir a exibição do gráfico em 2D
        pca = PCA(n_components=2)
        componentes_pca = pca.fit_transform(self.__prepare_dataset(df))

        # Adicionamos os eixos X e Y temporariamente ao DataFrame para facilitar o plot
        df['PCA_X'] = componentes_pca[:, 0]
        df['PCA_Y'] = componentes_pca[:, 1]

        # 7. Gerar o gráfico de dispersão visualizando a separação
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            x='PCA_X',
            y='PCA_Y',
            hue='cluster',
            palette='Set1',
            data=df,
            s=80,
            alpha=0.7
        )

        plt.title('Separação de Clusters usando K-Means++ e Visualização via PCA')
        plt.xlabel('Componente Principal 1')
        plt.ylabel('Componente Principal 2')
        plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show()
