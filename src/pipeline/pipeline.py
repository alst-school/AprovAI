from typing import List, Tuple

from data_processing.data_processing import DataProcessing
from train_data.trainer import train_batch


def run_pipeline(csv_names: List[Tuple[str, str]], verbose: bool = True,
                 segments: List[str] = ['1', '2', '3', '1-2', '2-3', '1-2-3'],
                 fit_with_clustering: bool = False, pso_particles: int = 10, pso_iterations: int = 100):
    data_processing = DataProcessing()
    filenames = data_processing.process_data(csv_names, verbose=verbose, segments=segments,
                                                  fit_with_clustering=fit_with_clustering)
    # print(f'filenames: {filenames}')
    train_batch(filenames, pso_particles=pso_particles, pso_iterations=pso_iterations)