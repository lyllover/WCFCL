# trainCriticalFL.py

from Algorithms.CriticalFL.globalCriticalFL import gCriticalFL
from Algorithms.CriticalFL.localCriticalFL import lCriticalFL
from Algorithms.CriticalFL.nodeCriticalFL import nCriticalFL
from federatedFrameW.ftrain.trainCentralizedPerFL import CentralizedPerFL

class CriticalFL(CentralizedPerFL):
    '''
    Main class for the CriticalFL experiment.

    kwargs:
        - dataset: str, the name of the dataset
        - device: torch.device, the device to train the model on
        - model: torch.nn.Module, the origin model for deepcopy
        - name: str, the name of the algorithm
        - hyperparams: dict, the hyperparameters
            - total_epochs: int, total communication rounds (T)
            - local_epochs: int, epochs for local training (E)
            - learning_rate: float (η)
            - initial_clients: int, number of clients at t=0
            - min_clients: int, minimum number of clients after halving
            - delta: float, threshold for CLP condition (δ)
            - mask_percentage: float, percentage of weights to keep in the mask
            ... and other standard hyperparameters like batch_size, model_name, etc.
    '''

    def __init__(self, *args, **kwargs):
        # Set the specific implementations for CriticalFL
        kwargs['lImp'] = lCriticalFL
        kwargs['gImp'] = gCriticalFL
        kwargs['nImp'] = nCriticalFL
        super().__init__(*args, **kwargs)

    def res_file_name(self, tag=''):
        """Generates a descriptive filename for saving experiment results."""
        hp = self.hyperparams
        # Build filename from key hyperparameters
        parts = [
            self.name,
            self.dataset,
            hp.get('model_name', 'model'),
            f"R{hp.get('total_epochs', 200)}",
            f"E{hp.get('local_epochs', 20)}",
            f"lr{hp.get('learning_rate', 5e-2)}",
            f"ic{hp.get('initial_clients', 20)}",
            f"delta{hp.get('delta', 0.1)}",
            f"mask{hp.get('mask_percentage', 0.1)}",
            f"times{self.times}"
        ]
        if tag:
            parts.insert(1, tag)
        return "_".join(map(str, parts)) + ".pt"