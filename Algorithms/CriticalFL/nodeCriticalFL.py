# nodeCriticalFL.py

from federatedFrameW.fnode.nodeCentralizedPerFL import nCentralizedPerFL

class nCriticalFL(nCentralizedPerFL):
    '''
    CriticalFL node.

    Orchestrates the local client's participation in a training round.

    kwargs:
        - id: node id
        - fglobals: global calculations object
        - flocals: local calculations object
        - hyperparameters: dictionary of hyperparameters
    '''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def train_round(self, *args, **kwargs):
        """
        Overrides the base training round to handle the upload of the model and its mask.
        """
        # 1. Download global model from the server (handled by the framework)
        # self.local.set_model_parameters(self.global.get_model_parameters())
        self.local.set_model_parameters(self.global_model.get_model_parameters())

        # 2. Perform local training
        self.local.train()

        # 3. Get the updated model parameters, the calculated mask, and the client's dataset size
        local_params = self.local.get_model_parameters()
        local_mask = self.local.calculate_mask()
        datasize = self.local.get_datasize()

        # 4. Upload the tuple (parameters, mask, datasize) to the server
        self.upload((local_params, local_mask, datasize))