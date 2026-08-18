# globalCriticalFL.py

import torch
from federatedFrameW.base.fglobalbase import gbase

class gCriticalFL(gbase):
    '''
    Global Class for CriticalFL algorithm.

    Manages server-side operations like aggregation and client selection dynamics.

    kwargs:
        - id: id of the global server
        - model: a deepcopy of the calculation model
        - hyperparams:
            - delta: float, threshold for the CLP condition (δ)
            - initial_clients: int, initial number of clients to select
            - total_clients: int, total number of clients (M)
            - min_clients: int, minimum number of clients to select
    '''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.delta = self.hyperparams.get('delta', 0.1)
        self.num_selected_clients = self.hyperparams.get('initial_clients', 20)
        self.min_clients = self.hyperparams.get('min_clients', 5)

        # 如果没有传 total_clients，就用候选客户端数
        self.total_clients = self.hyperparams.get('total_clients')
        if self.total_clients is None and hasattr(self, "candidate_locals"):
            self.total_clients = len(self.candidate_locals)

        self.fgn_t_minus_1 = 0.0
        self.fgn_t = 0.0
        self.previous_global_model_params = [param.clone().detach() for param in self.model.parameters()]

    def sample_locals(self):
        """Selects a subset of clients for the current round based on the dynamic client count."""
        num_to_select = int(round(self.num_selected_clients))
        self.sampled_locals = self.select_locals_uniform(num_aggregate_locals=num_to_select)
        return self.sampled_locals

    def set_model_parameters(self, new_params):
        """
        Set the global model parameters from a list of tensors.
        """
        for param, new_param in zip(self.model.parameters(), new_params):
            param.data = new_param.data.clone()

    
    
    def aggregate_parameters(self, local_models_and_masks, **kwargs):
        """
        Aggregates local models from clients.
        - Checks the CLP condition based on FGN.
        - Applies masked aggregation if in CLP, otherwise standard FedAvg.
        - Updates the number of clients for the next round.
        """
        # Unpack the received data
        local_params_list, local_masks_list, local_datasizes = zip(*local_models_and_masks)
        total_data_size = sum(local_datasizes)

        # --- FGN and CLP Check (Line 5) ---
        # Calculate FGN(t) using θ^(t) and θ^(t-1)
        current_params_t = [param.clone().detach() for param in self.model.parameters()]
        global_update_vec = torch.cat([
            (cur_t - prev_t_minus_1).view(-1) 
            for cur_t, prev_t_minus_1 in zip(current_params_t, self.previous_global_model_params)
        ])
        self.fgn_t = torch.norm(global_update_vec).item()

        relative_change = 0.0  # 初始化，避免未定义
        # Check the CLP condition
        is_clp = False
        if self.fgn_t_minus_1 > 1e-9: # Avoid division by zero on the first rounds
            relative_change = (self.fgn_t - self.fgn_t_minus_1) / self.fgn_t_minus_1
            if relative_change >= self.delta:
                is_clp = True
        
        # --- Aggregation and Client Count Update ---
        new_global_params = [torch.zeros_like(param) for param in self.model.parameters()]

        if is_clp:
            print(f"--- Round in Critical Learning Period (CLP). Relative FGN change: {relative_change:.4f} >= {self.delta} ---")
            # Masked aggregation (Line 7)
            for client_params, client_mask, datasize in zip(local_params_list, local_masks_list, local_datasizes):
                weight = datasize / total_data_size
                for g_param, c_param, c_mask in zip(new_global_params, client_params, client_mask):
                    g_param.data += (c_param.data * c_mask.data) * weight
            
            # Double clients for the next round (Line 8)
            self.num_selected_clients = min(2 * self.num_selected_clients, self.total_clients)
        else:
            print(f"--- Round in standard period. Relative FGN change: {relative_change:.4f} < {self.delta} ---")
            # Standard FedAvg aggregation (Line 10)
            for client_params, datasize in zip(local_params_list, local_datasizes):
                weight = datasize / total_data_size
                for g_param, c_param in zip(new_global_params, client_params):
                    g_param.data += c_param.data * weight

            # Halve clients for the next round (Line 12)
            self.num_selected_clients = max(int(0.5 * self.num_selected_clients), self.min_clients)
        
        # Update the global model with aggregated parameters
        self.set_model_parameters(new_global_params)
        
        # --- Prepare for the next round ---
        # The current model becomes the "previous" model for the next round
        self.previous_global_model_params = current_params_t
        # The current FGN becomes the "previous" FGN for the next round
        self.fgn_t_minus_1 = self.fgn_t
        
        print(f"Next round will select {int(round(self.num_selected_clients))} clients.")