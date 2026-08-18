# localCriticalFL.py

import torch
from federatedFrameW.base.flocalbase import lbase
from federatedFrameW.utils.loss_utils import get_loss
from federatedFrameW.utils.optim_utils import get_optimizer

class lCriticalFL(lbase):
    '''
    Local Class for CriticalFL algorithm.

    Performs local training and generates a parameter mask.

    kwargs:
        - id: local id
        - device: torch.device
        - model: a deepcopy of the calculation model
        - hyperparams:
            - batch_size: int
            - local_epochs: int, number of epochs for local training (E)
            - optimizer_name: str
            - loss_name: str
            - learning_rate: float (η)
            - mask_percentage: float, percentage of parameters to keep in the mask
    '''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_percentage = self.hyperparams.get('mask_percentage', 0.1)

    def gen_loss(self):
        return get_loss(self.loss_name)()

#     added
    def gen_optimizer(self):
        # SGD/Adam 等优化器支持的参数
        valid_keys = {"lr", "momentum", "dampening", "weight_decay", "nesterov", 
                      "eps", "betas", "amsgrad"}  # 包含SGD和Adam常用参数

        # 过滤出合法的参数
        optim_params = {k: v for k, v in self.hyperparams.items() if k in valid_keys}

        # 适配 main_fl.py：把 learning_rate 转换成 lr
        if "learning_rate" in self.hyperparams and "lr" not in optim_params:
            optim_params["lr"] = self.hyperparams["learning_rate"]

        return get_optimizer(self.hyperparams.get("optimizer_name", "SGD"))(
            self.model.parameters(), **optim_params
        )

    def train(self):
        """Performs standard local training (line 4 of the algorithm)."""
        LOSS = 0
        self.model.train()
        for _ in range(1, self.local_epochs + 1):
            for X, y in self.trainloader:
                X, y = X.to(self.device), y.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(X)
                loss = self.loss(output, y)
                loss.backward()
                self.optimizer.step()
                LOSS += loss.item()
        
        # Return average loss for tracking purposes
        return LOSS / (len(self.trainloader) * self.local_epochs) if len(self.trainloader) > 0 else 0

    def calculate_mask(self):
        """
        Calculates a binary mask based on parameter magnitudes.
        The mask retains the top `mask_percentage` of weights by absolute value.
        """
        # Concatenate all model parameters into a single flat vector of absolute values
        all_params_flat = torch.cat([p.data.view(-1).abs() for p in self.model.parameters()])
        
        if len(all_params_flat) == 0:
            return [torch.ones_like(p.data) for p in self.model.parameters()]

        # Determine the number of parameters to keep
        k = int(len(all_params_flat) * self.mask_percentage)
        k = max(1, k) # Ensure at least one parameter is selected

        # Find the k-th largest value, which will be our threshold
        threshold = torch.topk(all_params_flat, k).values[-1]

        # Create a list of mask tensors, one for each parameter layer
        mask = []
        for p in self.model.parameters():
            # Create a binary mask where 1 indicates a value >= threshold
            param_mask = (p.data.abs() >= threshold).float().to(self.device)
            mask.append(param_mask)
            
        return mask