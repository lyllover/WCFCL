import copy

from federatedFrameW.base.flocalbase import lbase
from federatedFrameW.utils.loss_utils import get_loss
from federatedFrameW.utils.optim_utils import get_optimizer


class lPerFedAvg(lbase):
    '''
    local Class for PerFedAvg

    kwargs:
        - id: local id
        - device: device
        - model: calculation model deepcopy
        - hyperparams:
            - batch_size: batch size
            - local_epochs: int, number of epochs for local training
            - optimizer_name: str, name of optimizer
            - loss: loss function
    '''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha_optimizer = get_optimizer(self.optimizer_name)(self.model.parameters(),
                                                                  lr=self.personal_learning_rate)

    def gen_loss(self):
        return get_loss(self.loss_name)()

    def gen_optimizer(self):
        return get_optimizer(self.optimizer_name)(self.model.parameters(), lr=self.learning_rate)
    
    def clone_model_parameters(self, source_params, target_params):
        """
        Copies the parameters from one iterable (source_params) to another (target_params)
        by updating their .data attribute.
        """
        for source_p, target_p in zip(source_params, target_params):
            target_p.data.copy_(source_p.data)

    def train(self):
        LOSS = 0
        for epoch in range(1, self.local_epochs + 1):
            self.model.train()
            temp_model = copy.deepcopy(list(self.model.parameters()))
            X, y = self.get_next_train_batch()
            self.optimizer.zero_grad()
            output = self.model(X)
            loss = self.loss(output, y)
            loss.backward()
            self.optimizer.step()
            # self.clone_model_paramenter(self.model.parameters(), self.personalized_model)

            X, y = self.get_next_train_batch()
            self.alpha_optimizer.zero_grad()
            output = self.model(X)
            loss = self.loss(output, y)
            loss.backward()
            self.set_model_parameters(temp_model)
            self.alpha_optimizer.step()
            self.clone_model_parameters(self.model.parameters(), self.local_model)
        return LOSS

    def gen_personalized_model(self):
        self.model.train()
        # X, y = self.get_next_test_batch()
        # self.optimizer.zero_grad()
        # output = self.model(X)
        # loss = self.loss(output, y)
        # loss.backward()
        # self.optimizer.step()

        X, y = self.get_next_train_batch()
        self.alpha_optimizer.zero_grad()
        output = self.model(X)
        loss = self.loss(output, y)
        loss.backward()
        self.alpha_optimizer.step()
        self.clone_model_parameters(self.model.parameters(), self.personalized_model)
