from federatedFrameW.utils.cpfcl_utils import *
from Settings import *
from Optim import VRL as OP1
from Optim import FedProx as OP2
from Optim import FedNova as OP3




class Client_Sim:
    def __init__(self, Loader, Model, Lr, wdecay, epoch=1, fixlr=False, optzer="SGD"):
        self.TrainData = cp.deepcopy(Loader)
        self.DLen = 0
        for batch_id, (inputs, targets) in enumerate(self.TrainData):
            inputs, targets = inputs.to(device), targets.to(device)
            self.DLen += len(inputs)
        self.Model = cp.deepcopy(Model)
        self.Optzer = optzer
        self.Wdecay = wdecay
        self.Epoch = epoch
        self.Mu = 0.001
        self.Round = 0
        self.LR = Lr
        self.decay_step = 10
        self.decay_rate = 0.9
        self.GetGrad = None
        self.optimizer = None
        self.local_steps = 1
        self.optimizer = OP1.VRL(self.Model.parameters(), lr=self.LR, momentum=0.9, weight_decay=self.Wdecay, vrl=True, local=True)
        self.loss_fn = nn.CrossEntropyLoss()
        self.FixLR = fixlr
        self.gradnorm = 0
        self.trainloss = 0
        self.difloss = 0

    def reload_data(self, loader):
        self.TrainData = cp.deepcopy(loader)

    def getParas(self):
        GParas = cp.deepcopy(self.Model.state_dict())
        return GParas
        
    def getKParas(self):
        NP = []
        for ky in self.GetGrad.keys():
            if "bias" in ky or "weight" in ky:
                GNow = self.GetGrad[ky]
                NP += list(GNow.cpu().detach().numpy().reshape(-1))
        NP = np.abs(NP)
        Cut = np.percentile(NP,80)
        
        GParas = cp.deepcopy(self.Model.state_dict())
        for ky in GParas.keys():
            if "bias" in ky or "weight" in ky:
                if ky in self.GetGrad.keys():
                    GParas[ky] = GParas[ky] * (torch.abs(self.GetGrad[ky]) >= Cut)
        return GParas

    def updateParas(self, Paras):
        self.Model.load_state_dict(Paras)

    def updateLR(self, lr):
        self.LR = lr
        self.decay_rate = 1

    def getLR(self):
        return self.LR

    def compModelDelta(self, model_1, model_2):
        sd1 = model_1.state_dict()
        sd2 = model_2.state_dict()
        Res = cp.deepcopy(model_1)

        for key in sd1:
            sd1[key] = sd1[key] - sd2[key]
        Res.load_state_dict(sd1)
        return Res

    def genState(self,TL):
        Res = self.getParas()
        C = 0
        for ky in Res.keys():
            Res[ky] = TL[C]
            C += 1
        return Res

    def selftrain(self, control_local=None, control_global=None):
        self.Round += 1
        BeforeParas = self.getParas()
        if self.Round % self.decay_step == 0:
            self.LR *= self.decay_rate
        optimizer = None
        if self.Optzer == "SGD":
            optimizer = torch.optim.SGD(self.Model.parameters(), lr=self.LR, momentum=0.9, weight_decay=self.Wdecay)
        if self.Optzer == "FedProx":
            optimizer = OP2.FedProx(self.Model.parameters(), lr=self.LR, momentum=0.9, weight_decay=self.Wdecay, mu = self.Mu)
        if self.Optzer == "FedNova":
            optimizer = OP3.FedNova(self.Model.parameters(), lr=self.LR, momentum=0.9, weight_decay=self.Wdecay)
        
        self.optimizer.param_groups[0]['lr'] = self.LR
        if self.Optzer == "VRL":
            optimizer = self.optimizer
        
        self.gradnorm = 0
        self.trainloss = 0
        self.difloss = 0
        
        SLoss = []
        GNorm = []
        new_loss_fn = nn.CrossEntropyLoss()
        Init_Model = cp.deepcopy(self.Model)
        self.Model.train()
        Local_Steps = 0
        for r in range(self.Epoch):
            sum_loss = 0
            grad_norm = 0
            C = 0
            for batch_id, (inputs, targets) in enumerate(self.TrainData):
                C = C + 1
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = self.Model(inputs)
                optimizer.zero_grad()
                if self.Optzer == "VRL":
                    self.optimizer.zero_grad()
                loss = self.loss_fn(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.Model.parameters(),10)
                if self.Optzer == "VRL":
                    self.optimizer.step()
                else:
                    optimizer.step()
                temp_norm = 0
                for parms in self.Model.parameters():
                    gnorm = parms.grad.detach().data.norm(2)
                    temp_norm = temp_norm + (gnorm.item()) ** 2
                if grad_norm == 0:
                    grad_norm = temp_norm
                else:
                    grad_norm = grad_norm + temp_norm
                
                newoutputs = self.Model(inputs)
                newloss = new_loss_fn(newoutputs, targets)
                self.difloss = self.difloss + loss.item() - newloss.item()

            SLoss.append(sum_loss / C)
            GNorm.append(grad_norm)
            Local_Steps = C

        self.trainloss = np.mean(SLoss)
        Lrnow = self.getLR()
        self.gradnorm = np.mean(GNorm) * Lrnow
        self.local_steps = Local_Steps * self.Epoch
        
        if self.Optzer == "VRL":
            self.optimizer.update_params()
        NVec = 1
        if self.Optzer == "FedNova":
            NVec = optimizer.local_normalizing_vec
        AfterParas = self.getParas()
        self.GetGrad = minusParas(AfterParas,BeforeParas)
        AfterParas = cp.deepcopy([])
        BeforeParas = cp.deepcopy([])
        return NVec

    def evaluate(self, loader=None, max_samples=100000):
        self.Model.eval()
        loss, correct, samples, iters = 0, 0, 0, 0
        loss_fn = nn.CrossEntropyLoss()
        if loader == None:
            loader = self.TrainData
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                x, y = x.to(device), y.to(device)
                y_ = self.Model(x)
                _, preds = torch.max(y_.data, 1)
                correct += (preds == y).sum().item()
                loss += loss_fn(y_, y).item()
                samples += y_.shape[0]
                iters += 1
                if samples >= max_samples:
                    break
        return correct / samples, loss / iters
        
    def fim(self,loader=None):
        if loader == None:
            loader = cp.deepcopy(self.TrainData)
        self.Model.eval()
        Ts = []
        K = 10000
        for i, (x,y) in enumerate(loader):
                x, y = list(x.cpu().detach().numpy()), list(y.cpu().detach().numpy())
                for j in range(len(x)):
                    Ts.append([x[j],y[j]])
                if len(Ts) >= K:
                    break

        TLoader = torch.utils.data.DataLoader(dataset=Ts, batch_size=500, shuffle=False)
        F_Diag = FIM(
            model=self.Model,
            loader=TLoader,
            representation=PMatDiag,
            n_output=10,
            variant="classif_logits",
            device="cuda"
        )
        
        Tr = F_Diag.trace().item()

        return Tr
        